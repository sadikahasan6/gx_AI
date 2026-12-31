//! Small HTTP server for the local helper, like `llama-server` from llama.cpp.
//!
//! Endpoints:
//!   GET  /                            Small web chat page
//!   GET  /health                      {"status":"ok"}
//!   GET  /metrics                     Local-only plaintext request metrics
//!   GET  /v1/models                   OpenAI-compatible model list
//!   GET  /v1/history                  Web chat history
//!   POST /v1/history/clear            Clear the current web chat
//!   POST /v1/history/delete-message   Delete one message from the current chat
//!   GET  /v1/sessions                 List saved chat sessions
//!   POST /v1/sessions/new             Start a new chat session
//!   POST /v1/sessions/open            Open a saved chat session
//!   POST /v1/sessions/delete          Delete a saved chat session
//!   POST /v1/chat/completions         OpenAI-compatible chat answer (no streaming)
//!
//! Usage:
//!   gx_ai serve [--qa-model <path>] [--host 127.0.0.1] [--port 8080]
//!   zig build serve -- --port 8080
//!   zig build train -- --out gx_ai-local.model

const std = @import("std");
const builtin = @import("builtin");
const log = @import("log.zig");
const qa = @import("qa.zig");
const ByteTokenizer = @import("tokenizer.zig").ByteTokenizer;
const BpeTokenizer = @import("bpe.zig").BpeTokenizer;
const LanguageModel = @import("lm.zig").LanguageModel;
const lm_bundle = @import("lm_bundle.zig");
const gx_bundle = @import("gx_bundle.zig");
const train = @import("train.zig");
const skills = @import("skills.zig");
const docs = @import("docs.zig");
const trit_text = @import("trit_text.zig");
const default_facts = @import("facts.zig").facts;

pub const default_host = "127.0.0.1";
pub const default_port: u16 = 8080;
pub const model_name = "gx_ai-local";
pub const default_model_path = "asset/gx_ai-local.model";
pub const fallback_answer = "I don't have a reliable answer for that in my local knowledge yet. Ask a basic science or general question.";

const LmReply = struct {
    text: []const u8,
    new_tokens: usize,
};

/// Load the LM section from a combined gx_bundle. On success the returned
/// backend owns `sections`, so zero-copy packed weights stay valid until
/// `LmBackend.deinit`. On failure the caller keeps ownership of `sections`.
fn loadLmBackendFromBundleSections(allocator: std.mem.Allocator, sections: *const gx_bundle.Sections) !LmBackend {
    var lm_loaded: lm_bundle.Loaded = if (lm_bundle.loadFromBytes(allocator, sections.lm)) |loaded| loaded else |_| blk: {
        const lm_model = try LanguageModel.loadFromBytes(allocator, sections.lm);
        break :blk .{ .model = lm_model, .tok = null };
    };
    errdefer lm_loaded.deinit();
    if (sections.tok.len > 0) {
        if (lm_loaded.tok) |*old_tok| {
            old_tok.deinit();
            lm_loaded.tok = null;
        }
        lm_loaded.tok = try BpeTokenizer.loadFromBytes(allocator, sections.tok);
    }
    var ll = lm_loaded;
    ll.moved = true;
    const ll_tok = ll.tok;
    ll.tok = null;
    ll.deinit();
    return .{
        .model = lm_loaded.model,
        .bpe = ll_tok,
        .bundle_sections = sections.*,
    };
}

const LmBackend = struct {
    model: LanguageModel,
    bpe: ?BpeTokenizer = null,
    // Backing sections for a zero-copy LM loaded from a gx_bundle. They must
    // stay alive until after model.deinit().
    bundle_sections: ?gx_bundle.Sections = null,

    fn deinit(self: *LmBackend, allocator: std.mem.Allocator) void {
        self.model.deinit();
        if (self.bpe) |*b| b.deinit();
        if (self.bundle_sections) |*sections| sections.deinit(allocator);
        self.bundle_sections = null;
    }

    fn generate(self: *LmBackend, io: std.Io, allocator: std.mem.Allocator, prompt: []const u8, max_new: usize, temperature: f64) !LmReply {
        try lm_mutex.lock(io);
        defer lm_mutex.unlock(io);
        const ts: u64 = @truncate(@as(u96, @bitCast(std.Io.Clock.Timestamp.now(io, .awake).raw.toNanoseconds())));
        var prng = std.Random.DefaultPrng.init(ts);
        const rng = prng.random();
        const prompt_tokens = if (self.bpe) |*t|
            try t.encode(allocator, prompt)
        else
            try ByteTokenizer.encode(allocator, prompt);
        defer allocator.free(prompt_tokens);
        const out_tokens = try self.model.generate(allocator, prompt_tokens, max_new, temperature, rng);
        defer allocator.free(out_tokens);
        // `model.generate` returns the kept prompt tokens, then the new tokens.
        // Decode and count only the new tokens, not the prompt.
        const kept_prompt = @min(prompt_tokens.len, self.model.config.context_len);
        const start = @min(kept_prompt, out_tokens.len);
        const new_tokens = out_tokens[start..];
        const raw_text = if (self.bpe) |*t|
            try t.decode(allocator, new_tokens)
        else
            try ByteTokenizer.decode(allocator, new_tokens);
        const sanitized = try sanitizeUtf8(allocator, raw_text);
        if (sanitized.ptr != raw_text.ptr) allocator.free(raw_text);
        const text = truncateAtStop(allocator, sanitized);
        if (text.ptr != sanitized.ptr) allocator.free(sanitized);
        return .{ .text = text, .new_tokens = new_tokens.len };
    }

    fn countTokens(self: *LmBackend, io: std.Io, allocator: std.mem.Allocator, text: []const u8) !usize {
        try lm_mutex.lock(io);
        defer lm_mutex.unlock(io);
        if (self.bpe) |*t| {
            const toks = try t.encode(allocator, text);
            defer allocator.free(toks);
            return toks.len;
        }
        return text.len;
    }
};

const max_concurrent_connections: usize = 64;
/// A connection is closed when its request has not finished in this time.
const connection_lifetime_ns: i96 = 300 * 1_000_000_000;
const reaper_interval_ns: i96 = 500 * 1_000_000;
var active_connections = std.atomic.Value(usize).init(0);

const rate_limit_window_ns: i96 = 60 * std.time.ns_per_s;
const rate_limit_max: u32 = 120;
const RateEntry = struct {
    key: u64 = 0,
    window_start_ns: i96 = 0,
    count: u32 = 0,
    used: bool = false,
};
var rate_mutex: std.Io.Mutex = .init;
var rate_entries: [64]RateEntry = @splat(.{});

fn rateLimitKey(addr: std.Io.net.IpAddress) u64 {
    var h: u64 = 1469598103934665603;
    switch (addr) {
        .ip4 => |a| {
            h ^= 4;
            for (a.bytes) |b| {
                h ^= b;
                h *%= 1099511628211;
            }
        },
        .ip6 => |a| {
            h ^= 6;
            for (a.bytes) |b| {
                h ^= b;
                h *%= 1099511628211;
            }
        },
    }
    return h;
}

fn allowRequest(io: std.Io, addr: std.Io.net.IpAddress) bool {
    if (isLoopbackAddress(addr)) return true;
    const key = rateLimitKey(addr);
    const now = std.Io.Clock.Timestamp.now(io, .awake).raw.toNanoseconds();
    rate_mutex.lock(io) catch return true;
    defer rate_mutex.unlock(io);

    // Find existing or oldest/empty slot.
    var slot: usize = 0;
    var oldest: usize = 0;
    var oldest_age: i96 = -1;
    var found = false;
    for (&rate_entries, 0..) |*e, idx| {
        if (e.used and e.key == key) {
            slot = idx;
            found = true;
            break;
        }
        if (!e.used) {
            if (!found) {
                slot = idx;
                oldest = idx;
                found = true;
            }
        } else {
            const age = now - e.window_start_ns;
            if (age > oldest_age) {
                oldest_age = age;
                oldest = idx;
            }
        }
    }
    if (!found) slot = oldest;
    var e = &rate_entries[slot];
    if (!e.used or e.key != key or now - e.window_start_ns >= rate_limit_window_ns) {
        e.* = .{ .key = key, .window_start_ns = now, .count = 1, .used = true };
        return true;
    }
    if (e.count >= rate_limit_max) return false;
    e.count += 1;
    return true;
}
var history_mutex: std.Io.Mutex = .init;
var lm_mutex: std.Io.Mutex = .init;

const CacheValue = struct { answer: []u8, source: []u8, confidence: f64 };
var answer_cache: std.StringHashMapUnmanaged(CacheValue) = .empty;
var answer_cache_mutex: std.Io.Mutex = .init;
const max_cache_entries: usize = 512;

/// Normalize a question into a newly allocated lowercase key. The whole
/// question is kept so long questions cannot collide after a prefix.
fn normalizeQuestionAlloc(allocator: std.mem.Allocator, question: []const u8) !?[]u8 {
    const trimmed = std.mem.trim(u8, question, " \t\r\n");
    if (trimmed.len == 0) return null;
    const out = try allocator.alloc(u8, trimmed.len);
    for (trimmed, 0..) |c, i| out[i] = std.ascii.toLower(c);
    return out;
}

fn cacheGet(allocator: std.mem.Allocator, io: std.Io, question: []const u8) ?struct { answer: []const u8, source: []const u8, confidence: f64 } {
    const key = (normalizeQuestionAlloc(allocator, question) catch return null) orelse return null;
    defer allocator.free(key);
    answer_cache_mutex.lock(io) catch return null;
    defer answer_cache_mutex.unlock(io);
    const v = answer_cache.get(key) orelse return null;
    const answer = allocator.dupe(u8, v.answer) catch return null;
    const source = allocator.dupe(u8, v.source) catch {
        allocator.free(answer);
        return null;
    };
    return .{ .answer = answer, .source = source, .confidence = v.confidence };
}

fn cachePut(io: std.Io, question: []const u8, answer: []const u8, source: []const u8, confidence: f64) void {
    const gpa = std.heap.page_allocator;
    const key = (normalizeQuestionAlloc(gpa, question) catch return) orelse return;
    answer_cache_mutex.lock(io) catch {
        gpa.free(key);
        return;
    };
    defer answer_cache_mutex.unlock(io);
    if (answer_cache.getPtr(key)) |existing| {
        const new_answer = gpa.dupe(u8, answer) catch {
            gpa.free(key);
            return;
        };
        const new_source = gpa.dupe(u8, source) catch {
            gpa.free(new_answer);
            gpa.free(key);
            return;
        };
        gpa.free(existing.answer);
        gpa.free(existing.source);
        existing.* = .{ .answer = new_answer, .source = new_source, .confidence = confidence };
        gpa.free(key);
        return;
    }
    if (answer_cache.count() >= max_cache_entries) {
        // Evict one existing entry so the cache stays bounded and still accepts new answers.
        var it = answer_cache.iterator();
        if (it.next()) |entry| {
            const old_key = entry.key_ptr.*;
            const old_value = entry.value_ptr.*;
            _ = answer_cache.remove(old_key);
            gpa.free(old_key);
            gpa.free(old_value.answer);
            gpa.free(old_value.source);
        }
    }
    const owned_answer = gpa.dupe(u8, answer) catch {
        gpa.free(key);
        return;
    };
    const owned_source = gpa.dupe(u8, source) catch {
        gpa.free(owned_answer);
        gpa.free(key);
        return;
    };
    answer_cache.put(gpa, key, .{ .answer = owned_answer, .source = owned_source, .confidence = confidence }) catch {
        gpa.free(owned_source);
        gpa.free(owned_answer);
        gpa.free(key);
    };
}

const ConnectionSlot = struct {
    stream: std.Io.net.Stream,
    deadline_ns: i96,
};
var connection_slots: [max_concurrent_connections]?ConnectionSlot = @splat(null);
var connection_mutex: std.Io.Mutex = .init;
threadlocal var request_started_ns: i96 = 0;
threadlocal var request_logged: bool = false;
threadlocal var request_method: std.http.Method = .GET;
threadlocal var request_path_buf: [2048]u8 = undefined;
threadlocal var request_path_len: usize = 0;

const MetricStatus = struct { code: u16, label: []const u8 };
const metric_statuses = [_]MetricStatus{
    .{ .code = 200, .label = "200" },
    .{ .code = 204, .label = "204" },
    .{ .code = 400, .label = "400" },
    .{ .code = 401, .label = "401" },
    .{ .code = 403, .label = "403" },
    .{ .code = 404, .label = "404" },
    .{ .code = 413, .label = "413" },
    .{ .code = 500, .label = "500" },
};
const metric_status_other: usize = metric_statuses.len;
const metric_paths = [_][]const u8{
    "/",
    "/health",
    "/ready",
    "/metrics",
    "/v1/models",
    "/v1/history",
    "/v1/history/clear",
    "/v1/history/delete-message",
    "/v1/sessions",
    "/v1/sessions/new",
    "/v1/sessions/open",
    "/v1/sessions/delete",
    "/v1/chat/completions",
};
const metric_path_other: usize = metric_paths.len;
const metric_path_count = metric_paths.len + 1;
const metric_status_count = metric_statuses.len + 1;

const Metrics = struct {
    requests_total: u64 = 0,
    latency_ns_total: u64 = 0,
    status_counts: [metric_status_count]u64 = @splat(0),
    path_counts: [metric_path_count]u64 = @splat(0),
    path_latency_ns: [metric_path_count]u64 = @splat(0),
    path_status_counts: [metric_path_count][metric_status_count]u64 = @splat(@splat(0)),
};
var metrics_mutex: std.Io.Mutex = .init;
var metrics = Metrics{};

fn metricPathIndex(path: []const u8) usize {
    for (metric_paths, 0..) |known, idx| {
        if (std.mem.eql(u8, path, known)) return idx;
    }
    return metric_path_other;
}

fn metricStatusIndex(code: u16) usize {
    for (metric_statuses, 0..) |known, idx| {
        if (code == known.code) return idx;
    }
    return metric_status_other;
}

fn metricPathLabel(idx: usize) []const u8 {
    return if (idx < metric_paths.len) metric_paths[idx] else "other";
}

fn metricStatusLabel(idx: usize) []const u8 {
    return if (idx < metric_statuses.len) metric_statuses[idx].label else "other";
}

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
}

fn recordMetric(io: std.Io, path: []const u8, status: std.http.Status, elapsed_ns: i96) void {
    const status_code: u16 = @backingInt(status);
    const path_idx = metricPathIndex(path);
    const status_idx = metricStatusIndex(status_code);
    const elapsed: u64 = if (elapsed_ns > 0) @intCast(@min(elapsed_ns, @as(i96, std.math.maxInt(u64)))) else 0;
    metrics_mutex.lock(io) catch return;
    defer metrics_mutex.unlock(io);
    metrics.requests_total +|= 1;
    metrics.latency_ns_total +|= elapsed;
    metrics.status_counts[status_idx] +|= 1;
    metrics.path_counts[path_idx] +|= 1;
    metrics.path_latency_ns[path_idx] +|= elapsed;
    metrics.path_status_counts[path_idx][status_idx] +|= 1;
}

fn metricsText(arena: std.mem.Allocator, io: std.Io) ![]const u8 {
    metrics_mutex.lock(io) catch return error.MetricsLockFailed;
    const snap = metrics;
    metrics_mutex.unlock(io);

    var out: std.Io.Writer.Allocating = .init(arena);
    const w = &out.writer;
    try w.print("gx_ai_requests_total {d}\n", .{snap.requests_total});
    try w.print("gx_ai_active_connections {d}\n", .{active_connections.load(.acquire)});
    try w.print("gx_ai_request_latency_ms_total {d:.3}\n", .{nsToMs(snap.latency_ns_total)});
    for (snap.status_counts, 0..) |count, idx| {
        if (count == 0) continue;
        try w.print("gx_ai_requests_by_status{{status=\"{s}\"}} {d}\n", .{ metricStatusLabel(idx), count });
    }
    for (snap.path_counts, 0..) |count, pi| {
        if (count == 0) continue;
        const path = metricPathLabel(pi);
        try w.print("gx_ai_requests_by_path{{path=\"{s}\"}} {d}\n", .{ path, count });
        try w.print("gx_ai_request_latency_ms_total_by_path{{path=\"{s}\"}} {d:.3}\n", .{ path, nsToMs(snap.path_latency_ns[pi]) });
        for (snap.path_status_counts[pi], 0..) |sc, si| {
            if (sc == 0) continue;
            try w.print("gx_ai_requests_by_path_status{{path=\"{s}\",status=\"{s}\"}} {d}\n", .{ path, metricStatusLabel(si), sc });
        }
    }
    return out.toOwnedSlice();
}

fn resetMetricsForTest(io: std.Io) void {
    metrics_mutex.lock(io) catch return;
    defer metrics_mutex.unlock(io);
    metrics = .{};
}

fn isLoopbackAddress(addr: std.Io.net.IpAddress) bool {
    return switch (addr) {
        .ip4 => |ip4| ip4.bytes[0] == 127,
        .ip6 => |ip6| blk: {
            const b = ip6.bytes;
            if (std.mem.allEqual(u8, b[0..15], 0) and b[15] == 1) break :blk true;
            if (std.mem.allEqual(u8, b[0..10], 0) and b[10] == 0xff and b[11] == 0xff and b[12] == 127) break :blk true;
            break :blk false;
        },
    };
}

var stop_requested = std.atomic.Value(bool).init(false);
var signal_listener_handle = std.atomic.Value(usize).init(0);
var listener_closed_by_signal = std.atomic.Value(bool).init(false);

fn posixStopSignalHandler(_: std.posix.SIG) callconv(.c) void {
    stop_requested.store(true, .release);
    const raw = signal_listener_handle.load(.acquire);
    if (raw == 0) return;
    const fd: std.posix.fd_t = @intCast(raw);
    _ = std.posix.system.shutdown(fd, std.posix.SHUT.RDWR);
}

fn windowsConsoleCtrlHandler(event: u32) callconv(.winapi) std.os.windows.BOOL {
    // Ctrl+C, Ctrl+Break, close, logoff, and shutdown events.
    if (event <= 2 or event == 5 or event == 6) {
        stop_requested.store(true, .release);
        const raw = signal_listener_handle.load(.acquire);
        if (raw != 0) {
            listener_closed_by_signal.store(true, .release);
            std.os.windows.CloseHandle(@ptrFromInt(raw));
        }
        return std.os.windows.BOOL.TRUE;
    }
    return std.os.windows.BOOL.FALSE;
}

extern "kernel32" fn SetConsoleCtrlHandler(
    handler: ?*const fn (u32) callconv(.winapi) std.os.windows.BOOL,
    add: std.os.windows.BOOL,
) callconv(.winapi) std.os.windows.BOOL;

fn installStopHandlers(listener: *std.Io.net.Server) void {
    if (builtin.os.tag == .windows) {
        signal_listener_handle.store(@intFromPtr(listener.socket.handle), .release);
        _ = SetConsoleCtrlHandler(&windowsConsoleCtrlHandler, std.os.windows.BOOL.TRUE);
    } else {
        const fd: std.posix.fd_t = listener.socket.handle;
        signal_listener_handle.store(@intCast(fd), .release);
        const act: std.posix.Sigaction = .{
            .handler = .{ .handler = posixStopSignalHandler },
            .mask = std.posix.sigemptyset(),
            .flags = 0,
        };
        std.posix.sigaction(std.posix.SIG.INT, &act, null);
        std.posix.sigaction(std.posix.SIG.TERM, &act, null);
    }
}

fn clamp01(value: f64) f64 {
    return @min(@max(value, 0.0), 1.0);
}

const ServerState = struct {
    answerer: *const Answerer,
    lm: ?*LmBackend = null,
    history_path: ?[]const u8 = null,
    model_name: []const u8 = "gx_ai-local",
    mode: []const u8 = "qa",
    lm_params: usize = 0,
    top_k: usize = 3,
    docs_store: ?*const docs.Store = null,
    trinary_text_output: bool = false,
};

/// Trained model that answers questions from one fact list.
pub const Answerer = struct {
    model: qa.Model,
    facts: []const qa.Fact,

    pub fn init(allocator: std.mem.Allocator, facts: []const qa.Fact) !Answerer {
        var model = try qa.Model.init(allocator, facts.len);
        try model.train(allocator, facts);
        return .{ .model = model, .facts = facts };
    }

    /// Use a model loaded from a file. The caller must check that the
    /// model class count matches `facts.len`.
    pub fn fromModel(model: qa.Model, facts: []const qa.Fact) Answerer {
        return .{ .model = model, .facts = facts };
    }

    pub fn deinit(self: *Answerer, allocator: std.mem.Allocator) void {
        allocator.free(self.model.weights);
        allocator.free(self.model.bias);
    }

    /// Return the best local answer, or the fallback text when unsure.
    pub fn answer(self: *const Answerer, allocator: std.mem.Allocator, question: []const u8) ![]const u8 {
        return (try self.tryAnswer(allocator, question)) orelse fallback_answer;
    }

    /// Rank facts for a question (classifier probability blended with word overlap).
    pub fn retrieve(self: *const Answerer, allocator: std.mem.Allocator, question: []const u8, top_k: usize) ![]qa.Model.Retrieval {
        return self.model.retrieve(allocator, self.facts, question, top_k);
    }

    pub const QaMatch = struct { fact: qa.Fact, confidence: f64 };

    /// Return the best matching fact with its confidence (0..1), or null when unsure.
    pub fn tryFactMatch(self: *const Answerer, allocator: std.mem.Allocator, question: []const u8) !?QaMatch {
        if (!qa.hasKnownWord(self.facts, question)) return null;
        const ranked = try self.model.retrieve(allocator, self.facts, question, 3);
        defer allocator.free(ranked);
        if (ranked.len == 0) return null;
        const best = ranked[0];
        // Require a strong match: the fact question must cover the query words.
        if (!qa.isConfidentMatch(self.facts, question, best)) return null;
        return .{ .fact = self.facts[best.class], .confidence = clamp01(best.score) };
    }

    /// Reuse an already retrieved top-k result instead of running the model
    /// retrieval again.
    pub fn tryFactMatchFromRetrieval(self: *const Answerer, question: []const u8, retrieved: []qa.Model.Retrieval) ?QaMatch {
        if (!qa.hasKnownWord(self.facts, question)) return null;
        if (retrieved.len == 0) return null;
        const best = retrieved[0];
        // Require a strong match: the fact question must cover the query words.
        if (!qa.isConfidentMatch(self.facts, question, best)) return null;
        return .{ .fact = self.facts[best.class], .confidence = clamp01(best.score) };
    }

    /// Return the best matching fact, or null when the classifier is unsure.
    pub fn tryFact(self: *const Answerer, allocator: std.mem.Allocator, question: []const u8) !?qa.Fact {
        const match = (try self.tryFactMatch(allocator, question)) orelse return null;
        return match.fact;
    }

    /// Return a confident local answer, or null when unsure.
    pub fn tryAnswer(self: *const Answerer, allocator: std.mem.Allocator, question: []const u8) !?[]const u8 {
        const fact = (try self.tryFact(allocator, question)) orelse return null;
        return fact.a;
    }
};

pub const ServeBenchResult = struct {
    requests: usize,
    latency_ns_total: u64,
};

fn benchmarkChatBody(allocator: std.mem.Allocator, question: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\"model\":\"" ++ model_name ++ "\",\"messages\":[{\"role\":\"user\",\"content\":");
    try writeJsonString(w, question);
    try w.writeAll("}],\"max_tokens\":32,\"temperature\":0}");
    return out.toOwnedSlice();
}

/// Measure full localhost HTTP round trips for POST /v1/chat/completions.
/// Warm-up requests run first and are not counted. Questions rotate so the
/// server answer cache does not hide the cost of QA retrieval.
pub fn benchmarkServeLatency(
    allocator: std.mem.Allocator,
    io: std.Io,
    qa_model_path: []const u8,
    data_path: ?[]const u8,
    questions: []const []const u8,
    warmup: usize,
    requests: usize,
) !ServeBenchResult {
    if (questions.len == 0) return error.NoQuestions;
    if (requests == 0) return error.InvalidRequestCount;

    var facts_list = std.ArrayList(qa.Fact).empty;
    defer facts_list.deinit(allocator);
    var using_external = false;
    if (data_path) |p| {
        try train.loadPath(allocator, io, p, &facts_list);
        using_external = facts_list.items.len > 0;
    }
    const fallback_facts: []const qa.Fact = if (using_external) facts_list.items else &default_facts;

    var qa_bundle: qa.ModelBundle = blk: {
        if (gx_bundle.load(allocator, io, qa_model_path)) |loaded| {
            var sections = loaded;
            defer sections.deinit(allocator);
            if (sections.qa.len == 0) return error.NoQaSection;
            break :blk try qa.loadBundleFromBytes(allocator, sections.qa);
        } else |_| {
            break :blk try qa.loadBundle(allocator, io, qa_model_path);
        }
    };
    defer qa_bundle.deinit(allocator);
    const facts: []const qa.Fact = if (qa_bundle.facts.len > 0) qa_bundle.facts else fallback_facts;
    if (qa_bundle.model.class_count != facts.len) return error.FactCountMismatch;
    const answerer = Answerer.fromModel(qa_bundle.model, facts);

    const stamp = std.Io.Clock.Timestamp.now(io, .awake).raw.toNanoseconds();
    const tmp_dir = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/bench-serve-{d}", .{stamp});
    defer allocator.free(tmp_dir);
    std.Io.Dir.cwd().createDirPath(io, tmp_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    const history_path = try std.fmt.allocPrint(allocator, "{s}/chat.json", .{tmp_dir});
    defer allocator.free(history_path);

    const state = ServerState{ .answerer = &answerer, .history_path = history_path, .model_name = model_name, .top_k = 3 };
    const localhost = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var listener = try localhost.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    const port = listener.socket.address.getPort();
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
    const host = try std.fmt.allocPrint(allocator, "127.0.0.1:{d}", .{port});
    defer allocator.free(host);

    var total_ns: u64 = 0;
    const total_iterations = warmup + requests;
    for (0..total_iterations) |idx| {
        const question = questions[idx % questions.len];
        const body = try benchmarkChatBody(allocator, question);
        defer allocator.free(body);
        const req = try std.fmt.allocPrint(
            allocator,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ host, body.len, body },
        );
        defer allocator.free(req);

        const started = std.Io.Clock.Timestamp.now(io, .awake);
        var client = try addr.connect(io, .{ .mode = .stream });
        defer client.close(io);
        {
            var wbuf: [4096]u8 = undefined;
            var cw = client.writer(io, &wbuf);
            try cw.interface.writeAll(req);
            try cw.interface.flush();
        }
        const server_stream = try listener.accept(io);
        handleConnection(io, server_stream, std.heap.page_allocator, &state) catch |err| {
            log.print("Benchmark handler error: {s}\n", .{@errorName(err)});
        };
        server_stream.close(io);
        var rbuf: [8192]u8 = undefined;
        var cr = client.reader(io, &rbuf);
        const response = try cr.interface.allocRemaining(allocator, .limited(256 * 1024));
        defer allocator.free(response);
        const elapsed = @max(started.raw.untilNow(io, .awake).toNanoseconds(), 1);
        if (!std.mem.startsWith(u8, response, "HTTP/1.1 200")) return error.BenchmarkRequestFailed;
        if (idx >= warmup) total_ns +|= @intCast(@min(elapsed, @as(i96, std.math.maxInt(u64))));
    }
    return .{ .requests = requests, .latency_ns_total = total_ns };
}

fn nextFlagValue(args: []const []const u8, i: *usize, inline_val: ?[]const u8, name: []const u8) ![]const u8 {
    if (inline_val) |v| return v;
    i.* += 1;
    if (i.* >= args.len) {
        log.print("Missing value for {s}.\n", .{name});
        return error.MissingValue;
    }
    return args[i.*];
}

const merge_usage =
    \\Usage: gx_ai merge [--qa <qa.model>] [--lm <lm.model>] [--tok <tok.bin>] --out <combined.model> [--log <path>]
    \\
    \\Options:
    \\  --qa <path>         Trained QA model file
    \\  --lm <path>         Trained LM model file
    \\  --tok <path>        Binary BPE tokenizer file (GXBPEv1)
    \\  --out, -o <path>    Output combined bundle path (required)
    \\  --log <path>        Write terminal log lines to this file
    \\  --help, -h          Show this help
    \\
;

pub fn runMerge(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    var qa_path: ?[]const u8 = null;
    var lm_path: ?[]const u8 = null;
    var tok_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var log_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        const eq = std.mem.indexOfScalar(u8, raw, '=');
        const a = if (eq) |idx| raw[0..idx] else raw;
        const val: ?[]const u8 = if (eq) |idx| raw[idx + 1 ..] else null;
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.Io.File.stdout().writeStreamingAll(io, merge_usage) catch {};
            return;
        } else if (std.mem.eql(u8, a, "--qa")) {
            qa_path = try nextFlagValue(args, &i, val, "--qa");
        } else if (std.mem.eql(u8, a, "--lm")) {
            lm_path = try nextFlagValue(args, &i, val, "--lm");
        } else if (std.mem.eql(u8, a, "--tok")) {
            tok_path = try nextFlagValue(args, &i, val, "--tok");
        } else if (std.mem.eql(u8, a, "--out") or std.mem.eql(u8, a, "-o")) {
            out_path = try nextFlagValue(args, &i, val, "--out");
        } else if (std.mem.eql(u8, a, "--log")) {
            log_path = try nextFlagValue(args, &i, val, "--log");
        } else {
            log.print("Unknown argument: {s}\n{s}", .{ raw, merge_usage });
            return error.UnknownArgument;
        }
    }
    const out = out_path orelse {
        log.print("{s}", .{merge_usage});
        return error.MissingValue;
    };
    try log.init(io, log_path);
    defer log.deinit();
    try gx_bundle.save(allocator, io, out, qa_path, lm_path, tok_path);
    log.print("Merged model saved to {s}\n", .{out});
}
pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    const env = loadEnv(allocator, io, ".env");

    var host: []const u8 = envGet(env, "GX_HOST") orelse default_host;
    var port: u16 = if (envGet(env, "GX_PORT")) |p| (std.fmt.parseInt(u16, p, 10) catch default_port) else default_port;
    var model_path: ?[]const u8 = envGet(env, "GX_MODEL_PATH");
    var data_path: ?[]const u8 = envGet(env, "GX_DATA_DIR");
    var lm_model_path: ?[]const u8 = envGet(env, "GX_LM_MODEL");
    var lm_tok_path: ?[]const u8 = envGet(env, "GX_LM_TOK");
    var history_path: ?[]const u8 = envGet(env, "GX_HISTORY_PATH");
    var docs_path: ?[]const u8 = envGet(env, "GX_DOCS_DIR");
    var model_display_name: []const u8 = envGet(env, "GX_MODEL_NAME") orelse model_name;
    var top_k: usize = if (envGet(env, "GX_TOP_K")) |v| (std.fmt.parseInt(usize, v, 10) catch 3) else 3;
    if (top_k == 0) top_k = 1;
    cors_origin = envGet(env, "GX_CORS_ORIGIN");
    api_token = envGet(env, "GX_API_TOKEN");
    if (api_token) |t| {
        if (t.len == 0) api_token = null;
    }
    qa_rephrase = envBool(env, "GX_QA_REPHRASE", true);
    var lm_trinary: bool = envBool(env, "GX_LM_TRINARY", false);
    var lm_octal: bool = envBool(env, "GX_LM_OCTAL", true);
    var lm_float: bool = envBool(env, "GX_LM_FLOAT", false);
    var lm_mixed: bool = envBool(env, "GX_LM_MIXED", false);
    var trinary_text: bool = envBool(env, "GX_TRINARY_TEXT", false);
    var log_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        const eq = std.mem.indexOfScalar(u8, raw, '=');
        const arg = if (eq) |idx| raw[0..idx] else raw;
        const val: ?[]const u8 = if (eq) |idx| raw[idx + 1 ..] else null;
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            std.Io.File.stdout().writeStreamingAll(io, serve_usage) catch {};
            return;
        } else if (std.mem.eql(u8, arg, "--port")) {
            const p = try nextFlagValue(args, &i, val, "--port");
            port = std.fmt.parseInt(u16, p, 10) catch {
                log.print("Invalid port: {s}\n", .{p});
                return error.InvalidPort;
            };
        } else if (std.mem.eql(u8, arg, "--host")) {
            host = try nextFlagValue(args, &i, val, "--host");
        } else if (std.mem.eql(u8, arg, "--qa-model")) {
            model_path = try nextFlagValue(args, &i, val, "--qa-model");
        } else if (std.mem.eql(u8, arg, "--data")) {
            data_path = try nextFlagValue(args, &i, val, "--data");
        } else if (std.mem.eql(u8, arg, "--lm-model")) {
            lm_model_path = try nextFlagValue(args, &i, val, "--lm-model");
        } else if (std.mem.eql(u8, arg, "--lm-tok")) {
            lm_tok_path = try nextFlagValue(args, &i, val, "--lm-tok");
        } else if (std.mem.eql(u8, arg, "--lm-trinary")) {
            lm_trinary = true;
        } else if (std.mem.eql(u8, arg, "--lm-octal")) {
            lm_octal = true;
        } else if (std.mem.eql(u8, arg, "--lm-float")) {
            lm_float = true;
        } else if (std.mem.eql(u8, arg, "--lm-mixed")) {
            lm_mixed = true;
        } else if (std.mem.eql(u8, arg, "--trinary-text")) {
            trinary_text = true;
        } else if (std.mem.eql(u8, arg, "--history")) {
            history_path = try nextFlagValue(args, &i, val, "--history");
        } else if (std.mem.eql(u8, arg, "--docs")) {
            docs_path = try nextFlagValue(args, &i, val, "--docs");
        } else if (std.mem.eql(u8, arg, "--log")) {
            log_path = try nextFlagValue(args, &i, val, "--log");
        } else {
            log.print("Unknown argument: {s}\n", .{raw});
            printUsage();
            return error.UnknownArgument;
        }
    }

    try log.init(io, log_path);
    defer log.deinit();

    // Trinary LM output also returns the trinary text form of each answer.
    if (lm_trinary) trinary_text = true;

    // Load document memory (external indexed knowledge). Optional.
    var docs_store = docs.Store.empty();
    defer docs_store.deinit(allocator);
    const docs_dir: []const u8 = docs_path orelse "docs";
    if (docs.loadPath(allocator, io, docs_dir)) |store| {
        docs_store = store;
        if (docs_store.chunks.len > 0)
            log.print("Loaded {d} doc chunks from {s}.\n", .{ docs_store.chunks.len, docs_dir });
    } else |_| {}

    // Load facts from external data if provided/found, else use built-in facts.
    var facts_list = std.ArrayList(qa.Fact).empty;
    defer facts_list.deinit(allocator);
    var using_external = false;
    if (data_path) |p| {
        try train.loadPath(allocator, io, p, &facts_list);
        using_external = facts_list.items.len > 0;
    } else {
        if (std.Io.Dir.cwd().openDir(io, "data", .{ .iterate = true })) |d| {
            var dd = d;
            dd.close(io);
            train.loadPath(allocator, io, "data", &facts_list) catch {};
            using_external = facts_list.items.len > 0;
        } else |_| {}
    }
    const facts: []const qa.Fact = if (using_external) facts_list.items else &default_facts;
    if (using_external) log.print("Loaded {d} facts from {s}.\n", .{ facts.len, data_path orelse "data" });

    var answerer: Answerer = undefined;
    var lm_backend: ?LmBackend = null;
    const selected_model_path = model_path orelse default_model_path;
    var loaded_combined = false;

    if (gx_bundle.load(allocator, io, selected_model_path)) |bundle| {
        var b = bundle;
        var b_live = true;
        defer if (b_live) b.deinit(allocator);
        loaded_combined = true;

        if (b.qa.len > 0) {
            var qa_loaded = try qa.loadBundleFromBytes(allocator, b.qa);
            const facts_from_model = qa_loaded.facts.len > 0;
            const use_facts: []const qa.Fact = if (facts_from_model) qa_loaded.facts else facts;
            if (qa_loaded.model.class_count != use_facts.len) {
                log.print("Combined model '{s}' QA class mismatch ({d} vs {d}).\n", .{ selected_model_path, qa_loaded.model.class_count, use_facts.len });
                qa_loaded.deinit(allocator);
                return error.FactCountMismatch;
            }
            answerer = Answerer.fromModel(qa_loaded.model, use_facts);
            log.print("Loaded combined model from {s} (QA facts: {d}).\n", .{ selected_model_path, qa_loaded.model.class_count });
        } else {
            log.print("Combined model '{s}' has no QA section; training QA in memory on {d} facts...\n", .{ selected_model_path, facts.len });
            var model = try qa.Model.init(allocator, facts.len);
            try model.train(allocator, facts);
            answerer = Answerer.fromModel(model, facts);
        }

        if (b.lm.len > 0) {
            // The LM section may be an LM bundle (with its tokenizer inside)
            // from `train-lm --save`, or a raw LM file. Keep the bundle
            // sections alive because zero-copy packed weights point into b.lm.
            const backend = try loadLmBackendFromBundleSections(allocator, &b);
            b_live = false;
            log.print("Loaded LM from combined model ({d} params). Hybrid mode enabled.\n", .{backend.model.parameterCount()});
            lm_backend = backend;
        }
    } else |_| {}

    if (!loaded_combined) {
        if (qa.loadBundle(allocator, io, selected_model_path)) |bundle| {
            var b = bundle;
            const facts_from_model = b.facts.len > 0;
            const use_facts: []const qa.Fact = if (facts_from_model) b.facts else facts;
            if (b.model.class_count != use_facts.len) {
                log.print(
                    "Model file '{s}' has {d} classes, but facts have {d}. Retrain with: gx_ai train-qa --data {s} --out {s}\n",
                    .{ selected_model_path, b.model.class_count, use_facts.len, data_path orelse "data", selected_model_path },
                );
                b.deinit(allocator);
                return error.FactCountMismatch;
            }
            log.print("Loaded model from {s} ({d} facts, {s}).\n", .{ selected_model_path, b.model.class_count, if (facts_from_model) "self-contained" else "external facts" });
            answerer = Answerer.fromModel(b.model, use_facts);
        } else |err| {
            if (model_path != null) {
                log.print("Could not load model file '{s}': {s}\n", .{ selected_model_path, @errorName(err) });
                return err;
            }
            log.print("No model file found at {s}; training in memory on {d} facts...\n", .{ selected_model_path, facts.len });
            var model = try qa.Model.init(allocator, facts.len);
            try model.train(allocator, facts);
            answerer = Answerer.fromModel(model, facts);
        }
    }

    // explicit --lm-model overrides/adds LM (even if combined had one)
    if (lm_model_path) |lmp| {
        if (lm_backend) |*old_lm| old_lm.deinit(allocator);
        if (lm_bundle.load(allocator, io, lmp)) |bundle| {
            var b = bundle;
            if (lm_tok_path) |tp| {
                if (b.tok) |*t| t.deinit();
                b.tok = BpeTokenizer.load(allocator, io, tp) catch |err| {
                    log.print("Could not load LM tokenizer '{s}': {s}\n", .{ tp, @errorName(err) });
                    b.deinit();
                    return err;
                };
            }
            // Transfer ownership of model/tok/mmap out of the bundle.
            var m = b.model;
            m.mmap_data = b.mmap_data;
            b.mmap_data = null;
            b.moved = true;
            const tok = b.tok;
            b.tok = null;
            b.deinit();
            log.print("Loaded LM bundle from {s} ({d} params). Hybrid mode enabled.\n", .{ lmp, m.parameterCount() });
            lm_backend = .{ .model = m, .bpe = tok };
        } else |_| {
            var lm_model = LanguageModel.load(allocator, io, lmp) catch |err| {
                log.print("Could not load LM model '{s}': {s}\n", .{ lmp, @errorName(err) });
                return err;
            };
            var bpe_tok: ?BpeTokenizer = null;
            if (lm_tok_path) |tp| {
                bpe_tok = BpeTokenizer.load(allocator, io, tp) catch |err| {
                    log.print("Could not load LM tokenizer '{s}': {s}\n", .{ tp, @errorName(err) });
                    lm_model.deinit();
                    return err;
                };
                log.print("Loaded LM tokenizer from {s} (vocab {d}).\n", .{ tp, bpe_tok.?.vocabSize() });
            }
            log.print("Loaded LM model from {s} ({d} params). Hybrid mode enabled.\n", .{ lmp, lm_model.parameterCount() });
            lm_backend = .{ .model = lm_model, .bpe = bpe_tok };
        }
    }
    // Enable the persistent KV cache for server-side LM generation so later
    // generation steps reuse cached K/V instead of recomputing the prompt.
    if (lm_backend) |*lm| {
        if (!lm.model.w_out.data_freed and !lm.model.inference_locked) {
            try lm.model.enableKvCache(.f16, lm.model.config.context_len);
        }
    }
    defer if (lm_backend) |*lm| lm.deinit(allocator);
    if (lm_mixed) {
        if (lm_backend) |*lm| {
            try lm.model.enableMixedInference();
            log.print("LM mixed inference enabled for dense layers (octal attention/output, trinary MLP).\n", .{});
        } else {
            log.print("GX_LM_MIXED/--lm-mixed is set, but no LM is loaded.\n", .{});
        }
    } else if (lm_trinary) {
        if (lm_backend) |*lm| {
            try lm.model.enableTrinaryInference();
            log.print("LM trinary inference enabled for dense layers (bit-plane popcount math).\n", .{});
        } else {
            log.print("GX_LM_TRINARY/--lm-trinary is set, but no LM is loaded.\n", .{});
        }
    } else if (lm_octal and !lm_float) {
        if (lm_backend) |*lm| {
            try lm.model.enableOctalInference();
            log.print("LM octal inference enabled for dense layers (8-level row-major int8 math).\n", .{});
        } else {
            log.print("GX_LM_OCTAL/--lm-octal is set, but no LM is loaded.\n", .{});
        }
    }

    const resolved_history = history_path orelse "history/chat.json";
    ensureDir(io, historyDir(resolved_history));
    if (std.mem.eql(u8, model_display_name, model_name)) {
        if (model_path) |mp| {
            const base = std.fs.path.basename(mp);
            const raw = if (std.mem.endsWith(u8, base, ".model")) base[0 .. base.len - ".model".len] else base;
            const pretty = try allocator.dupe(u8, raw);
            for (pretty) |*c| {
                if (c.* == '_' or c.* == '-') c.* = ' ';
            }
            model_display_name = pretty;
        }
    }
    const mode: []const u8 = if (lm_backend != null) "hybrid" else "qa";
    const lm_params: usize = if (lm_backend) |*lm| lm.model.parameterCount() else 0;
    const state = ServerState{ .answerer = &answerer, .lm = if (lm_backend) |*lm| lm else null, .history_path = resolved_history, .model_name = model_display_name, .mode = mode, .lm_params = lm_params, .top_k = top_k, .docs_store = &docs_store, .trinary_text_output = trinary_text };
    log.print("History: {s}\n", .{resolved_history});
    log.print("Model name: {s}\n", .{model_display_name});

    var address = std.Io.net.IpAddress.parse(host, port) catch |err| {
        log.print("Invalid host address '{s}': {s}\n", .{ host, @errorName(err) });
        return err;
    };
    var listener = try address.listen(io, .{ .reuse_address = true });
    var listener_owned = true;
    defer if (listener_owned) listener.deinit(io);
    installStopHandlers(&listener);

    log.print("gx_ai server listening on http://{s}:{d}\n", .{ host, port });
    log.print("Endpoints: GET /, GET /health, GET /ready, GET /metrics, GET /v1/models, GET /v1/history, GET /v1/sessions, POST /v1/chat/completions\n", .{});
    log.print("Press Ctrl+C to stop.\n", .{});
    if (!isLoopbackAddress(address) and api_token == null) {
        log.print("Warning: server is bound to {s}:{d} without GX_API_TOKEN; set GX_API_TOKEN to require auth.\n", .{ host, port });
    }

    if (std.Thread.spawn(.{}, idleConnectionReaper, .{io})) |reaper| {
        reaper.detach();
    } else |_| {
        log.print("Warning: idle connection reaper did not start.\n", .{});
    }

    while (!stop_requested.load(.acquire)) {
        const stream = listener.accept(io) catch |err| {
            if (stop_requested.load(.acquire)) break;
            log.print("Accept failed: {s}\n", .{@errorName(err)});
            continue;
        };
        if (!allowRequest(io, stream.socket.address)) {
            stream.close(io);
            continue;
        }
        if (active_connections.fetchAdd(1, .acq_rel) >= max_concurrent_connections) {
            _ = active_connections.fetchSub(1, .acq_rel);
            stream.close(io);
            continue;
        }
        const slot_idx = registerConnection(io, stream) orelse {
            _ = active_connections.fetchSub(1, .acq_rel);
            stream.close(io);
            continue;
        };
        const thread = std.Thread.spawn(.{}, connectionWorker, .{ io, stream, &state, slot_idx }) catch {
            connectionWorker(io, stream, &state, slot_idx);
            continue;
        };
        thread.detach();
    }
    log.print("Shutting down server.\n", .{});
    if (!listener_closed_by_signal.load(.acquire)) listener.deinit(io);
    listener_owned = false;

    // Give active requests time to finish, then close leftover idle connections.
    var waited: usize = 0;
    while (active_connections.load(.acquire) > 0 and waited < 50) : (waited += 1) {
        std.Io.sleep(io, std.Io.Duration.fromMilliseconds(10), .awake) catch break;
    }
    if (active_connections.load(.acquire) > 0) {
        shutdownActiveConnections(io);
        waited = 0;
        while (active_connections.load(.acquire) > 0 and waited < 50) : (waited += 1) {
            std.Io.sleep(io, std.Io.Duration.fromMilliseconds(10), .awake) catch break;
        }
    }
    log.print("Server stopped.\n", .{});
}

fn shutdownActiveConnections(io: std.Io) void {
    connection_mutex.lock(io) catch return;
    defer connection_mutex.unlock(io);
    for (&connection_slots) |*slot| {
        if (slot.*) |*entry| entry.stream.shutdown(io, .both) catch {};
    }
}

fn registerConnection(io: std.Io, stream: std.Io.net.Stream) ?usize {
    connection_mutex.lock(io) catch return null;
    defer connection_mutex.unlock(io);
    const now = std.Io.Clock.Timestamp.now(io, .awake).raw.toNanoseconds();
    for (&connection_slots, 0..) |*slot, idx| {
        if (slot.* == null) {
            slot.* = .{ .stream = stream, .deadline_ns = now + connection_lifetime_ns };
            return idx;
        }
    }
    return null;
}

fn unregisterConnection(io: std.Io, idx: usize) void {
    connection_mutex.lock(io) catch return;
    defer connection_mutex.unlock(io);
    connection_slots[idx] = null;
}

/// Close connections that did not finish a request before their deadline.
/// This stops idle clients from holding the worker threads forever.
fn idleConnectionReaper(io: std.Io) void {
    while (true) {
        std.Io.sleep(io, std.Io.Duration.fromNanoseconds(reaper_interval_ns), .awake) catch return;
        const now = std.Io.Clock.Timestamp.now(io, .awake).raw.toNanoseconds();
        connection_mutex.lock(io) catch return;
        for (&connection_slots) |*slot| {
            if (slot.*) |*entry| {
                if (now >= entry.deadline_ns) {
                    // Wake the blocked read in the worker thread; it then closes the stream.
                    entry.stream.shutdown(io, .both) catch {};
                    entry.deadline_ns = std.math.maxInt(i96);
                }
            }
        }
        connection_mutex.unlock(io);
    }
}

fn connectionWorker(io: std.Io, stream: std.Io.net.Stream, state: *const ServerState, slot_idx: usize) void {
    defer _ = active_connections.fetchSub(1, .acq_rel);
    defer stream.close(io);
    defer unregisterConnection(io, slot_idx);
    handleConnection(io, stream, std.heap.page_allocator, state) catch |err| {
        log.print("Request failed: {s}\n", .{@errorName(err)});
    };
}

fn handleConnection(io: std.Io, stream: std.Io.net.Stream, gpa: std.mem.Allocator, state: *const ServerState) !void {
    var recv_buf: [16 * 1024]u8 = undefined;
    var send_buf: [16 * 1024]u8 = undefined;
    var reader = stream.reader(io, &recv_buf);
    var writer = stream.writer(io, &send_buf);
    var http_server = std.http.Server.init(&reader.interface, &writer.interface);

    var request = http_server.receiveHead() catch |err| switch (err) {
        error.HttpHeadersInvalid, error.HttpHeadersOversize => return,
        else => return err,
    };

    const peer_local = isLoopbackAddress(stream.socket.address);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    request_method = request.head.method;
    const request_target = std.mem.sliceTo(request.head.target, '?');
    request_path_len = @min(request_target.len, request_path_buf.len);
    @memcpy(request_path_buf[0..request_path_len], request_target[0..request_path_len]);
    request_started_ns = std.Io.Clock.Timestamp.now(io, .awake).raw.toNanoseconds();
    request_logged = false;
    handleRequest(io, &request, arena_state.allocator(), state, peer_local) catch |err| {
        log.print("Handler error: {s}\n", .{@errorName(err)});
        if (!request_logged) {
            logRequest(io, @tagName(request_method), request_path_buf[0..request_path_len], .internal_server_error);
        }
    };
}

const ChatMsg = struct { role: []const u8, content: []const u8 };

fn historyDir(path: ?[]const u8) []const u8 {
    const p = path orelse "history/chat.json";
    // If path points to a .json file, use its parent dir. A relative file name
    // with no parent (for example "chat.json") uses the current directory.
    if (std.mem.endsWith(u8, p, ".json")) return std.fs.path.dirname(p) orelse ".";
    return p;
}

/// Cut rambling LM output at turn markers (rule 4: early exit / stop).
fn countApproxTokens(text: []const u8) usize {
    var n: usize = 0;
    var in_word = false;
    for (text) |c| {
        const ws = c == ' ' or c == '\n' or c == '\t' or c == '\r';
        if (!ws and !in_word) {
            in_word = true;
            n += 1;
        } else if (ws) {
            in_word = false;
        }
    }
    return if (n == 0) @min(text.len, 1) else n;
}

fn applyChatStop(input: LmReply, stop: ?[]const u8) LmReply {
    var result = input;
    if (stop) |s| {
        if (std.mem.indexOf(u8, result.text, s)) |idx| {
            result.text = result.text[0..idx];
        }
    }
    return result;
}

fn truncateAtStop(allocator: std.mem.Allocator, text: []const u8) []const u8 {
    const markers = [_][]const u8{ "\nUser:", "\nQ:", "\nHuman:", "\nAssistant:", "\n###" };
    var end: usize = text.len;
    for (markers) |m| {
        if (std.mem.indexOf(u8, text, m)) |idx| {
            if (idx < end) end = idx;
        }
    }
    // Also trim excessive trailing whitespace/newlines.
    const trimmed = std.mem.trimEnd(u8, text[0..end], " \t\r\n");
    if (trimmed.len == 0) return allocator.dupe(u8, text) catch text;
    return allocator.dupe(u8, trimmed) catch text;
}

fn ensureDir(io: std.Io, dir: []const u8) void {
    std.Io.Dir.cwd().createDirPath(io, dir) catch {};
}

fn profileNamePathAlloc(allocator: std.mem.Allocator, dir: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/profile_name.txt", .{dir});
}

fn profileMemoryPathAlloc(allocator: std.mem.Allocator, dir: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/profile_memory.txt", .{dir});
}

fn profileTopicPathAlloc(allocator: std.mem.Allocator, dir: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/profile_topic.txt", .{dir});
}

fn saveUserName(io: std.Io, history_path: ?[]const u8, name: []const u8) void {
    history_mutex.lock(io) catch return;
    defer history_mutex.unlock(io);
    const dir = historyDir(history_path);
    var buf: [256]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/profile_name.txt", .{dir}) catch return;
    writeFile(io, dir, path, name) catch {};
}

fn loadUserName(allocator: std.mem.Allocator, io: std.Io, history_path: ?[]const u8) ?[]const u8 {
    const dir = historyDir(history_path);
    const path = profileNamePathAlloc(allocator, dir) catch return null;
    const data = readFileMaybe(allocator, io, path) orelse return null;
    const name = std.mem.trim(u8, data, " \t\r\n");
    if (name.len == 0) return null;
    return name;
}

const max_memory_items: usize = 64;
const max_memory_line_len: usize = 240;

fn normalizeMemoryLine(text: []const u8) []const u8 {
    return std.mem.trim(u8, text, " \t\r\n");
}

fn loadMemoryLines(allocator: std.mem.Allocator, io: std.Io, history_path: ?[]const u8) ![][]const u8 {
    const dir = historyDir(history_path);
    const path = try profileMemoryPathAlloc(allocator, dir);
    defer allocator.free(path);
    const data = readFileMaybe(allocator, io, path) orelse return try allocator.alloc([]const u8, 0);
    defer allocator.free(data);
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |line| {
        const t = normalizeMemoryLine(line);
        if (t.len == 0) continue;
        try out.append(allocator, try allocator.dupe(u8, t));
    }
    return out.toOwnedSlice(allocator);
}

fn saveMemoryLines(allocator: std.mem.Allocator, io: std.Io, history_path: ?[]const u8, lines: []const []const u8) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    const start: usize = if (lines.len > max_memory_items) lines.len - max_memory_items else 0;
    for (lines[start..]) |line| {
        const t = normalizeMemoryLine(line);
        if (t.len == 0) continue;
        try out.appendSlice(allocator, t);
        try out.append(allocator, '\n');
    }
    const dir = historyDir(history_path);
    const path = try profileMemoryPathAlloc(allocator, dir);
    defer allocator.free(path);
    try writeFile(io, dir, path, out.items);
}

fn memoryLineEq(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(normalizeMemoryLine(a), normalizeMemoryLine(b));
}

fn rememberMemoryLine(allocator: std.mem.Allocator, io: std.Io, history_path: ?[]const u8, fact: []const u8) !bool {
    try history_mutex.lock(io);
    defer history_mutex.unlock(io);
    const t = normalizeMemoryLine(fact);
    if (t.len == 0 or t.len > max_memory_line_len) return false;
    const lines = try loadMemoryLines(allocator, io, history_path);
    var out: std.ArrayList([]const u8) = .empty;
    var replaced = false;
    for (lines) |line| {
        if (memoryLineEq(line, t)) {
            if (!replaced) {
                try out.append(allocator, t);
                replaced = true;
            }
            continue;
        }
        try out.append(allocator, line);
    }
    if (!replaced) try out.append(allocator, t);
    try saveMemoryLines(allocator, io, history_path, out.items);
    return true;
}

fn clearMemory(io: std.Io, history_path: ?[]const u8, clear_name: bool) void {
    history_mutex.lock(io) catch return;
    defer history_mutex.unlock(io);
    const dir = historyDir(history_path);
    var buf: [256]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/profile_memory.txt", .{dir}) catch return;
    std.Io.Dir.cwd().deleteFile(io, path) catch {
        writeFile(io, dir, path, "") catch {};
    };
    if (clear_name) {
        const name_path = std.fmt.bufPrint(&buf, "{s}/profile_name.txt", .{dir}) catch return;
        std.Io.Dir.cwd().deleteFile(io, name_path) catch {};
        const topic_path = std.fmt.bufPrint(&buf, "{s}/profile_topic.txt", .{dir}) catch return;
        std.Io.Dir.cwd().deleteFile(io, topic_path) catch {};
    }
}

fn saveTopic(io: std.Io, history_path: ?[]const u8, topic: []const u8) void {
    history_mutex.lock(io) catch return;
    defer history_mutex.unlock(io);
    const t = std.mem.trim(u8, topic, " \t\r\n.!?,");
    if (t.len == 0 or t.len > 80) return;
    const dir = historyDir(history_path);
    var buf: [256]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/profile_topic.txt", .{dir}) catch return;
    writeFile(io, dir, path, t) catch {};
}

fn loadTopic(allocator: std.mem.Allocator, io: std.Io, history_path: ?[]const u8) ?[]const u8 {
    const dir = historyDir(history_path);
    const path = profileTopicPathAlloc(allocator, dir) catch return null;
    defer allocator.free(path);
    const data = readFileMaybe(allocator, io, path) orelse return null;
    const t = std.mem.trim(u8, data, " \t\r\n");
    if (t.len == 0) return null;
    return t;
}

fn isPronounFollowUp(text: []const u8) bool {
    const cues = [_][]const u8{
        " she ",          " her ",        " hers ",       " he ",      " him ",       " his ",     " they ",      " them ",        " their ",
        " it ",           " its ",        " that person", " that guy", " that woman", " that man", " the killer", " the murderer", " this person",
        " that happened", " happened to",
    };
    // pad for simple matching
    var buf: [512]u8 = undefined;
    if (text.len + 2 > buf.len) return false;
    buf[0] = ' ';
    @memcpy(buf[1 .. 1 + text.len], text);
    buf[1 + text.len] = ' ';
    const padded = buf[0 .. text.len + 2];
    // lowercase copy
    var lower: [512]u8 = undefined;
    for (padded, 0..) |c, i| lower[i] = std.ascii.toLower(c);
    const lp = lower[0..padded.len];
    for (cues) |cue| {
        if (std.mem.indexOf(u8, lp, cue) != null) return true;
    }
    // starts with pronoun
    const starts = [_][]const u8{ "she ", "he ", "they ", "her ", "his ", "their ", "it ", "did she", "did he", "did they", "is she", "is he", "was she", "was he", "why did she", "why did he", "how did she", "how did he", "how did that", "why did that", "how that", "why that", "what if she", "what if he", "what if they" };
    for (starts) |pfx| {
        if (std.ascii.startsWithIgnoreCase(text, pfx)) return true;
    }
    return false;
}

fn extractTopic(text: []const u8) ?[]const u8 {
    const t = std.mem.trim(u8, text, " \t\r\n");
    const prefixes = [_][]const u8{
        "tell me about ",
        "who is ",
        "who was ",
        "what happened to ",
        "do you know ",
        "do you know about ",
    };
    for (prefixes) |pfx| {
        if (t.len > pfx.len and std.ascii.eqlIgnoreCase(t[0..pfx.len], pfx)) {
            const rest = std.mem.trim(u8, t[pfx.len..], " \t\r\n.!?");
            if (rest.len >= 2 and rest.len <= 80) return rest;
        }
    }
    // "Dyana was beautiful..." / "Princess Diana died..." take first capitalized
    // subject phrase before a linking/action verb.
    const seps = [_][]const u8{ " was ", " is ", " were ", " had ", " died", " got " };
    for (seps) |sep| {
        if (indexOfIgnoreCaseLocal(t, sep)) |idx| {
            if (idx >= 2 and idx <= 60) {
                const subj = std.mem.trim(u8, t[0..idx], " \t\r\n,");
                if (subj.len < 2) continue;
                if (!std.ascii.isUpper(subj[0])) continue;
                // Avoid generic sentence starters.
                if (std.ascii.eqlIgnoreCase(subj, "I") or std.ascii.eqlIgnoreCase(subj, "My") or std.ascii.eqlIgnoreCase(subj, "The") or std.ascii.eqlIgnoreCase(subj, "This") or std.ascii.eqlIgnoreCase(subj, "That") or std.ascii.eqlIgnoreCase(subj, "It") or std.ascii.eqlIgnoreCase(subj, "There")) continue;
                return subj;
            }
        }
    }
    return null;
}

fn rewriteFollowUp(allocator: std.mem.Allocator, question: []const u8, topic: []const u8) ![]const u8 {
    return std.fmt.allocPrint(allocator, "About {s}: {s}", .{ topic, question });
}

fn isMemoryListQuestion(text: []const u8) bool {
    const t = std.mem.trim(u8, text, " \t\r\n.!?");
    const patterns = [_][]const u8{
        "what do you remember",
        "what do you remember about me",
        "what did i tell you to remember",
        "show memory",
        "show memories",
        "list memory",
        "list memories",
    };
    for (patterns) |p| {
        if (std.ascii.eqlIgnoreCase(t, p)) return true;
    }
    return false;
}

fn isMemoryClearRequest(text: []const u8) bool {
    const t = std.mem.trim(u8, text, " \t\r\n.!?");
    const patterns = [_][]const u8{
        "forget memory",
        "forget memories",
        "clear memory",
        "clear memories",
        "forget everything you remember",
    };
    for (patterns) |p| {
        if (std.ascii.eqlIgnoreCase(t, p)) return true;
    }
    return false;
}

fn extractRememberFact(text: []const u8) ?[]const u8 {
    const t = std.mem.trim(u8, text, " \t\r\n");
    const markers = [_][]const u8{ "remember that ", "remember this: ", "remember: ", "remember " };
    for (markers) |m| {
        if (t.len <= m.len) continue;
        if (!std.ascii.eqlIgnoreCase(t[0..m.len], m)) continue;
        const fact = std.mem.trim(u8, t[m.len..], " \t\r\n.!?");
        if (fact.len < 2 or fact.len > max_memory_line_len) return null;
        // Avoid capturing generic command-like phrases.
        if (std.ascii.eqlIgnoreCase(fact, "my name") or std.ascii.eqlIgnoreCase(fact, "that")) return null;
        return fact;
    }
    return null;
}

fn extractPersonalFact(text: []const u8) ?[]const u8 {
    const t = std.mem.trim(u8, text, " \t\r\n");
    // Keep this conservative: short declarative "my ... is ..." / "i ...".
    if (t.len == 0 or t.len > max_memory_line_len) return null;
    if (std.mem.indexOfScalar(u8, t, '?') != null) return null;
    const lower_prefixes = [_][]const u8{
        "my favorite ",
        "my favourite ",
        "my birthday is ",
        "my age is ",
        "i live in ",
        "i am from ",
        "i work as ",
        "i work at ",
        "i study ",
    };
    for (lower_prefixes) |p| {
        if (t.len > p.len and std.ascii.eqlIgnoreCase(t[0..p.len], p)) {
            return std.mem.trim(u8, t, " \t\r\n.!?");
        }
    }
    // Generic "my X is Y" but avoid "my name is ..." (handled separately).
    if (std.ascii.startsWithIgnoreCase(t, "my ") and indexOfIgnoreCaseLocal(t, " is ") != null) {
        if (std.ascii.startsWithIgnoreCase(t, "my name is ")) return null;
        return std.mem.trim(u8, t, " \t\r\n.!?");
    }
    return null;
}

fn tokenOverlapScore(query: []const u8, line: []const u8) usize {
    var score: usize = 0;
    var it = std.mem.tokenizeAny(u8, query, " \t\r\n.,!?;:\"'()[]{}<>");
    while (it.next()) |tok| {
        if (tok.len < 3) continue;
        if (isKeyStopWord(tok)) continue;
        if (containsIgnoreCase(line, tok)) score += 1;
    }
    return score;
}

fn indexOfIgnoreCaseLocal(haystack: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0) return 0;
    if (haystack.len < needle.len) return null;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return i;
    }
    return null;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    return indexOfIgnoreCaseLocal(haystack, needle) != null;
}

fn isPersonalRecallQuestion(question: []const u8) bool {
    const cues = [_][]const u8{
        "my ", " i ", " me ", "mine", "remember", "did i", "do i", "what was", "what is my", "who am i",
    };
    // pad with spaces for simple contains checks
    return blk: {
        for (cues) |cue| {
            if (containsIgnoreCase(question, cue)) break :blk true;
        }
        break :blk false;
    };
}

fn recallMemory(allocator: std.mem.Allocator, io: std.Io, history_path: ?[]const u8, question: []const u8) !?[]const u8 {
    const lines = try loadMemoryLines(allocator, io, history_path);
    if (lines.len == 0) return null;
    const personal = isPersonalRecallQuestion(question);
    var best: ?[]const u8 = null;
    var best_score: usize = 0;
    for (lines) |line| {
        const score = tokenOverlapScore(question, line);
        if (score > best_score) {
            best_score = score;
            best = line;
        }
    }
    if (best == null) return null;
    const min_score: usize = if (personal) 1 else 2;
    if (best_score < min_score) return null;
    // For non-personal questions require stronger overlap to avoid hijacking QA.
    if (!personal and best_score < 3) return null;
    return try std.fmt.allocPrint(allocator, "From what you told me: {s}.", .{best.?});
}

/// Deterministic answers that make gx_ai feel smarter without the LM:
/// remembering the user's name and solving simple arithmetic.
fn handleSkill(arena: std.mem.Allocator, io: std.Io, history_path: ?[]const u8, question: []const u8) !?[]const u8 {
    const extracted_name = skills.extractName(question);
    if (extracted_name) |name| saveUserName(io, history_path, name);

    if (isMemoryClearRequest(question)) {
        const clear_name = containsIgnoreCase(question, "everything") or containsIgnoreCase(question, "all");
        clearMemory(io, history_path, clear_name);
        return try arena.dupe(u8, if (clear_name) "Cleared saved memory and profile." else "Cleared saved memory.");
    }

    if (extractRememberFact(question)) |fact| {
        _ = try rememberMemoryLine(arena, io, history_path, fact);
        if (extracted_name) |name| {
            return try std.fmt.allocPrint(arena, "Got it, {s}. I will remember: {s}.", .{ name, fact });
        }
        return try std.fmt.allocPrint(arena, "Got it. I will remember: {s}.", .{fact});
    }

    if (skills.isNameQuestion(question)) {
        if (extracted_name) |name| {
            return try std.fmt.allocPrint(arena, "Your name is {s}.", .{name});
        }
        if (loadUserName(arena, io, history_path)) |name| {
            return try std.fmt.allocPrint(arena, "Your name is {s}.", .{name});
        }
        return try arena.dupe(u8, "I don't know your name yet. Say \"my name is ...\" and I will remember it.");
    }

    if (isMemoryListQuestion(question)) {
        const lines = try loadMemoryLines(arena, io, history_path);
        if (lines.len == 0) return try arena.dupe(u8, "I don't have any saved memories yet. Say \"remember ...\" and I will store it.");
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(arena, "I remember:\n");
        const start: usize = if (lines.len > 10) lines.len - 10 else 0;
        for (lines[start..], 0..) |line, i| {
            if (i != 0) try out.appendSlice(arena, "\n");
            try out.appendSlice(arena, "- ");
            try out.appendSlice(arena, line);
        }
        return try out.toOwnedSlice(arena);
    }

    if (extracted_name) |name| {
        // Also store as memory note for general recall.
        const note = try std.fmt.allocPrint(arena, "user's name is {s}", .{name});
        _ = rememberMemoryLine(arena, io, history_path, note) catch false;
        return try std.fmt.allocPrint(arena, "Got it, {s}. I will remember your name.", .{name});
    }

    if (extractPersonalFact(question)) |fact| {
        _ = try rememberMemoryLine(arena, io, history_path, fact);
        return try std.fmt.allocPrint(arena, "Got it. I will remember: {s}.", .{fact});
    }

    // Recall from saved memory for explicit questions.
    const trimmed_q = std.mem.trim(u8, question, " \t\r\n");
    if (trimmed_q.len > 0 and std.mem.indexOfScalar(u8, trimmed_q, '?') != null) {
        if (try recallMemory(arena, io, history_path, trimmed_q)) |answer| return answer;
    }

    if (try skills.arithmeticAnswer(arena, question)) |result| return result;
    if (try skills.answer(arena, io, question)) |result| return result;
    return null;
}

fn sessionFileAlloc(allocator: std.mem.Allocator, dir: []const u8, id: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/sessions/{s}.json", .{ dir, id });
}
fn sessionsIndexPathAlloc(allocator: std.mem.Allocator, dir: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/sessions/index.json", .{dir});
}
fn currentPathAlloc(allocator: std.mem.Allocator, dir: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/sessions/current.txt", .{dir});
}

// History files are read up to this size. Saves stay below `max_history_save_bytes`,
// so a normal history file never hits the read limit.
const max_history_read_bytes = 16 * 1024 * 1024;
const max_history_save_bytes = 8 * 1024 * 1024;

fn readFileMaybe(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_history_read_bytes)) catch null;
}

/// Read a history file. A missing file returns null; other errors (for example
/// a file that is too large or cannot be read) are returned to the caller.
fn readHistoryFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_history_read_bytes)) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
}

fn writeFile(io: std.Io, dir: []const u8, path: []const u8, bytes: []const u8) !void {
    ensureDir(io, dir);
    if (std.fs.path.dirname(path)) |d| ensureDir(io, d);
    // Write to a temporary file and replace the destination atomically, so
    // readers never see a truncated or partially written file.
    var atomic_file = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
    defer atomic_file.deinit(io);
    try atomic_file.file.writeStreamingAll(io, bytes);
    try atomic_file.file.sync(io);
    try atomic_file.replace(io);
}

pub fn validSessionId(id: []const u8) bool {
    if (id.len == 0 or id.len > 64) return false;
    for (id) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '-' and c != '_') return false;
    }
    return true;
}

fn currentSessionId(allocator: std.mem.Allocator, io: std.Io, dir: []const u8) ![]u8 {
    const cp = try currentPathAlloc(allocator, dir);
    defer allocator.free(cp);
    if (readFileMaybe(allocator, io, cp)) |data| {
        defer allocator.free(data);
        const id = std.mem.trim(u8, data, " \t\r\n");
        if (validSessionId(id)) return try allocator.dupe(u8, id);
    }
    // migrate old single-file history if present
    const old_path = try std.fmt.allocPrint(allocator, "{s}/chat.json", .{dir});
    defer allocator.free(old_path);
    const new_id = try makeSessionId(allocator, io);
    try setCurrentSession(allocator, io, dir, new_id);
    if (readFileMaybe(allocator, io, old_path)) |old_data| {
        defer allocator.free(old_data);
        const sp = try sessionFileAlloc(allocator, dir, new_id);
        defer allocator.free(sp);
        try writeFile(io, dir, sp, old_data);
        const title = firstUserTitle(allocator, old_data) catch try allocator.dupe(u8, "Previous chat");
        try upsertSessionIndex(allocator, io, dir, new_id, title);
    } else {
        const sp = try sessionFileAlloc(allocator, dir, new_id);
        defer allocator.free(sp);
        try writeFile(io, dir, sp, "[]\n");
        try upsertSessionIndex(allocator, io, dir, new_id, "New chat");
    }
    return new_id;
}

fn setCurrentSession(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, id: []const u8) !void {
    const cp = try currentPathAlloc(allocator, dir);
    defer allocator.free(cp);
    try writeFile(io, dir, cp, id);
}

fn makeSessionId(allocator: std.mem.Allocator, io: std.Io) ![]u8 {
    // Wall-clock time does not restart on reboot. Random bytes keep IDs unique
    // when two sessions are made at the same time.
    const ts_ns = std.Io.Clock.Timestamp.now(io, .real).raw.toNanoseconds();
    var rand_bytes: [6]u8 = undefined;
    std.Io.random(io, &rand_bytes);
    const hex = std.fmt.bytesToHex(rand_bytes, .lower);
    return std.fmt.allocPrint(allocator, "s{d}-{s}", .{ ts_ns, &hex });
}

fn loadHistoryById(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, id: []const u8) ![]ChatMsg {
    const sp = try sessionFileAlloc(allocator, dir, id);
    defer allocator.free(sp);
    const data = (try readHistoryFile(allocator, io, sp)) orelse return try allocator.alloc(ChatMsg, 0);
    defer allocator.free(data);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch return try allocator.alloc(ChatMsg, 0);
    defer parsed.deinit();
    if (parsed.value != .array) return try allocator.alloc(ChatMsg, 0);
    var out: std.ArrayList(ChatMsg) = .empty;
    for (parsed.value.array.items) |item| {
        if (item != .object) continue;
        const role_v = item.object.get("role") orelse continue;
        const content_v = item.object.get("content") orelse continue;
        if (role_v != .string or content_v != .string) continue;
        const role = if (std.mem.eql(u8, role_v.string, "assistant")) "assistant" else if (std.mem.eql(u8, role_v.string, "user")) "user" else continue;
        try out.append(allocator, .{ .role = role, .content = try allocator.dupe(u8, content_v.string) });
    }
    return out.toOwnedSlice(allocator);
}

fn saveHistoryById(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, id: []const u8, msgs: []const ChatMsg) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("[");
    for (msgs, 0..) |m, i| {
        if (i != 0) try w.writeByte(',');
        try w.writeAll("{\"role\":");
        try writeJsonString(w, m.role);
        try w.writeAll(",\"content\":");
        try writeJsonString(w, m.content);
        try w.writeByte('}');
    }
    try w.writeAll("]\n");
    const bytes = try out.toOwnedSlice();
    defer allocator.free(bytes);
    const sp = try sessionFileAlloc(allocator, dir, id);
    defer allocator.free(sp);
    try writeFile(io, dir, sp, bytes);
}

fn firstUserTitle(allocator: std.mem.Allocator, json_bytes: []const u8) ![]u8 {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return try allocator.dupe(u8, "New chat");
    defer parsed.deinit();
    if (parsed.value != .array) return try allocator.dupe(u8, "New chat");
    for (parsed.value.array.items) |item| {
        if (item != .object) continue;
        const role_v = item.object.get("role") orelse continue;
        const content_v = item.object.get("content") orelse continue;
        if (role_v != .string or content_v != .string) continue;
        if (!std.mem.eql(u8, role_v.string, "user")) continue;
        const text = std.mem.trim(u8, content_v.string, " \t\r\n");
        const title = truncateUtf8(text, 40);
        if (title.len == 0) break;
        return try allocator.dupe(u8, title);
    }
    return try allocator.dupe(u8, "New chat");
}

/// Truncate `text` to at most `max_bytes` without splitting a UTF-8 codepoint.
pub fn truncateUtf8(text: []const u8, max_bytes: usize) []const u8 {
    if (text.len <= max_bytes) return text;
    var end = max_bytes;
    while (end > 0 and (text[end] & 0xC0) == 0x80) end -= 1;
    return text[0..end];
}

const SessionMeta = struct { id: []const u8, title: []const u8 };

fn readSessionsIndex(allocator: std.mem.Allocator, io: std.Io, dir: []const u8) ![]SessionMeta {
    const ip = try sessionsIndexPathAlloc(allocator, dir);
    defer allocator.free(ip);
    const data = readFileMaybe(allocator, io, ip) orelse return try allocator.alloc(SessionMeta, 0);
    defer allocator.free(data);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch return try allocator.alloc(SessionMeta, 0);
    defer parsed.deinit();
    if (parsed.value != .array) return try allocator.alloc(SessionMeta, 0);
    var out: std.ArrayList(SessionMeta) = .empty;
    for (parsed.value.array.items) |item| {
        if (item != .object) continue;
        const idv = item.object.get("id") orelse continue;
        const tv = item.object.get("title") orelse continue;
        if (idv != .string or tv != .string) continue;
        try out.append(allocator, .{ .id = try allocator.dupe(u8, idv.string), .title = try allocator.dupe(u8, tv.string) });
    }
    return out.toOwnedSlice(allocator);
}

fn writeSessionsIndex(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, items: []const SessionMeta) !void {
    const ip = try sessionsIndexPathAlloc(allocator, dir);
    defer allocator.free(ip);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("[");
    for (items, 0..) |it, i| {
        if (i != 0) try w.writeByte(',');
        try w.writeAll("{\"id\":");
        try writeJsonString(w, it.id);
        try w.writeAll(",\"title\":");
        try writeJsonString(w, it.title);
        try w.writeByte('}');
    }
    try w.writeAll("]\n");
    const bytes = try out.toOwnedSlice();
    defer allocator.free(bytes);
    try writeFile(io, dir, ip, bytes);
}

fn upsertSessionIndex(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, id: []const u8, title: []const u8) !void {
    const items = try readSessionsIndex(allocator, io, dir);
    var list: std.ArrayList(SessionMeta) = .empty;
    try list.append(allocator, .{ .id = try allocator.dupe(u8, id), .title = try allocator.dupe(u8, title) });
    for (items) |it| {
        if (std.mem.eql(u8, it.id, id)) continue;
        try list.append(allocator, it);
    }
    try writeSessionsIndex(allocator, io, dir, list.items);
}

fn deleteSessionFromIndex(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, id: []const u8) !void {
    const ip = try sessionsIndexPathAlloc(allocator, dir);
    defer allocator.free(ip);
    const data = readFileMaybe(allocator, io, ip) orelse return;
    defer allocator.free(data);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .array) return;
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("[");
    var first = true;
    for (parsed.value.array.items) |item| {
        if (item != .object) continue;
        const idv = item.object.get("id") orelse continue;
        if (idv != .string) continue;
        if (std.mem.eql(u8, idv.string, id)) continue;
        const tv = item.object.get("title") orelse continue;
        if (tv != .string) continue;
        if (!first) try w.writeByte(',');
        first = false;
        try w.writeAll("{\"id\":");
        try writeJsonString(w, idv.string);
        try w.writeAll(",\"title\":");
        try writeJsonString(w, tv.string);
        try w.writeByte('}');
    }
    try w.writeAll("]\n");
    const bytes = try out.toOwnedSlice();
    defer allocator.free(bytes);
    try writeFile(io, dir, ip, bytes);
}

fn appendHistory(state: *const ServerState, io: std.Io, user: []const u8, assistant: []const u8) void {
    history_mutex.lock(io) catch return;
    defer history_mutex.unlock(io);
    const dir = historyDir(state.history_path);
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const id = currentSessionId(a, io, dir) catch return;
    const msgs = loadHistoryById(a, io, dir, id) catch |err| {
        // Do not overwrite a history file we could not read.
        log.print("History not updated: {s}\n", .{@errorName(err)});
        return;
    };
    var list: std.ArrayList(ChatMsg) = .empty;
    list.appendSlice(a, msgs) catch return;
    const was_empty = list.items.len == 0;
    list.append(a, .{ .role = "user", .content = user }) catch return;
    list.append(a, .{ .role = "assistant", .content = assistant }) catch return;
    var start_idx: usize = if (list.items.len > 200) list.items.len - 200 else 0;
    // Keep the saved file below the read limit, so old chats are not cut off by size.
    var total_bytes: usize = 2;
    for (list.items[start_idx..]) |m| total_bytes += m.role.len + m.content.len * 2 + 32;
    while (total_bytes > max_history_save_bytes and start_idx + 2 < list.items.len) {
        const m = list.items[start_idx];
        total_bytes -= m.role.len + m.content.len * 2 + 32;
        start_idx += 1;
    }
    saveHistoryById(a, io, dir, id, list.items[start_idx..]) catch return;
    if (was_empty) {
        const title = truncateUtf8(user, 40);
        upsertSessionIndex(a, io, dir, id, title) catch {};
    }
}

fn clearHistory(state: *const ServerState, io: std.Io) void {
    history_mutex.lock(io) catch return;
    defer history_mutex.unlock(io);
    const dir = historyDir(state.history_path);
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const id = currentSessionId(a, io, dir) catch return;
    saveHistoryById(a, io, dir, id, &.{}) catch {};
}

fn deleteHistoryMessage(state: *const ServerState, io: std.Io, index: usize) bool {
    history_mutex.lock(io) catch return false;
    defer history_mutex.unlock(io);
    const dir = historyDir(state.history_path);
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const id = currentSessionId(a, io, dir) catch return false;
    const msgs = loadHistoryById(a, io, dir, id) catch return false;
    if (index >= msgs.len) return false;
    var list: std.ArrayList(ChatMsg) = .empty;
    for (msgs, 0..) |m, i| {
        if (i != index) list.append(a, m) catch return false;
    }
    saveHistoryById(a, io, dir, id, list.items) catch return false;
    return true;
}

/// Append the user's name and recent web chat lines to an LM prompt.
fn appendHistoryContext(allocator: std.mem.Allocator, io: std.Io, history_path: ?[]const u8, out: *std.ArrayList(u8)) !void {
    if (loadUserName(allocator, io, history_path)) |name| {
        try out.appendSlice(allocator, "User name: ");
        try out.appendSlice(allocator, name);
        try out.appendSlice(allocator, ".\n");
    }
    if (loadMemoryLines(allocator, io, history_path) catch null) |mem_lines| {
        if (mem_lines.len > 0) {
            try out.appendSlice(allocator, "Remembered facts:\n");
            const start: usize = if (mem_lines.len > 6) mem_lines.len - 6 else 0;
            for (mem_lines[start..]) |line| {
                try out.appendSlice(allocator, "- ");
                const clipped = if (line.len > 120) line[0..120] else line;
                try out.appendSlice(allocator, clipped);
                if (line.len > 120) try out.appendSlice(allocator, "...");
                try out.appendSlice(allocator, "\n");
            }
        }
    }
    const dir = historyDir(history_path);
    const id = currentSessionId(allocator, io, dir) catch return error.HistoryUnavailable;
    const msgs = loadHistoryById(allocator, io, dir, id) catch return error.HistoryUnavailable;
    const max_msgs: usize = 12;
    const start_idx: usize = if (msgs.len > max_msgs) msgs.len - max_msgs else 0;
    for (msgs[start_idx..]) |m| {
        try out.appendSlice(allocator, if (std.mem.eql(u8, m.role, "user")) "User: " else "Assistant: ");
        const content = if (m.content.len > 320) m.content[0..320] else m.content;
        try out.appendSlice(allocator, content);
        if (m.content.len > 320) try out.appendSlice(allocator, "...");
        try out.appendSlice(allocator, "\n");
    }
}

fn buildLmPrompt(allocator: std.mem.Allocator, io: std.Io, history_path: ?[]const u8, question: []const u8, facts_context: []const u8, include_history: bool) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    if (facts_context.len > 0) {
        try out.appendSlice(allocator, "Known facts:\n");
        try out.appendSlice(allocator, facts_context);
        try out.appendSlice(allocator, "\n");
    }
    // Only the web chat page uses stored history. API callers get a prompt
    // built from their own question and the retrieved facts only.
    if (include_history) {
        appendHistoryContext(allocator, io, history_path, &out) catch return question;
    }
    try out.appendSlice(allocator, "User: ");
    try out.appendSlice(allocator, question);
    try out.appendSlice(allocator, "\nAssistant:");
    return out.toOwnedSlice(allocator);
}

/// Build a prompt that asks the LM to rewrite one QA fact as a short answer.
fn buildRephrasePrompt(
    allocator: std.mem.Allocator,
    io: std.Io,
    history_path: ?[]const u8,
    question: []const u8,
    fact: qa.Fact,
    include_history: bool,
) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    if (include_history) {
        appendHistoryContext(allocator, io, history_path, &out) catch return question;
    }
    // Keep the fact and the answer cue at the end. A small LM with a short
    // context then still sees the fact when the prompt is clipped.
    try out.appendSlice(allocator, "Question: ");
    try out.appendSlice(allocator, question);
    try out.appendSlice(allocator, "\n\nUse only the fact below. Rewrite it as one short, direct answer to the question. Do not add headings, lists, or new facts.\n\nFact:\nQ: ");
    try out.appendSlice(allocator, fact.q);
    try out.appendSlice(allocator, "\nA: ");
    try out.appendSlice(allocator, fact.a);
    if (fact.title.len > 0) {
        try out.appendSlice(allocator, "\nTitle: ");
        try out.appendSlice(allocator, fact.title);
    }
    if (fact.context.len > 0) {
        try out.appendSlice(allocator, "\nContext: ");
        const cap: usize = 512;
        if (fact.context.len > cap) {
            try out.appendSlice(allocator, fact.context[0..cap]);
            try out.appendSlice(allocator, "...");
        } else {
            try out.appendSlice(allocator, fact.context);
        }
    }
    try out.appendSlice(allocator, "\n\nShort answer:");
    return out.toOwnedSlice(allocator);
}

const word_separators = " \t\r\n.,!?;:'\"()[]{}<>/\\-_|*";

fn isKeyStopWord(word: []const u8) bool {
    const stops = [_][]const u8{
        "that",   "this",   "with",    "from",  "they",  "them",  "their", "there", "these", "those",
        "what",   "when",   "where",   "which", "while", "have",  "does",  "will",  "would", "could",
        "should", "about",  "because", "into",  "over",  "under", "than",  "then",  "also",  "only",
        "some",   "such",   "used",    "make",  "made",  "like",  "each",  "other", "very",  "more",
        "most",   "much",   "many",    "your",  "being", "been",  "here",  "just",  "same",  "both",
        "after",  "before",
    };
    for (stops) |s| {
        if (std.ascii.eqlIgnoreCase(word, s)) return true;
    }
    return false;
}

fn wordInList(list: []const []const u8, word: []const u8) bool {
    for (list) |w| {
        if (std.ascii.eqlIgnoreCase(w, word)) return true;
    }
    return false;
}

fn wordHasDigit(word: []const u8) bool {
    for (word) |c| {
        if (std.ascii.isDigit(c)) return true;
    }
    return false;
}

fn collectNumbers(text: []const u8, out: *[64][]const u8, len: *usize) void {
    var i: usize = 0;
    while (i < text.len) {
        if (std.ascii.isDigit(text[i])) {
            const start = i;
            while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
            if (len.* < out.len) {
                out[len.*] = text[start..i];
                len.* += 1;
            }
        } else {
            i += 1;
        }
    }
}

/// True when a rephrased reply stays on the selected QA fact: it is not empty,
/// shares key words with the fact, and adds no number that the fact lacks.
pub fn rephraseGrounded(reply: []const u8, fact: qa.Fact) bool {
    const trimmed = std.mem.trim(u8, reply, " \t\r\n");
    if (trimmed.len == 0) return false;

    var reply_toks_buf: [256][]const u8 = undefined;
    var reply_toks_len: usize = 0;
    var rit = std.mem.tokenizeAny(u8, reply, word_separators);
    while (rit.next()) |w| {
        if (reply_toks_len >= reply_toks_buf.len) break;
        reply_toks_buf[reply_toks_len] = w;
        reply_toks_len += 1;
    }
    const reply_toks = reply_toks_buf[0..reply_toks_len];
    if (reply_toks.len == 0) return false;

    // Reject any number in the reply that does not appear in the fact.
    var reply_nums_buf: [64][]const u8 = undefined;
    var reply_nums_len: usize = 0;
    collectNumbers(reply, &reply_nums_buf, &reply_nums_len);
    if (reply_nums_len > 0) {
        var fact_nums_buf: [64][]const u8 = undefined;
        var fact_nums_len: usize = 0;
        collectNumbers(fact.q, &fact_nums_buf, &fact_nums_len);
        collectNumbers(fact.a, &fact_nums_buf, &fact_nums_len);
        collectNumbers(fact.title, &fact_nums_buf, &fact_nums_len);
        collectNumbers(fact.context, &fact_nums_buf, &fact_nums_len);
        for (reply_nums_buf[0..reply_nums_len]) |rnum| {
            var found = false;
            for (fact_nums_buf[0..fact_nums_len]) |fnum| {
                if (std.mem.eql(u8, rnum, fnum)) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
    }

    // The reply must share key words from the fact (at least two when the fact has two).
    var key_buf: [64][]const u8 = undefined;
    var key_len: usize = 0;
    inline for (.{ fact.q, fact.a, fact.title }) |part| {
        var kit = std.mem.tokenizeAny(u8, part, word_separators);
        while (kit.next()) |w| {
            if (w.len < 4 or w.len > 32) continue;
            if (wordHasDigit(w)) continue;
            if (isKeyStopWord(w)) continue;
            if (wordInList(key_buf[0..key_len], w)) continue;
            if (key_len >= key_buf.len) continue;
            key_buf[key_len] = w;
            key_len += 1;
        }
    }
    if (key_len == 0) return true;
    var shared: usize = 0;
    for (key_buf[0..key_len]) |k| {
        if (wordInList(reply_toks, k)) shared += 1;
    }
    return shared >= @min(key_len, 2);
}

/// Ask the LM to rephrase one QA fact as a short answer. Returns null on failure.
fn generateRephrase(
    io: std.Io,
    arena: std.mem.Allocator,
    state: *const ServerState,
    lm: *LmBackend,
    from_ui: bool,
    question: []const u8,
    fact: qa.Fact,
    max_new: usize,
    temperature: f64,
) ?LmReply {
    const prompt = if (from_ui) blk: {
        history_mutex.lock(io) catch break :blk question;
        defer history_mutex.unlock(io);
        break :blk buildRephrasePrompt(arena, io, state.history_path, question, fact, true) catch question;
    } else buildRephrasePrompt(arena, io, state.history_path, question, fact, false) catch question;
    return lm.generate(io, arena, prompt, max_new, temperature) catch null;
}

/// Ask the LM with grounded context. Returns null when the LM fails.
fn generateGrounded(
    io: std.Io,
    arena: std.mem.Allocator,
    state: *const ServerState,
    lm: *LmBackend,
    from_ui: bool,
    question: []const u8,
    facts_context: []const u8,
    max_new: usize,
    temperature: f64,
) ?LmReply {
    const prompt = if (from_ui) blk: {
        history_mutex.lock(io) catch break :blk question;
        defer history_mutex.unlock(io);
        break :blk buildLmPrompt(arena, io, state.history_path, question, facts_context, true) catch question;
    } else buildLmPrompt(arena, io, state.history_path, question, facts_context, false) catch question;
    return lm.generate(io, arena, prompt, max_new, temperature) catch null;
}

fn historyJson(allocator: std.mem.Allocator, io: std.Io, path: ?[]const u8) ![]const u8 {
    const dir = historyDir(path);
    const id = try currentSessionId(allocator, io, dir);
    const msgs = try loadHistoryById(allocator, io, dir, id);
    var out: std.Io.Writer.Allocating = .init(allocator);
    const w = &out.writer;
    try w.writeAll("{\"id\":");
    try writeJsonString(w, id);
    try w.writeAll(",\"messages\":[");
    for (msgs, 0..) |m, i| {
        if (i != 0) try w.writeByte(',');
        try w.writeAll("{\"role\":");
        try writeJsonString(w, m.role);
        try w.writeAll(",\"content\":");
        try writeJsonString(w, m.content);
        try w.writeByte('}');
    }
    try w.writeAll("]}");
    return out.toOwnedSlice();
}

fn sessionsJson(allocator: std.mem.Allocator, io: std.Io, path: ?[]const u8) ![]const u8 {
    try history_mutex.lock(io);
    defer history_mutex.unlock(io);
    const dir = historyDir(path);
    const id = try currentSessionId(allocator, io, dir);
    const items = readSessionsIndex(allocator, io, dir) catch &.{};
    var out: std.Io.Writer.Allocating = .init(allocator);
    const w = &out.writer;
    try w.writeAll("{\"current\":");
    try writeJsonString(w, id);
    try w.writeAll(",\"sessions\":[");
    for (items, 0..) |it, i| {
        if (i != 0) try w.writeByte(',');
        try w.writeAll("{\"id\":");
        try writeJsonString(w, it.id);
        try w.writeAll(",\"title\":");
        try writeJsonString(w, it.title);
        try w.writeByte('}');
    }
    try w.writeAll("]}");
    return out.toOwnedSlice();
}

fn isServerModelName(state: *const ServerState, requested: []const u8) bool {
    return std.mem.eql(u8, requested, model_name) or std.mem.eql(u8, requested, state.model_name);
}

fn handleRequest(
    io: std.Io,
    request: *std.http.Server.Request,
    arena: std.mem.Allocator,
    state: *const ServerState,
    peer_local: bool,
) !void {
    const target = std.mem.sliceTo(request.head.target, '?');
    // The web chat page sends `X-GX-UI: 1`. Read headers before the body,
    // because iterateHeaders only works while the head is the last read part.
    const from_ui = hasHeader(request, "x-gx-ui");

    if (api_token) |token| {
        if (request.head.method != .OPTIONS and std.mem.startsWith(u8, target, "/v1/")) {
            var authorized = false;
            var it = request.iterateHeaders();
            while (it.next()) |h| {
                if (std.ascii.eqlIgnoreCase(h.name, "authorization")) {
                    const v = std.mem.trim(u8, h.value, " ");
                    if (std.mem.startsWith(u8, v, "Bearer ") and constantTimeEqual(v[7..], token)) authorized = true;
                }
            }
            if (!authorized) {
                try respond(io, request, .unauthorized, "application/json", "{\"error\":{\"message\":\"Unauthorized.\",\"type\":\"invalid_request_error\"}}", &.{});
                return;
            }
        }
    }

    if (request.head.method == .OPTIONS) {
        try respond(io, request, .no_content, "text/plain", "", &.{
            .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
            .{ .name = "access-control-allow-headers", .value = "content-type, authorization" },
        });
        return;
    }

    // Block browser POSTs from other sites. Requests without an Origin header
    // (curl, CLI tools) pass. Same-origin and GX_CORS_ORIGIN are allowed.
    if (request.head.method == .POST and isCrossOriginPost(request)) {
        try sendError(io, request, arena, .forbidden, "Cross-origin POST is not allowed.");
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/metrics")) {
        if (!peer_local) {
            try sendError(io, request, arena, .forbidden, "Metrics are only available from localhost.");
            return;
        }
        const body = try metricsText(arena, io);
        try respond(io, request, .ok, "text/plain; charset=utf-8", body, &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/")) {
        try respond(io, request, .ok, "text/html; charset=utf-8", chat_page, &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/health")) {
        try respond(io, request, .ok, "application/json", "{\"status\":\"ok\"}", &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/ready")) {
        var out: std.Io.Writer.Allocating = .init(arena);
        const w = &out.writer;
        try w.writeAll("{\"status\":\"ready\",\"mode\":");
        try writeJsonString(w, state.mode);
        try w.writeAll(",\"model\":");
        try writeJsonString(w, state.model_name);
        try w.writeAll("}");
        try respond(io, request, .ok, "application/json", out.written(), &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/v1/models")) {
        var out: std.Io.Writer.Allocating = .init(arena);
        const w = &out.writer;
        try w.writeAll("{\"object\":\"list\",\"data\":[{\"id\":");
        try writeJsonString(w, state.model_name);
        try w.writeAll(",\"object\":\"model\",\"created\":0,\"owned_by\":\"gx_ai\"}]}");
        try respond(io, request, .ok, "application/json", out.written(), &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/v1/history")) {
        try history_mutex.lock(io);
        defer history_mutex.unlock(io);
        const json = historyJson(arena, io, state.history_path) catch {
            try sendError(io, request, arena, .internal_server_error, "Could not read history.");
            return;
        };
        try respond(io, request, .ok, "application/json", json, &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/history/clear")) {
        clearHistory(state, io);
        try respond(io, request, .ok, "application/json", "{\"ok\":true}", &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/history/delete-message")) {
        var body_buf: [1024]u8 = undefined;
        const body_reader = request.readerExpectContinue(&body_buf) catch {
            try sendError(io, request, arena, .bad_request, "Bad body.");
            return;
        };
        const body = body_reader.allocRemaining(arena, .limited(16 * 1024)) catch {
            try sendError(io, request, arena, .bad_request, "Bad body.");
            return;
        };
        const parsed = std.json.parseFromSlice(std.json.Value, arena, body, .{}) catch {
            try sendError(io, request, arena, .bad_request, "Invalid JSON.");
            return;
        };
        if (parsed.value != .object) {
            try sendError(io, request, arena, .bad_request, "Expected JSON object.");
            return;
        }
        const idx_v = parsed.value.object.get("index") orelse {
            try sendError(io, request, arena, .bad_request, "Missing index.");
            return;
        };
        if (idx_v != .integer or idx_v.integer < 0) {
            try sendError(io, request, arena, .bad_request, "Invalid index.");
            return;
        }
        _ = deleteHistoryMessage(state, io, @intCast(idx_v.integer));
        try respond(io, request, .ok, "application/json", "{\"ok\":true}", &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/v1/sessions")) {
        const json = try sessionsJson(arena, io, state.history_path);
        try respond(io, request, .ok, "application/json", json, &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/sessions/new")) {
        try history_mutex.lock(io);
        defer history_mutex.unlock(io);
        const dir = historyDir(state.history_path);
        const id = makeSessionId(arena, io) catch {
            try sendError(io, request, arena, .internal_server_error, "Could not create session.");
            return;
        };
        const sp = sessionFileAlloc(arena, dir, id) catch {
            try sendError(io, request, arena, .internal_server_error, "Could not create session.");
            return;
        };
        writeFile(io, dir, sp, "[]\n") catch {};
        setCurrentSession(arena, io, dir, id) catch {};
        // don't add to sidebar until first message is sent
        try respond(io, request, .ok, "application/json", "{\"ok\":true}", &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/sessions/open")) {
        var body_buf: [1024]u8 = undefined;
        const body_reader = request.readerExpectContinue(&body_buf) catch {
            try sendError(io, request, arena, .bad_request, "Bad body.");
            return;
        };
        const body = body_reader.allocRemaining(arena, .limited(16 * 1024)) catch {
            try sendError(io, request, arena, .bad_request, "Bad body.");
            return;
        };
        const id = jsonGetString(arena, body, "id") orelse {
            try sendError(io, request, arena, .bad_request, "Missing id.");
            return;
        };
        if (!validSessionId(id)) {
            try sendError(io, request, arena, .bad_request, "Invalid id.");
            return;
        }
        try history_mutex.lock(io);
        defer history_mutex.unlock(io);
        const dir = historyDir(state.history_path);
        setCurrentSession(arena, io, dir, id) catch {};
        try respond(io, request, .ok, "application/json", "{\"ok\":true}", &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/sessions/delete")) {
        var body_buf: [1024]u8 = undefined;
        const body_reader = request.readerExpectContinue(&body_buf) catch {
            try sendError(io, request, arena, .bad_request, "Bad body.");
            return;
        };
        const body = body_reader.allocRemaining(arena, .limited(16 * 1024)) catch {
            try sendError(io, request, arena, .bad_request, "Bad body.");
            return;
        };
        const id = jsonGetString(arena, body, "id") orelse {
            try sendError(io, request, arena, .bad_request, "Missing id.");
            return;
        };
        if (!validSessionId(id)) {
            try sendError(io, request, arena, .bad_request, "Invalid id.");
            return;
        }
        try history_mutex.lock(io);
        defer history_mutex.unlock(io);
        const dir = historyDir(state.history_path);
        deleteSessionFromIndex(arena, io, dir, id) catch {};
        const sp = sessionFileAlloc(arena, dir, id) catch null;
        if (sp) |p| std.Io.Dir.cwd().deleteFile(io, p) catch {};
        // if deleted current, make a new empty session file
        const cur = currentSessionId(arena, io, dir) catch null;
        if (cur) |cid| {
            if (std.mem.eql(u8, cid, id)) {
                const nid = makeSessionId(arena, io) catch null;
                if (nid) |n| {
                    const nsp = sessionFileAlloc(arena, dir, n) catch null;
                    if (nsp) |p| writeFile(io, dir, p, "[]\n") catch {};
                    setCurrentSession(arena, io, dir, n) catch {};
                }
            }
        }
        try respond(io, request, .ok, "application/json", "{\"ok\":true}", &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/chat/completions")) {
        var body_buf: [4096]u8 = undefined;
        const body_reader = request.readerExpectContinue(&body_buf) catch {
            try sendError(io, request, arena, .bad_request, "Could not read request body.");
            return;
        };
        const body = body_reader.allocRemaining(arena, .limited(1024 * 1024)) catch {
            try sendError(io, request, arena, .payload_too_large, "Request body is too large.");
            return;
        };

        const chat = parseChatRequest(arena, body) catch {
            try sendError(io, request, arena, .bad_request, "Send JSON like {\"messages\":[{\"role\":\"user\",\"content\":\"...\"}]}.");
            return;
        };

        // Only web UI calls read and write the shared web chat history.
        // API calls stay out of it.
        const started = std.Io.Clock.Timestamp.now(io, .awake);
        var answer: []const u8 = fallback_answer;
        var used_lm = false;
        var lm_new_tokens: usize = 0;
        var cacheable = false;
        // Debug metadata for the response: where the answer came from and how sure we are.
        var source: []const u8 = "fallback";
        var confidence: f64 = 0;
        // Cache only for the configured server model (or the default model
        // name). Custom model requests must not get a cached server answer.
        const cache_ok = isServerModelName(state, chat.model);

        // Track conversation topic for follow-up questions ("she/he/they...").
        if (extractTopic(chat.question)) |topic| saveTopic(io, state.history_path, topic);
        const topic = loadTopic(arena, io, state.history_path);
        const lookup_question = if (topic) |t| blk: {
            if (isPronounFollowUp(chat.question) and !containsIgnoreCase(chat.question, t)) {
                break :blk rewriteFollowUp(arena, chat.question, t) catch chat.question;
            }
            break :blk chat.question;
        } else chat.question;

        // Fast path: deterministic skills (name memory, arithmetic) need no retrieval/LM.
        const skill_answer = handleSkill(arena, io, state.history_path, chat.question) catch null;
        if (skill_answer) |a| {
            answer = a;
            source = "skill";
            confidence = 1.0;
            // Don't cache name-related answers (name can change); arithmetic is instant anyway.
        } else if (if (cache_ok) cacheGet(arena, io, lookup_question) else null) |cached| {
            // Reuse the answer, then rebuild the response below so latency,
            // token counts, and the model label are fresh for this request.
            answer = cached.answer;
            source = cached.source;
            confidence = cached.confidence;
        } else {
            // Single retrieval pass (classifier + lexical) for LM grounding.
            const retrieved = state.answerer.retrieve(arena, lookup_question, state.top_k) catch null;
            defer if (retrieved) |r| arena.free(r);
            const qa_match = if (retrieved) |r| state.answerer.tryFactMatchFromRetrieval(lookup_question, r) else null;
            if (qa_match) |match| {
                const fact = match.fact;
                answer = fact.a;
                source = "qa";
                confidence = match.confidence;
                // The exact QA answer is the fast path. When an LM is loaded and
                // GX_QA_REPHRASE is on, let the LM rephrase the selected fact as
                // grounded context. Keep the exact QA answer when rephrasing is off,
                // or when the LM fails or returns empty text.
                if (state.lm) |lm| {
                    if (qa_rephrase) {
                        if (generateRephrase(io, arena, state, lm, from_ui, lookup_question, fact, chat.max_tokens, chat.temperature)) |raw_reply| {
                            const reply = applyChatStop(raw_reply, chat.stop);
                            if (rephraseGrounded(reply.text, fact)) {
                                answer = reply.text;
                                lm_new_tokens = reply.new_tokens;
                                used_lm = true;
                                source = "lm";
                            }
                        }
                    }
                }
                // Cache only the exact QA answer. Rephrased LM replies are not cached.
                if (!used_lm) cacheable = true;
            } else {
                // External memory (rule 3): retrieve relevant doc chunks.
                const doc_hits = if (state.docs_store) |ds| (docs.retrieve(arena, ds, chat.question, state.top_k) catch &.{}) else &.{};
                // Strong doc match: answer directly (grounded, zero-latency) instead of
                // letting a small/weak LM garble it.
                if (doc_hits.len > 0 and doc_hits[0].score >= 0.34) {
                    answer = doc_hits[0].chunk.text;
                    source = "doc";
                    confidence = clamp01(doc_hits[0].score);
                    cacheable = true;
                } else if (state.lm) |lm| {
                    var facts_ctx: std.ArrayList(u8) = .empty;
                    if (retrieved) |r| {
                        for (r) |item| {
                            if (item.class >= state.answerer.facts.len) continue;
                            const f = state.answerer.facts[item.class];
                            // skip facts whose answer is already in the context
                            if (std.mem.indexOf(u8, facts_ctx.items, f.a) != null) continue;
                            try facts_ctx.appendSlice(arena, "- Q: ");
                            try facts_ctx.appendSlice(arena, f.q);
                            try facts_ctx.appendSlice(arena, "\n  A: ");
                            try facts_ctx.appendSlice(arena, f.a);
                            if (f.title.len > 0) {
                                try facts_ctx.appendSlice(arena, "\n  Title: ");
                                try facts_ctx.appendSlice(arena, f.title);
                            }
                            if (f.context.len > 0) {
                                try facts_ctx.appendSlice(arena, "\n  Context: ");
                                const cap: usize = 256;
                                if (f.context.len > cap) {
                                    try facts_ctx.appendSlice(arena, f.context[0..cap]);
                                    try facts_ctx.appendSlice(arena, "...");
                                } else {
                                    try facts_ctx.appendSlice(arena, f.context);
                                }
                            }
                            try facts_ctx.appendSlice(arena, "\n");
                        }
                    }
                    // Add doc chunks as grounded context.
                    for (doc_hits) |hit| {
                        try facts_ctx.appendSlice(arena, "- Doc: ");
                        try facts_ctx.appendSlice(arena, hit.chunk.text);
                        try facts_ctx.appendSlice(arena, "\n");
                    }
                    var lm_used = false;
                    if (generateGrounded(io, arena, state, lm, from_ui, lookup_question, facts_ctx.items, chat.max_tokens, chat.temperature)) |raw_reply| {
                        const reply = applyChatStop(raw_reply, chat.stop);
                        var grounded = false;
                        var grounded_conf: f64 = 0;
                        if (retrieved) |r| {
                            for (r[0..@min(r.len, @as(usize, 3))]) |item| {
                                if (item.class >= state.answerer.facts.len) continue;
                                if (rephraseGrounded(reply.text, state.answerer.facts[item.class])) {
                                    grounded = true;
                                    grounded_conf = clamp01(item.score);
                                    break;
                                }
                            }
                        }
                        // If no facts to check against, only accept short, non-empty replies.
                        if (!grounded and (retrieved == null or retrieved.?.len == 0)) {
                            const trimmed = std.mem.trim(u8, reply.text, " \t\r\n");
                            grounded = trimmed.len > 0 and trimmed.len <= 512;
                            if (grounded and doc_hits.len > 0) grounded_conf = clamp01(doc_hits[0].score);
                        }
                        if (grounded) {
                            answer = reply.text;
                            lm_new_tokens = reply.new_tokens;
                            used_lm = true;
                            lm_used = true;
                            source = "lm";
                            confidence = grounded_conf;
                        }
                    }
                    if (!lm_used) {
                        // grounded fallback: best doc chunk, then best fact
                        if (doc_hits.len > 0) {
                            answer = doc_hits[0].chunk.text;
                            source = "doc";
                            confidence = clamp01(doc_hits[0].score);
                        } else if (retrieved) |r| {
                            if (r.len > 0 and r[0].score >= 0.25 and qa.isConfidentMatch(state.answerer.facts, lookup_question, r[0])) {
                                answer = state.answerer.facts[r[0].class].a;
                                source = "qa";
                                confidence = clamp01(r[0].score);
                            }
                        }
                    }
                } else if (doc_hits.len > 0) {
                    answer = doc_hits[0].chunk.text;
                    source = "doc";
                    confidence = clamp01(doc_hits[0].score);
                } else if (retrieved) |r| {
                    // no LM: prefer the best retrieved fact over the generic fallback
                    if (r.len > 0 and r[0].score >= 0.25 and qa.isConfidentMatch(state.answerer.facts, chat.question, r[0]) and qa.hasKnownWord(state.answerer.facts, chat.question)) {
                        answer = state.answerer.facts[r[0].class].a;
                        source = "qa";
                        confidence = clamp01(r[0].score);
                    }
                }
            }
        }
        const answer_ns = started.raw.untilNow(io, .awake).toNanoseconds();
        const prompt_tokens = if (state.lm) |lm|
            (lm.countTokens(io, arena, lookup_question) catch countApproxTokens(lookup_question))
        else
            countApproxTokens(chat.question);
        const completion_tokens = if (used_lm)
            lm_new_tokens
        else if (state.lm) |lm|
            (lm.countTokens(io, arena, answer) catch countApproxTokens(answer))
        else
            countApproxTokens(answer);
        const model_label = if (used_lm) "gx_ai-lm" else if (isServerModelName(state, chat.model)) state.model_name else chat.model;
        if (from_ui) appendHistory(state, io, chat.question, answer);
        const json = try buildChatResponseDebug(arena, model_label, state.mode, state.lm_params, answer, prompt_tokens, completion_tokens, answer_ns, state.trinary_text_output, .{ .source = source, .confidence = confidence });
        if (cacheable and cache_ok) cachePut(io, lookup_question, answer, source, confidence);
        try respond(io, request, .ok, "application/json", json, &.{});
        return;
    }

    try sendError(io, request, arena, .not_found, "Not found.");
}

pub fn originAllowed(origin: []const u8, host: ?[]const u8, allowed_cors: ?[]const u8) bool {
    if (origin.len == 0) return false;
    const http_prefix = "http://";
    const https_prefix = "https://";
    if (host) |hname| {
        if (origin.len == http_prefix.len + hname.len and
            std.ascii.startsWithIgnoreCase(origin, http_prefix) and
            std.ascii.eqlIgnoreCase(origin[http_prefix.len..], hname)) return true;
        if (origin.len == https_prefix.len + hname.len and
            std.ascii.startsWithIgnoreCase(origin, https_prefix) and
            std.ascii.eqlIgnoreCase(origin[https_prefix.len..], hname)) return true;
    }
    if (allowed_cors) |allowed| {
        if (std.ascii.eqlIgnoreCase(origin, allowed)) return true;
    }
    return false;
}

fn hasHeader(request: *std.http.Server.Request, name: []const u8) bool {
    var it = request.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, name)) return true;
    }
    return false;
}

fn isCrossOriginPost(request: *std.http.Server.Request) bool {
    var origin: ?[]const u8 = null;
    var host: ?[]const u8 = null;
    var it = request.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "origin")) origin = std.mem.trim(u8, h.value, " \t");
        if (std.ascii.eqlIgnoreCase(h.name, "host")) host = std.mem.trim(u8, h.value, " \t");
    }
    const o = origin orelse return false;
    return !originAllowed(o, host, cors_origin);
}

pub fn constantTimeEqual(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |x, y| diff |= x ^ y;
    return diff == 0;
}

pub fn jsonGetString(arena: std.mem.Allocator, body: []const u8, key: []const u8) ?[]const u8 {
    const parsed = std.json.parseFromSlice(std.json.Value, arena, body, .{}) catch return null;
    if (parsed.value != .object) return null;
    const v = parsed.value.object.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// Make arbitrary bytes valid UTF-8 for JSON. Each bad byte becomes U+FFFD.
/// Returns a new slice, or a copy when the input is already valid.
pub fn sanitizeUtf8(allocator: std.mem.Allocator, input: []const u8) ![]u8 {
    if (std.unicode.utf8ValidateSlice(input)) return try allocator.dupe(u8, input);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < input.len) {
        const len: usize = std.unicode.utf8ByteSequenceLength(input[i]) catch {
            try out.appendSlice(allocator, "\u{FFFD}");
            i += 1;
            continue;
        };
        if (i + len > input.len) {
            try out.appendSlice(allocator, "\u{FFFD}");
            i += 1;
            continue;
        }
        _ = std.unicode.utf8Decode(input[i .. i + len]) catch {
            try out.appendSlice(allocator, "\u{FFFD}");
            i += 1;
            continue;
        };
        try out.appendSlice(allocator, input[i .. i + len]);
        i += len;
    }
    return out.toOwnedSlice(allocator);
}

var cors_origin: ?[]const u8 = null;
var api_token: ?[]const u8 = null;
/// When true, a QA match goes to the loaded LM for rephrasing.
var qa_rephrase: bool = true;

fn logRequest(io: std.Io, method: []const u8, path: []const u8, status: std.http.Status) void {
    const now_ns = std.Io.Clock.Timestamp.now(io, .awake).raw.toNanoseconds();
    const elapsed_ns: i96 = if (request_started_ns > 0 and now_ns >= request_started_ns) now_ns - request_started_ns else 0;
    const latency_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;
    log.print("{s} {s} {d} {d:.2}ms\n", .{ method, path, @backingInt(status), latency_ms });
    recordMetric(io, path, status, elapsed_ns);
    request_logged = true;
}

fn respond(
    io: std.Io,
    request: *std.http.Server.Request,
    status: std.http.Status,
    content_type: []const u8,
    body: []const u8,
    extra: []const std.http.Header,
) !void {
    var headers: [8]std.http.Header = undefined;
    var count: usize = 0;
    headers[count] = .{ .name = "content-type", .value = content_type };
    count += 1;
    if (cors_origin) |origin| {
        headers[count] = .{ .name = "access-control-allow-origin", .value = origin };
        count += 1;
    }
    headers[count] = .{ .name = "cache-control", .value = "no-store" };
    count += 1;
    for (extra) |h| {
        if (count >= headers.len) break;
        headers[count] = h;
        count += 1;
    }
    try request.respond(body, .{
        .status = status,
        .extra_headers = headers[0..count],
        .keep_alive = false,
    });
    logRequest(io, @tagName(request_method), request_path_buf[0..request_path_len], status);
}

fn sendError(
    io: std.Io,
    request: *std.http.Server.Request,
    arena: std.mem.Allocator,
    status: std.http.Status,
    message: []const u8,
) !void {
    var out: std.Io.Writer.Allocating = .init(arena);
    const w = &out.writer;
    try w.writeAll("{\"error\":{\"message\":");
    try writeJsonString(w, message);
    try w.writeAll(",\"type\":\"invalid_request_error\"}}");
    try respond(io, request, status, "application/json", out.written(), &.{});
}

const ChatRequest = struct {
    question: []const u8,
    model: []const u8,
    stream: bool = false,
    max_tokens: usize = 64,
    temperature: f64 = 0.2,
    stop: ?[]const u8 = null,
};

/// Read one OpenAI-style chat request and return the last user message text.
pub fn parseChatRequest(arena: std.mem.Allocator, body: []const u8) !ChatRequest {
    const parsed = std.json.parseFromSlice(std.json.Value, arena, body, .{}) catch return error.InvalidJson;
    const root = parsed.value;
    if (root != .object) return error.InvalidRequest;

    var model: []const u8 = model_name;
    if (root.object.get("model")) |m| {
        if (m == .string and m.string.len > 0) model = m.string;
    }
    var stream = false;
    if (root.object.get("stream")) |sv| {
        if (sv == .bool) stream = sv.bool;
    }
    var max_tokens: usize = 64;
    if (root.object.get("max_tokens")) |v| {
        if (v == .integer) {
            const n = v.integer;
            if (n < 0 or n > 512) return error.InvalidRequest;
            max_tokens = @intCast(n);
        }
    }
    var temperature: f64 = 0.2;
    if (root.object.get("temperature")) |v| {
        if (v == .float) {
            const t = v.float;
            if (!std.math.isFinite(t) or t < 0 or t > 2) return error.InvalidRequest;
            temperature = t;
        } else if (v == .integer) {
            const n = v.integer;
            if (n < 0 or n > 2) return error.InvalidRequest;
            temperature = @floatFromInt(n);
        }
    }
    var stop: ?[]const u8 = null;
    if (root.object.get("stop")) |v| {
        if (v == .string) {
            if (v.string.len == 0 or v.string.len > 128) return error.InvalidRequest;
            stop = v.string;
        }
    }

    const messages = root.object.get("messages") orelse return error.InvalidRequest;
    if (messages != .array) return error.InvalidRequest;

    var content: ?[]const u8 = null;
    for (messages.array.items) |item| {
        if (item != .object) continue;
        const role = item.object.get("role") orelse continue;
        if (role != .string) continue;
        if (!std.mem.eql(u8, role.string, "user")) continue;
        const raw = item.object.get("content") orelse continue;
        switch (raw) {
            .string => |s| content = s,
            .array => |parts| {
                // Content parts: [{"type":"text","text":"..."}]
                var joined: std.ArrayList(u8) = .empty;
                for (parts.items) |part| {
                    if (part != .object) continue;
                    const text = part.object.get("text") orelse continue;
                    if (text != .string) continue;
                    if (joined.items.len > 0) try joined.append(arena, ' ');
                    try joined.appendSlice(arena, text.string);
                }
                content = try joined.toOwnedSlice(arena);
            },
            else => {},
        }
    }

    const question = content orelse return error.InvalidRequest;
    if (std.mem.trim(u8, question, " \t\r\n").len == 0) return error.InvalidRequest;
    return .{ .question = question, .model = model, .stream = stream, .max_tokens = max_tokens, .temperature = temperature, .stop = stop };
}

pub fn buildChatResponse(
    arena: std.mem.Allocator,
    model: []const u8,
    answer: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    answer_ns: i96,
) ![]const u8 {
    return buildChatResponseEx(arena, model, "qa", 0, answer, prompt_tokens, completion_tokens, answer_ns, false);
}

/// Debug metadata for one chat response: the answer source and its confidence
/// (0..1). `source` is "skill", "qa", "doc", "lm", or "fallback".
pub const DebugInfo = struct {
    source: []const u8 = "none",
    confidence: f64 = 0,
};

/// Build a chat response. When `trinary_output` is true, the finished answer
/// is encoded to Trit Text (GXTT1) and decoded back to normal UTF-8 for
/// `content`, and the trinary form is returned in `trinary_content`.
pub fn buildChatResponseEx(
    arena: std.mem.Allocator,
    model: []const u8,
    mode: []const u8,
    lm_params: usize,
    answer: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    answer_ns: i96,
    trinary_output: bool,
) ![]const u8 {
    return buildChatResponseDebug(arena, model, mode, lm_params, answer, prompt_tokens, completion_tokens, answer_ns, trinary_output, .{});
}

/// Build a chat response with a `debug` object: `source`, `confidence`,
/// `latency_ms`, and `tokens_per_second`.
pub fn buildChatResponseDebug(
    arena: std.mem.Allocator,
    model: []const u8,
    mode: []const u8,
    lm_params: usize,
    answer: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    answer_ns: i96,
    trinary_output: bool,
    debug: DebugInfo,
) ![]const u8 {
    var trinary_answer: ?[]const u8 = null;
    var final_answer = answer;
    if (trinary_output) {
        const trits = try trit_text.encode(arena, answer);
        final_answer = try trit_text.decode(arena, trits);
        trinary_answer = trits;
    }
    const safe_ns: f64 = @floatFromInt(@max(answer_ns, 1));
    const answer_ms = safe_ns / 1_000_000.0;
    const tokens_per_second = @as(f64, @floatFromInt(completion_tokens)) / (safe_ns / 1_000_000_000.0);

    var out: std.Io.Writer.Allocating = .init(arena);
    const w = &out.writer;
    try w.writeAll("{\"id\":\"chatcmpl-local\",\"object\":\"chat.completion\",\"created\":0,\"model\":");
    try writeJsonString(w, model);
    try w.writeAll(",\"mode\":");
    try writeJsonString(w, mode);
    try w.writeAll(",\"lm_params\":");
    try w.print("{d}", .{lm_params});
    try w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try writeJsonString(w, final_answer);
    if (trinary_answer) |ta| {
        try w.writeAll(",\"trinary_content\":");
        try writeJsonString(w, ta);
    }
    try w.writeAll("},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":");
    try w.print("{d}", .{prompt_tokens});
    try w.writeAll(",\"completion_tokens\":");
    try w.print("{d}", .{completion_tokens});
    try w.writeAll(",\"total_tokens\":");
    try w.print("{d}", .{prompt_tokens + completion_tokens});
    try w.writeAll("},\"timings\":{\"answer_ms\":");
    try w.print("{d:.3}", .{answer_ms});
    try w.writeAll(",\"tokens_per_second\":");
    try w.print("{d:.1}", .{tokens_per_second});
    try w.writeAll("},\"debug\":{\"source\":");
    try writeJsonString(w, debug.source);
    try w.print(",\"confidence\":{d:.3},\"latency_ms\":{d:.3},\"tokens_per_second\":{d:.1}", .{
        clamp01(debug.confidence), answer_ms, tokens_per_second,
    });
    try w.writeAll("}}");
    return out.toOwnedSlice();
}

fn writeJsonString(writer: *std.Io.Writer, text: []const u8) !void {
    try writer.writeByte('"');
    for (text) |byte| {
        switch (byte) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0...0x08, 0x0b, 0x0c, 0x0e...0x1f => try writer.print("\\u00{x:0>2}", .{byte}),
            else => try writer.writeByte(byte),
        }
    }
    try writer.writeByte('"');
}

const EnvEntry = struct { key: []const u8, value: []const u8 };
const Env = struct { entries: std.ArrayList(EnvEntry) = .empty };

fn loadEnv(allocator: std.mem.Allocator, io: std.Io, path: []const u8) Env {
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024)) catch return .{};
    return parseEnvData(allocator, data);
}

/// Parse `.env` text. One key and one value are stored together, so a failed
/// allocation can never shift keys and values out of step. Blank lines and
/// `#` comments are skipped. An optional `export ` prefix, matching quotes,
/// and a trailing ` # comment` after whitespace are handled.
fn parseEnvData(allocator: std.mem.Allocator, data: []const u8) Env {
    var env: Env = .{};
    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |line_raw| {
        var line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (std.mem.startsWith(u8, line, "export") and line.len > 6 and (line[6] == ' ' or line[6] == '\t')) {
            line = std.mem.trimStart(u8, line[6..], " \t");
        }
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
        const key = std.mem.trim(u8, line[0..eq], " \t");
        if (!validEnvKey(key)) continue;
        const value = parseEnvValue(line[eq + 1 ..]);
        env.entries.append(allocator, .{ .key = key, .value = value }) catch return env;
    }
    return env;
}

fn validEnvKey(key: []const u8) bool {
    if (key.len == 0) return false;
    if (!(std.ascii.isAlphabetic(key[0]) or key[0] == '_')) return false;
    for (key[1..]) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) return false;
    }
    return true;
}

fn parseEnvValue(raw: []const u8) []const u8 {
    const v = std.mem.trim(u8, raw, " \t");
    if (v.len >= 2 and (v[0] == '"' or v[0] == '\'')) {
        const quote = v[0];
        var end: usize = 1;
        while (end < v.len) : (end += 1) {
            if (quote == '"' and v[end] == '\\' and end + 1 < v.len) {
                end += 1;
                continue;
            }
            if (v[end] == quote) return v[1..end];
        }
        // No closing quote: use the text after the opening quote.
        return v[1..];
    }
    // Unquoted value: a `#` that follows a space or tab starts a comment.
    for (v, 0..) |c, i| {
        if (c == '#' and i > 0 and (v[i - 1] == ' ' or v[i - 1] == '\t')) {
            return std.mem.trimEnd(u8, v[0..i], " \t");
        }
    }
    return v;
}

fn envGet(env: Env, key: []const u8) ?[]const u8 {
    for (env.entries.items) |e| {
        if (std.mem.eql(u8, e.key, key)) return e.value;
    }
    return null;
}

/// Parse a boolean env value. Missing or unknown values return `default_value`.
fn envBool(env: Env, key: []const u8, default_value: bool) bool {
    const raw = std.mem.trim(u8, envGet(env, key) orelse return default_value, " \t\r\n");
    if (raw.len == 0) return default_value;
    if (std.ascii.eqlIgnoreCase(raw, "0") or std.ascii.eqlIgnoreCase(raw, "false") or
        std.ascii.eqlIgnoreCase(raw, "no") or std.ascii.eqlIgnoreCase(raw, "off")) return false;
    if (std.ascii.eqlIgnoreCase(raw, "1") or std.ascii.eqlIgnoreCase(raw, "true") or
        std.ascii.eqlIgnoreCase(raw, "yes") or std.ascii.eqlIgnoreCase(raw, "on")) return true;
    return default_value;
}

const serve_usage =
    \\Usage:
    \\  gx_ai serve [--host 127.0.0.1] [--port 8080] [--qa-model <path>] [--data <dir>] [--log <path>]
    \\
    \\Options:
    \\  --qa-model <path>   Trained QA or combined model (default: asset/gx_ai-local.model or GX_MODEL_PATH)
    \\  --data <path>       Facts file/dir (default: ./data or GX_DATA_DIR)
    \\  --docs <path>       Doc memory dir (.txt/.md) for grounded retrieval (default: ./docs or GX_DOCS_DIR)
    \\  --lm-model <path>   Optional LM model for hybrid fallback (or GX_LM_MODEL)
    \\  --lm-tok <path>     Optional BPE tokenizer for LM (or GX_LM_TOK)
    \\  --lm-trinary        Run LM dense layers on the trinary bit-plane machine (or GX_LM_TRINARY)
    \\  --lm-octal          Run LM dense layers with 8-level octal weights (default base; or GX_LM_OCTAL)
    \\  --lm-float          Use the float LM path instead of the default octal base (or GX_LM_FLOAT)
    \\  --lm-mixed          Run LM dense layers with mixed inference: octal attention/output, trinary MLP (or GX_LM_MIXED)
    \\  --trinary-text      Return Trit Text output plus decoded content (or GX_TRINARY_TEXT; --lm-trinary turns this on)
    \\  --history <path>    Chat history path (default: history/chat.json or GX_HISTORY_PATH)
    \\  --log <path>        Write terminal log lines to this file
    \\  --host <ip>         Bind address (default: 127.0.0.1 or GX_HOST)
    \\  --port <port>       Port (default: 8080 or GX_PORT)
    \\  --help, -h          Show this help
    \\
    \\Endpoints:
    \\  GET  /                           Web chat page
    \\  GET  /health                     Health check
    \\  GET  /metrics                    Local-only plaintext request metrics
    \\  GET  /v1/models                  OpenAI-compatible model list
    \\  POST /v1/chat/completions        OpenAI-compatible chat answers
    \\  GET  /v1/history                 Web chat history of the current session
    \\  POST /v1/history/clear           Clear the current web chat
    \\  POST /v1/history/delete-message  Delete one message from the current chat
    \\  GET  /v1/sessions                List web chat sessions
    \\  POST /v1/sessions/new            Start a new web chat session
    \\  POST /v1/sessions/open           Open a saved session
    \\  POST /v1/sessions/delete         Delete a session
    \\
    \\Examples:
    \\  gx_ai train-qa --out asset/gx_ai-local.model
    \\  gx_ai serve --qa-model asset/gx_ai-local.model --port 8080
    \\
;

fn printUsage() void {
    log.print("{s}", .{serve_usage});
}

const chat_page =
    \\<!doctype html>
    \\<html lang="en">
    \\<head>
    \\<meta charset="utf-8">
    \\<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
    \\<meta name="color-scheme" content="light dark">
    \\<title>G(x) AI</title>
    \\<script>
    \\  (function(){try{var p=localStorage.getItem('gx_theme')||'system';var d=p==='dark'||(p==='system'&&window.matchMedia('(prefers-color-scheme: dark)').matches);document.documentElement.classList.toggle('dark',d);}catch(e){}})();
    \\</script>
    \\<style>
    \\  :root {
    \\    --bg: #ffffff;
    \\    --surface: #ffffff;
    \\    --surface-subtle: #f7f7f8;
    \\    --side: #f7f7f8;
    \\    --text: #18181b;
    \\    --text-secondary: #3f3f46;
    \\    --muted: #71717a;
    \\    --line: #e4e4e7;
    \\    --line-strong: #d4d4d8;
    \\    --hover: #f0f0f2;
    \\    --active: #e8e8ec;
    \\    --user-bubble: #f1f1f3;
    \\    --code-bg: #f7f7f8;
    \\    --code-head: #efeff1;
    \\    --accent: #2563eb;
    \\    --accent-hover: #1d4ed8;
    \\    --accent-fg: #ffffff;
    \\    --accent-text: #2563eb;
    \\    --accent-soft: rgba(37, 99, 235, 0.10);
    \\    --focus: rgba(37, 99, 235, 0.35);
    \\    --ok: #16a34a;
    \\    --danger: #dc2626;
    \\    --danger-bg: rgba(220, 38, 38, 0.08);
    \\    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.04);
    \\    --shadow-lg: 0 16px 48px rgba(0, 0, 0, 0.14);
    \\    --r-sm: 5px;
    \\    --r-md: 8px;
    \\    --r-lg: 10px;
    \\    --r-xl: 14px;
    \\    --font-sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    \\    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    \\    --ease: cubic-bezier(0.2, 0, 0, 1);
    \\    --sidebar-w: 260px;
    \\  }
    \\  html.dark {
    \\    --bg: #111113;
    \\    --surface: #18181b;
    \\    --surface-subtle: #1d1d20;
    \\    --side: #0e0e10;
    \\    --text: #f4f4f5;
    \\    --text-secondary: #d4d4d8;
    \\    --muted: #9a9aa5;
    \\    --line: #27272a;
    \\    --line-strong: #3f3f46;
    \\    --hover: #202024;
    \\    --active: #29292e;
    \\    --user-bubble: #26262a;
    \\    --code-bg: #17171a;
    \\    --code-head: #202024;
    \\    --accent: #3b82f6;
    \\    --accent-hover: #2563eb;
    \\    --accent-fg: #ffffff;
    \\    --accent-text: #60a5fa;
    \\    --accent-soft: rgba(96, 165, 250, 0.14);
    \\    --focus: rgba(96, 165, 250, 0.40);
    \\    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.3);
    \\    --shadow-lg: 0 20px 56px rgba(0, 0, 0, 0.55);
    \\  }
    \\  *, *::before, *::after { box-sizing: border-box; }
    \\  html, body { height: 100%; margin: 0; }
    \\  body {
    \\    font: 14px/1.6 var(--font-sans);
    \\    background: var(--bg);
    \\    color: var(--text);
    \\    -webkit-font-smoothing: antialiased;
    \\    text-rendering: optimizeLegibility;
    \\  }
    \\  button, input, textarea { font: inherit; color: inherit; }
    \\  :focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
    \\  ::selection { background: var(--accent-soft); color: var(--text); }
    \\  ::-webkit-scrollbar { width: 8px; height: 8px; }
    \\  ::-webkit-scrollbar-track { background: transparent; }
    \\  ::-webkit-scrollbar-thumb { background: var(--line-strong); border-radius: 999px; border: 2px solid transparent; background-clip: padding-box; }
    \\  * { scrollbar-width: thin; scrollbar-color: var(--line-strong) transparent; }
    \\
    \\  .app { height: 100vh; height: 100dvh; display: flex; overflow: hidden; }
    \\
    \\  /* Sidebar */
    \\  .sidebar {
    \\    width: var(--sidebar-w);
    \\    flex: 0 0 var(--sidebar-w);
    \\    background: var(--side);
    \\    border-right: 1px solid var(--line);
    \\    display: flex;
    \\    flex-direction: column;
    \\    height: 100%;
    \\    overflow: hidden;
    \\    transition: margin-left 180ms var(--ease);
    \\  }
    \\  .app.sidebar-collapsed .sidebar { margin-left: calc(var(--sidebar-w) * -1); }
    \\  .side-top { height: 48px; padding: 0 12px; display: flex; align-items: center; justify-content: space-between; flex-shrink: 0; }
    \\  .side-brand { display: inline-flex; align-items: center; gap: 8px; font-weight: 600; font-size: 14px; letter-spacing: -0.01em; color: var(--text); }
    \\  .logo-img { height: 22px; width: 22px; display: block; }
    \\  html.dark .logo-img { filter: invert(1) hue-rotate(180deg); }
    \\  .side-actions { padding: 4px 10px 8px; }
    \\  .new-chat-btn {
    \\    width: 100%;
    \\    display: flex;
    \\    align-items: center;
    \\    justify-content: space-between;
    \\    padding: 7px 10px;
    \\    border: 1px solid var(--line);
    \\    background: var(--surface);
    \\    color: var(--text);
    \\    border-radius: var(--r-md);
    \\    font-size: 13px;
    \\    font-weight: 500;
    \\    cursor: pointer;
    \\    transition: background 120ms var(--ease), border-color 120ms var(--ease);
    \\  }
    \\  .new-chat-btn:hover { background: var(--hover); border-color: var(--line-strong); }
    \\  .new-chat-left { display: inline-flex; align-items: center; gap: 7px; }
    \\  .kbd {
    \\    font-family: var(--font-mono);
    \\    font-size: 10px;
    \\    line-height: 1;
    \\    padding: 3px 5px;
    \\    border-radius: 5px;
    \\    border: 1px solid var(--line);
    \\    color: var(--muted);
    \\    background: var(--side);
    \\  }
    \\  .side-section {
    \\    padding: 10px 12px 6px;
    \\    font-size: 11px;
    \\    font-weight: 600;
    \\    letter-spacing: 0.04em;
    \\    text-transform: uppercase;
    \\    color: var(--muted);
    \\    display: flex;
    \\    align-items: center;
    \\    justify-content: space-between;
    \\  }
    \\  .sessions { flex: 1; overflow-y: auto; padding: 0 8px 10px; display: flex; flex-direction: column; gap: 1px; min-height: 0; }
    \\  .sessions-empty { padding: 10px; font-size: 12.5px; color: var(--muted); text-align: center; }
    \\  .session-item {
    \\    display: flex;
    \\    align-items: center;
    \\    gap: 6px;
    \\    padding: 7px 8px 7px 10px;
    \\    border-radius: 7px;
    \\    cursor: pointer;
    \\    color: var(--text-secondary);
    \\    font-size: 13px;
    \\    border: 1px solid transparent;
    \\    transition: background 120ms var(--ease), color 120ms var(--ease);
    \\  }
    \\  .session-item:hover { background: var(--hover); color: var(--text); }
    \\  .session-item.active { background: var(--active); color: var(--text); font-weight: 500; }
    \\  .session-title { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    \\  .session-del {
    \\    border: 0;
    \\    background: transparent;
    \\    color: var(--muted);
    \\    cursor: pointer;
    \\    padding: 4px;
    \\    border-radius: var(--r-sm);
    \\    opacity: 0;
    \\    display: inline-grid;
    \\    place-items: center;
    \\    transition: opacity 120ms var(--ease), color 120ms var(--ease), background 120ms var(--ease);
    \\  }
    \\  .session-item:hover .session-del, .session-item:focus-within .session-del, .session-item.active .session-del { opacity: 1; }
    \\  .session-del:hover { color: var(--danger); background: var(--danger-bg); }
    \\  .side-foot {
    \\    padding: 7px 10px;
    \\    border-top: 1px solid var(--line);
    \\    display: flex;
    \\    align-items: center;
    \\    justify-content: space-between;
    \\    gap: 6px;
    \\  }
    \\  .side-foot-btns { display: inline-flex; gap: 2px; }
    \\  .status-line { display: inline-flex; align-items: center; gap: 6px; font-size: 11.5px; color: var(--muted); padding: 0 4px; }
    \\  .status-dot { width: 6px; height: 6px; border-radius: 999px; background: var(--muted); flex-shrink: 0; transition: background 200ms var(--ease); }
    \\  .status-dot.online { background: var(--ok); }
    \\  .status-dot.offline { background: var(--danger); }
    \\
    \\  /* Main column */
    \\  .main-wrap { flex: 1; min-width: 0; display: flex; flex-direction: column; height: 100%; overflow: hidden; }
    \\  .topbar {
    \\    height: 48px;
    \\    flex-shrink: 0;
    \\    display: flex;
    \\    align-items: center;
    \\    justify-content: space-between;
    \\    padding: 0 10px;
    \\    border-bottom: 1px solid var(--line);
    \\    background: var(--bg);
    \\    z-index: 10;
    \\  }
    \\  .topbar-left, .topbar-right { display: flex; align-items: center; gap: 4px; min-width: 0; }
    \\  .icon-btn {
    \\    width: 30px;
    \\    height: 30px;
    \\    border: 0;
    \\    background: transparent;
    \\    color: var(--muted);
    \\    border-radius: var(--r-md);
    \\    cursor: pointer;
    \\    display: inline-grid;
    \\    place-items: center;
    \\    transition: background 120ms var(--ease), color 120ms var(--ease);
    \\  }
    \\  .icon-btn:hover { background: var(--hover); color: var(--text); }
    \\  .model-badge {
    \\    display: inline-flex;
    \\    align-items: center;
    \\    gap: 6px;
    \\    padding: 4px 9px;
    \\    border-radius: var(--r-md);
    \\    border: 1px solid var(--line);
    \\    background: var(--surface);
    \\    font-size: 12px;
    \\    font-weight: 500;
    \\    color: var(--text-secondary);
    \\    white-space: nowrap;
    \\    max-width: 260px;
    \\    overflow: hidden;
    \\    text-overflow: ellipsis;
    \\  }
    \\
    \\  /* Messages */
    \\  .main { flex: 1; display: flex; flex-direction: column; width: 100%; min-height: 0; overflow: hidden; }
    \\  #log {
    \\    flex: 1;
    \\    overflow-y: auto;
    \\    padding: 24px 20px 20px;
    \\    display: flex;
    \\    flex-direction: column;
    \\    gap: 20px;
    \\    min-height: 0;
    \\    scrollbar-gutter: stable both-edges;
    \\  }
    \\  #log > * { width: 100%; max-width: 48rem; margin-left: auto; margin-right: auto; }
    \\
    \\  .empty { margin-top: auto; margin-bottom: auto; text-align: center; padding: 32px 8px 48px; }
    \\  .empty-mark { display: inline-flex; align-items: center; justify-content: center; margin-bottom: 16px; }
    \\  .empty-mark img { height: 52px; width: 52px; display: block; }
    \\  html.dark .empty-mark img { filter: invert(1); }
    \\  .empty h1 { margin: 0; font-size: 24px; font-weight: 600; letter-spacing: -0.025em; line-height: 1.25; }
    \\  .empty p { margin: 6px 0 0; color: var(--muted); font-size: 14px; }
    \\  .suggestions { margin-top: 24px; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; max-width: 34rem; margin-left: auto; margin-right: auto; }
    \\  .suggestion {
    \\    text-align: left;
    \\    border: 1px solid var(--line);
    \\    background: var(--surface);
    \\    color: var(--text-secondary);
    \\    padding: 10px 12px;
    \\    border-radius: var(--r-lg);
    \\    font-size: 13px;
    \\    line-height: 1.4;
    \\    cursor: pointer;
    \\    display: flex;
    \\    align-items: center;
    \\    justify-content: space-between;
    \\    gap: 8px;
    \\    transition: background 120ms var(--ease), border-color 120ms var(--ease), color 120ms var(--ease);
    \\  }
    \\  .suggestion:hover { background: var(--hover); border-color: var(--line-strong); color: var(--text); }
    \\  .suggestion svg { flex-shrink: 0; opacity: 0.25; transition: opacity 120ms var(--ease); }
    \\  .suggestion:hover svg { opacity: 0.7; }
    \\
    \\  .msg { display: flex; flex-direction: column; }
    \\  .msg.user { align-items: flex-end; }
    \\  .msg.bot { align-items: flex-start; }
    \\  .bubble { max-width: 100%; word-wrap: break-word; overflow-wrap: anywhere; font-size: 14px; line-height: 1.65; }
    \\  .msg.user .bubble {
    \\    max-width: min(78%, 36rem);
    \\    background: var(--user-bubble);
    \\    padding: 8px 13px;
    \\    border-radius: var(--r-xl);
    \\    color: var(--text);
    \\    white-space: pre-wrap;
    \\  }
    \\  .msg.bot .bubble { width: 100%; color: var(--text); }
    \\  .msg.bot .content > :first-child { margin-top: 0; }
    \\  .msg.bot .content > :last-child { margin-bottom: 0; }
    \\  .msg.bot .content p { margin: 0 0 10px; }
    \\  .msg.bot .content ul { margin: 6px 0 10px; padding-left: 20px; }
    \\  .msg.bot .content li { margin: 3px 0; }
    \\  .msg.bot .content code {
    \\    font-family: var(--font-mono);
    \\    font-size: 0.88em;
    \\    padding: 1.5px 5px;
    \\    border-radius: 5px;
    \\    background: var(--code-bg);
    \\    border: 1px solid var(--line);
    \\  }
    \\  .code-block { margin: 10px 0; border: 1px solid var(--line); border-radius: var(--r-md); overflow: hidden; background: var(--code-bg); }
    \\  .code-head {
    \\    display: flex;
    \\    align-items: center;
    \\    justify-content: space-between;
    \\    padding: 5px 10px;
    \\    background: var(--code-head);
    \\    border-bottom: 1px solid var(--line);
    \\    font-family: var(--font-mono);
    \\    font-size: 11px;
    \\    color: var(--muted);
    \\  }
    \\  .code-copy {
    \\    border: 0;
    \\    background: transparent;
    \\    color: var(--muted);
    \\    cursor: pointer;
    \\    font-family: var(--font-sans);
    \\    font-size: 11.5px;
    \\    padding: 2px 6px;
    \\    border-radius: var(--r-sm);
    \\    transition: background 120ms var(--ease), color 120ms var(--ease);
    \\  }
    \\  .code-copy:hover { background: var(--hover); color: var(--text); }
    \\  .code-block pre { margin: 0; padding: 12px; overflow-x: auto; font-family: var(--font-mono); font-size: 12.5px; line-height: 1.55; }
    \\  .code-block pre code { padding: 0; border: 0; background: transparent; font-size: inherit; }
    \\  .svg-block { margin: 10px 0; border: 1px solid var(--line); border-radius: var(--r-md); overflow: hidden; background: var(--surface); }
    \\  .svg-block .svg-body { padding: 12px; display: flex; justify-content: center; overflow-x: auto; }
    \\  .svg-block .svg-body svg { max-width: 100%; height: auto; display: block; }
    \\  .chat-image-placeholder { display: inline-flex; flex-direction: column; align-items: flex-start; gap: 2px; max-width: 100%; margin: 8px 0; padding: 8px 11px; border: 1px dashed var(--line-strong); border-radius: var(--r-md); background: var(--surface-subtle); color: var(--text-secondary); font: inherit; font-size: 12.5px; line-height: 1.4; text-align: left; cursor: pointer; transition: background 120ms var(--ease), border-color 120ms var(--ease), color 120ms var(--ease); }
    \\  .chat-image-placeholder:hover { background: var(--hover); color: var(--text); border-color: var(--muted); }
    \\  .chat-image-placeholder .chat-image-label { font-weight: 500; color: var(--text); }
    \\  .chat-image-placeholder .chat-image-url { font-family: var(--font-mono); font-size: 11.5px; color: var(--muted); overflow-wrap: anywhere; }
    \\  .chat-image-link { display: inline-block; max-width: 100%; margin: 8px 0; }
    \\  .chat-image { display: block; max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: var(--r-md); background: var(--surface); }
    \\  .chat-image.broken { display: none; }
    \\  .chat-image-fallback { color: var(--muted); font-size: 12.5px; overflow-wrap: anywhere; }
    \\  .msg.error .content { color: var(--danger); }
    \\
    \\  .dots { display: inline-flex; align-items: center; gap: 4px; padding: 6px 0; }
    \\  .dots span { width: 5px; height: 5px; border-radius: 999px; background: var(--muted); animation: gx-pulse 1.2s infinite ease-in-out; }
    \\  .dots span:nth-child(2) { animation-delay: 0.15s; }
    \\  .dots span:nth-child(3) { animation-delay: 0.3s; }
    \\  @keyframes gx-pulse { 0%, 80%, 100% { opacity: 0.25; transform: scale(0.85); } 40% { opacity: 1; transform: scale(1); } }
    \\
    \\  .bot-footer { display: flex; align-items: center; justify-content: space-between; gap: 8px 12px; margin-top: 8px; flex-wrap: wrap; }
    \\  .meta-pills { display: inline-flex; align-items: center; flex-wrap: wrap; row-gap: 3px; color: var(--muted); }
    \\  .meta-pill {
    \\    display: inline-flex;
    \\    gap: 4px;
    \\    align-items: center;
    \\    padding: 0 7px;
    \\    color: var(--muted);
    \\    font-size: 10px;
    \\    font-family: var(--font-mono);
    \\    font-variant-numeric: tabular-nums;
    \\    line-height: 1;
    \\    white-space: nowrap;
    \\  }
    \\  .meta-pill:first-child { padding-left: 0; }
    \\  .meta-pill:last-child { padding-right: 0; }
    \\  .meta-pill + .meta-pill { border-left: 1px solid var(--line); }
    \\  .meta-pill svg { flex-shrink: 0; opacity: 0.5; display: block; }
    \\  .actions-row {
    \\    display: inline-flex;
    \\    gap: 1px;
    \\    align-items: center;
    \\    opacity: 0;
    \\    transition: opacity 120ms var(--ease);
    \\  }
    \\  .msg:hover .actions-row, .msg:focus-within .actions-row, .msg:last-child .actions-row { opacity: 1; }
    \\  .user-actions { margin-top: 2px; }
    \\  .action-btn {
    \\    border: 0;
    \\    background: transparent;
    \\    color: var(--muted);
    \\    cursor: pointer;
    \\    width: 26px;
    \\    height: 26px;
    \\    display: inline-grid;
    \\    place-items: center;
    \\    border-radius: var(--r-sm);
    \\    transition: background 120ms var(--ease), color 120ms var(--ease);
    \\  }
    \\  .action-btn:hover { color: var(--text); background: var(--hover); }
    \\  .action-btn.copied { color: var(--ok); }
    \\
    \\  /* Composer */
    \\  .composer-wrap { padding: 8px 20px calc(12px + env(safe-area-inset-bottom)); background: var(--bg); flex-shrink: 0; }
    \\  .composer {
    \\    max-width: 48rem;
    \\    margin: 0 auto;
    \\    background: var(--surface);
    \\    border: 1px solid var(--line);
    \\    border-radius: var(--r-xl);
    \\    transition: border-color 140ms var(--ease), box-shadow 140ms var(--ease);
    \\  }
    \\  .composer:focus-within { border-color: #555; box-shadow: 0 0 0 3px rgba(0,0,0,0.06); }
    \\  html.dark .composer:focus-within { border-color: #888; box-shadow: 0 0 0 3px rgba(255,255,255,0.06); }
    \\  .composer form { padding: 10px 10px 8px 14px; }
    \\  #q {
    \\    width: 100%;
    \\    min-width: 0;
    \\    border: 0;
    \\    outline: none;
    \\    resize: none;
    \\    background: transparent;
    \\    color: var(--text);
    \\    font-size: 14px;
    \\    line-height: 1.55;
    \\    min-height: 24px;
    \\    max-height: 180px;
    \\    padding: 0;
    \\  }
    \\  #q::placeholder { color: var(--muted); }
    \\  .composer-bar { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-top: 6px; }
    \\  .composer-help-wrap { position: relative; }
    \\  .composer-help-btn { width: 28px; height: 28px; color: var(--muted); }
    \\  .composer-help-pop { position: absolute; left: 0; bottom: calc(100% + 8px); min-width: 190px; padding: 10px 12px; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; box-shadow: var(--shadow-md); display: none; gap: 8px; }
    \\  .composer-help-pop.open { display: grid; }
    \\  .hint-row { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--text-secondary); }
    \\  .composer-hint { font-size: 11px; color: var(--muted); display: inline-flex; align-items: center; gap: 7px; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    \\  .hint-group { display: inline-flex; align-items: center; gap: 4px; }
    \\  .hint-sep { color: var(--line-strong); }
    \\  .composer-hint .kbd { background: var(--surface-subtle); border-color: var(--line); color: var(--text-secondary); font-size: 10px; padding: 2px 5px; border-radius: 4px; }
    \\  .send {
    \\    width: 32px;
    \\    height: 32px;
    \\    border: 1px solid rgba(255,255,255,0.08);
    \\    border-radius: 8px;
    \\    background: linear-gradient(180deg, #3a3a3a 0%, #111111 100%);
    \\    color: #f5f5f5;
    \\    cursor: pointer;
    \\    display: grid;
    \\    place-items: center;
    \\    flex: 0 0 32px;
    \\    transition: filter 120ms var(--ease), opacity 120ms var(--ease);
    \\  }
    \\  html.dark .send { border-color: rgba(255,255,255,0.18); background: linear-gradient(180deg, #4a4a4a 0%, #1f1f1f 100%); }
    \\  .send:hover:not(:disabled) { filter: brightness(1.15); }
    \\  .send:disabled { opacity: 0.35; cursor: default; }
    \\  .footnote { max-width: 48rem; margin: 6px auto 0; text-align: center; font-size: 11px; color: var(--muted); }
    \\
    \\  /* Modal */
    \\  .modal-backdrop { position: fixed; inset: 0; background: rgba(0, 0, 0, 0.4); display: none; place-items: center; z-index: 50; padding: 16px; }
    \\  .modal-backdrop.open { display: grid; }
    \\  html.dark .modal-backdrop { background: rgba(0, 0, 0, 0.6); }
    \\  .modal { width: min(500px, 100%); background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-xl); box-shadow: var(--shadow-lg); overflow: hidden; }
    \\  .modal-head { display: flex; align-items: center; justify-content: space-between; padding: 13px 16px; border-bottom: 1px solid var(--line); }
    \\  .modal-head h2 { margin: 0; font-size: 14.5px; font-weight: 600; }
    \\  .modal-body { padding: 16px; display: flex; flex-direction: column; gap: 16px; }
    \\  .setting-group { display: flex; flex-direction: column; gap: 8px; }
    \\  .setting-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
    \\  .setting-title { font-size: 13px; font-weight: 500; }
    \\  .setting-desc { color: var(--muted); font-size: 12.5px; line-height: 1.45; }
    \\  .setting-meta { color: var(--muted); font-size: 12.5px; font-variant-numeric: tabular-nums; }
    \\  .setting-divider { height: 1px; background: var(--line); }
    \\  .segmented { display: inline-flex; padding: 2px; border: 1px solid var(--line); border-radius: var(--r-md); background: var(--side); gap: 2px; }
    \\  .seg-btn { border: 0; background: transparent; color: var(--muted); font-size: 12px; font-weight: 500; padding: 4px 10px; border-radius: 6px; cursor: pointer; transition: background 120ms var(--ease), color 120ms var(--ease); }
    \\  .seg-btn:hover { color: var(--text); }
    \\  .seg-btn.active { background: var(--surface); color: var(--text); box-shadow: var(--shadow-sm); }
    \\  .token-row { display: flex; gap: 6px; }
    \\  .token-input { flex: 1; min-width: 0; padding: 7px 10px; border: 1px solid var(--line); border-radius: var(--r-md); background: var(--bg); color: var(--text); font-family: var(--font-mono); font-size: 12.5px; }
    \\  .token-input:focus { border-color: #555; outline: none; }
    \\  .btn-ghost { border: 1px solid var(--line); background: var(--surface); color: var(--text-secondary); padding: 6px 10px; border-radius: var(--r-md); font-size: 12.5px; cursor: pointer; white-space: nowrap; }
    \\  .btn-ghost:hover { background: var(--hover); color: var(--text); }
    \\  .btn-danger { border: 1px solid var(--danger); background: transparent; color: var(--danger); padding: 6px 11px; border-radius: var(--r-md); font-size: 12.5px; font-weight: 500; cursor: pointer; white-space: nowrap; transition: background 120ms var(--ease); }
    \\  .btn-danger:hover { background: var(--danger-bg); }
    \\  .shortcuts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px 16px; font-size: 12px; color: var(--muted); }
    \\  .shortcut-item { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    \\
    \\  /* Toast */
    \\  .toast {
    \\    position: fixed;
    \\    bottom: 20px;
    \\    left: 50%;
    \\    transform: translateX(-50%) translateY(8px);
    \\    background: var(--text);
    \\    color: var(--bg);
    \\    padding: 7px 13px;
    \\    border-radius: var(--r-md);
    \\    font-size: 12.5px;
    \\    font-weight: 500;
    \\    box-shadow: var(--shadow-lg);
    \\    opacity: 0;
    \\    pointer-events: none;
    \\    transition: opacity 150ms var(--ease), transform 150ms var(--ease);
    \\    z-index: 60;
    \\  }
    \\  .toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }
    \\
    \\  @media (hover: none) {
    \\    .actions-row, .session-del { opacity: 1; }
    \\  }
    \\  @media (max-width: 900px) {
    \\    .sidebar { position: fixed; left: 0; top: 0; bottom: 0; z-index: 40; transform: translateX(-105%); margin-left: 0 !important; transition: transform 200ms var(--ease); }
    \\    .sidebar.open { transform: translateX(0); box-shadow: var(--shadow-lg); }
    \\    .side-overlay { display: none; position: fixed; inset: 0; background: rgba(0, 0, 0, 0.35); z-index: 35; }
    \\    .side-overlay.open { display: block; }
    \\    .kbd-hide-mobile { display: none; }
    \\  }
    \\  @media (max-width: 600px) {
    \\    #log { padding: 18px 14px 14px; }
    \\    .composer-wrap { padding-left: 12px; padding-right: 12px; }
    \\    .suggestions { grid-template-columns: 1fr; }
    \\    .shortcuts { grid-template-columns: 1fr; }
    \\    .msg.user .bubble { max-width: 88%; }
    \\    .meta-pill { padding: 0 6px; }
    \\    .meta-pill:first-child { padding-left: 0; }
    \\    .meta-pill + .meta-pill { border-left: 0; }
    \\    .meta-pills { gap: 2px 8px; }
    \\  }
    \\  @media (prefers-reduced-motion: reduce) {
    \\    *, *::before, *::after { animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; }
    \\  }
    \\</style>
    \\</head>
    \\<body>
    \\<div class="app" id="app">
    \\  <aside class="sidebar" id="sidebar" aria-label="Chat history">
    \\    <div class="side-top">
    \\      <div class="side-brand">
    \\        <img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIzMiIgdmlld0JveD0iMCAwIDMyIDMyIiBmaWxsPSJub25lIj4KICA8cmVjdCB4PSIzIiB5PSIzIiB3aWR0aD0iMjYiIGhlaWdodD0iMjYiIHJ4PSI4IiBzdHJva2U9IiMwRjE3MkEiIHN0cm9rZS13aWR0aD0iMiIvPgogIDxwYXRoIGQ9Ik0xOS41IDExLjJBNS4yIDUuMiAwIDEgMCAyMS4yIDE2aC01IiBzdHJva2U9IiMwRjE3MkEiIHN0cm9rZS13aWR0aD0iMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIi8+CiAgPGNpcmNsZSBjeD0iMjEuNiIgY3k9IjIwLjQiIHI9IjEuMiIgZmlsbD0iIzAwQjhCMCIvPgo8L3N2Zz4K" alt="G(x) AI" class="logo-img">
    \\        <span>G(x) AI</span>
    \\      </div>
    \\    </div>
    \\    <div class="side-actions">
    \\      <button class="new-chat-btn" id="newChatSide" type="button">
    \\        <span class="new-chat-left"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14"/><path d="M5 12h14"/></svg>New chat</span>
    \\        <span class="kbd kbd-hide-mobile" id="newChatKbd">Ctrl+K</span>
    \\      </button>
    \\    </div>
    \\    <div class="side-section"><span>Chats</span><span id="sessionCount"></span></div>
    \\    <div class="sessions" id="sessions"></div>
    \\    <div class="side-foot">
    \\      <div class="status-line"><span class="status-dot" id="statusDot"></span><span id="statusText">Checking...</span></div>
    \\      <div class="side-foot-btns">
    \\        <button class="icon-btn" id="themeToggle" type="button" aria-label="Toggle theme" title="Toggle theme">
    \\          <svg id="iconSun" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
    \\          <svg id="iconMoon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" style="display:none"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>
    \\        </button>
    \\        <button class="icon-btn" id="settingsBtn" type="button" aria-label="Settings" title="Settings">
    \\          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
    \\        </button>
    \\      </div>
    \\    </div>
    \\  </aside>
    \\  <div class="side-overlay" id="sideOverlay"></div>
    \\  <div class="main-wrap">
    \\    <header class="topbar" id="topbar">
    \\      <div class="topbar-left">
    \\        <button class="icon-btn" id="menuBtn" type="button" aria-label="Toggle sidebar" title="Toggle sidebar (Ctrl+B)"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M9 3v18"/></svg></button>
    \\        <span class="model-badge" id="modelBadge"><span class="status-dot" id="topStatusDot"></span><span id="modelName">gx_ai-local</span></span>
    \\      </div>
    \\      <div class="topbar-right">
    \\        <button class="icon-btn" id="newChatTop" type="button" aria-label="New chat" title="New chat (Ctrl+K)"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4Z"/></svg></button>
    \\      </div>
    \\    </header>
    \\    <main class="main">
    \\      <div id="log" role="log" aria-live="polite"></div>
    \\    </main>
    \\    <div class="composer-wrap">
    \\      <div class="composer">
    \\        <form id="form">
    \\          <textarea id="q" rows="1" placeholder="Message G(x) AI..." autofocus></textarea>
    \\          <div class="composer-bar">
    \\            <div class="composer-help-wrap">
    \\              <button class="icon-btn composer-help-btn" id="hintBtn" type="button" aria-label="Input help" aria-expanded="false" title="Shortcuts">
    \\                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7c.7.6 1 1.2 1 2.3V18h6v-1c0-1.1.3-1.7 1-2.3A7 7 0 0 0 12 2Z"/></svg>
    \\              </button>
    \\              <div class="composer-help-pop" id="hintPop" role="note">
    \\                <div class="hint-row"><span class="kbd">Enter</span><span>Send message</span></div>
    \\                <div class="hint-row"><span class="kbd">Shift + Enter</span><span>New line</span></div>
    \\              </div>
    \\            </div>
    \\            <button id="send" class="send" type="submit" aria-label="Send message"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 7-7 7 7"/><path d="M12 19V5"/></svg></button>
    \\          </div>
    \\        </form>
    \\      </div>
    \\      <div class="footnote">Local inference on your machine. Verify important facts.</div>
    \\    </div>
    \\  </div>
    \\</div>
    \\
    \\<div class="modal-backdrop" id="settingsModal" role="dialog" aria-modal="true" aria-labelledby="settingsTitle">
    \\  <div class="modal">
    \\    <div class="modal-head"><h2 id="settingsTitle">Settings</h2><button class="icon-btn" id="closeSettings" type="button" aria-label="Close settings"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg></button></div>
    \\    <div class="modal-body">
    \\      <div class="setting-row">
    \\        <div><div class="setting-title">Appearance</div><div class="setting-desc">Match system or pick a fixed theme.</div></div>
    \\        <div class="segmented" role="group" aria-label="Theme">
    \\          <button class="seg-btn" type="button" data-theme="light">Light</button>
    \\          <button class="seg-btn" type="button" data-theme="dark">Dark</button>
    \\          <button class="seg-btn" type="button" data-theme="system">System</button>
    \\        </div>
    \\      </div>
    \\      <div class="setting-divider"></div>
    \\      <div class="setting-group">
    \\        <div><div class="setting-title">API token</div><div class="setting-desc">Only required if the server sets <code>GX_API_TOKEN</code>. Stored locally in this browser.</div></div>
    \\        <div class="token-row">
    \\          <input class="token-input" id="apiTokenInput" type="password" placeholder="Optional bearer token" autocomplete="off">
    \\          <button class="btn-ghost" id="toggleTokenBtn" type="button">Show</button>
    \\          <button class="btn-ghost" id="saveTokenBtn" type="button">Save</button>
    \\        </div>
    \\      </div>
    \\      <div class="setting-divider"></div>
    \\      <div class="setting-row">
    \\        <div><div class="setting-title">Chat history</div><div class="setting-meta" id="historyMeta">Loading...</div></div>
    \\        <button class="btn-danger" id="clearHistoryBtn" type="button">Clear chat</button>
    \\      </div>
    \\      <div class="setting-divider"></div>
    \\      <div class="setting-group">
    \\        <div class="setting-title">Keyboard shortcuts</div>
    \\        <div class="shortcuts">
    \\          <div class="shortcut-item"><span>New chat</span><span class="kbd" id="scNew">Ctrl+K</span></div>
    \\          <div class="shortcut-item"><span>Toggle sidebar</span><span class="kbd" id="scSide">Ctrl+B</span></div>
    \\          <div class="shortcut-item"><span>Send message</span><span class="kbd">Enter</span></div>
    \\          <div class="shortcut-item"><span>Close dialog</span><span class="kbd">Esc</span></div>
    \\        </div>
    \\      </div>
    \\    </div>
    \\  </div>
    \\</div>
    \\
    \\<div class="toast" id="toast" role="status" aria-live="polite"></div>
    \\
    \\<script>
    \\const isMac = /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent || '');
    \\const modLabel = isMac ? '⌘' : 'Ctrl+';
    \\document.getElementById('newChatKbd').textContent = modLabel + 'K';
    \\document.getElementById('scNew').textContent = modLabel + 'K';
    \\document.getElementById('scSide').textContent = modLabel + 'B';
    \\
    \\const appEl = document.getElementById('app');
    \\const topbar = document.getElementById('topbar');
    \\const log = document.getElementById('log');
    \\const form = document.getElementById('form');
    \\const input = document.getElementById('q');
    \\const send = document.getElementById('send');
    \\const themeBtn = document.getElementById('themeToggle');
    \\const modelNameEl = document.getElementById('modelName');
    \\const sessionsEl = document.getElementById('sessions');
    \\const sessionCountEl = document.getElementById('sessionCount');
    \\const statusDot = document.getElementById('statusDot');
    \\const topStatusDot = document.getElementById('topStatusDot');
    \\const statusText = document.getElementById('statusText');
    \\const toastEl = document.getElementById('toast');
    \\const sidebar = document.getElementById('sidebar');
    \\const overlay = document.getElementById('sideOverlay');
    \\const settingsModal = document.getElementById('settingsModal');
    \\const apiTokenInput = document.getElementById('apiTokenInput');
    \\
    \\const LOGO_SRC = document.querySelector('.logo-img').src;
    \\const I = {
    \\  copy: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>',
    \\  check: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>',
    \\  edit: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.375 2.625a1 1 0 0 1 3 3l-9.013 9.014a2 2 0 0 1-.853.505l-2.873.84a.5.5 0 0 1-.62-.62l.84-2.873a2 2 0 0 1 .506-.852z"/></svg>',
    \\  regen: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg>',
    \\  del: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/></svg>',
    \\  arrow: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>',
    \\  model: '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2 2 7l10 5 10-5-10-5Z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/></svg>',
    \\  tok: '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9h16"/><path d="M4 15h16"/><path d="M10 3 8 21"/><path d="M16 3l-2 18"/></svg>',
    \\  clk: '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg>',
    \\  spd: '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></svg>'
    \\};
    \\
    \\let lastQuestion = '';
    \\let toastTimer = null;
    \\function toast(msg){
    \\  toastEl.textContent = msg;
    \\  toastEl.classList.add('show');
    \\  clearTimeout(toastTimer);
    \\  toastTimer = setTimeout(()=>toastEl.classList.remove('show'), 1800);
    \\}
    \\
    \\const mediaDark = window.matchMedia('(prefers-color-scheme: dark)');
    \\function getThemePref(){ return localStorage.getItem('gx_theme') || 'system'; }
    \\function applyTheme(pref){
    \\  const dark = pref === 'dark' || (pref === 'system' && mediaDark.matches);
    \\  document.documentElement.classList.toggle('dark', dark);
    \\  document.getElementById('iconSun').style.display = dark ? 'none' : 'block';
    \\  document.getElementById('iconMoon').style.display = dark ? 'block' : 'none';
    \\  themeBtn.title = dark ? 'Switch to light theme' : 'Switch to dark theme';
    \\  document.querySelectorAll('.seg-btn').forEach(b=>b.classList.toggle('active', b.dataset.theme === pref));
    \\}
    \\applyTheme(getThemePref());
    \\mediaDark.addEventListener('change', ()=>{ if (getThemePref() === 'system') applyTheme('system'); });
    \\themeBtn.addEventListener('click', ()=>{
    \\  const next = document.documentElement.classList.contains('dark') ? 'light' : 'dark';
    \\  localStorage.setItem('gx_theme', next);
    \\  applyTheme(next);
    \\});
    \\document.querySelectorAll('.seg-btn').forEach(b=>b.addEventListener('click', ()=>{
    \\  localStorage.setItem('gx_theme', b.dataset.theme);
    \\  applyTheme(b.dataset.theme);
    \\}));
    \\
    \\function apiFetch(url, opts){
    \\  opts = opts || {};
    \\  const hdrs = Object.assign({}, opts.headers || {});
    \\  const tok = localStorage.getItem('gx_api_token') || '';
    \\  if (tok) hdrs['Authorization'] = 'Bearer ' + tok;
    \\  return fetch(url, Object.assign({}, opts, { headers: hdrs }));
    \\}
    \\
    \\async function checkHealth(){
    \\  try {
    \\    const r = await fetch('/health', { cache: 'no-store' });
    \\    const ok = r.ok;
    \\    statusDot.className = 'status-dot ' + (ok ? 'online' : 'offline');
    \\    topStatusDot.className = 'status-dot ' + (ok ? 'online' : 'offline');
    \\    statusText.textContent = ok ? 'Online' : 'Unavailable';
    \\  } catch (e) {
    \\    statusDot.className = 'status-dot offline';
    \\    topStatusDot.className = 'status-dot offline';
    \\    statusText.textContent = 'Offline';
    \\  }
    \\}
    \\checkHealth();
    \\setInterval(checkHealth, 30000);
    \\
    \\function msgIndexOf(el){ return Array.from(log.querySelectorAll('.msg')).indexOf(el); }
    \\function iconBtn(title, svg, onClick){
    \\  const b = document.createElement('button');
    \\  b.className = 'action-btn';
    \\  b.type = 'button';
    \\  b.title = title;
    \\  b.setAttribute('aria-label', title);
    \\  b.innerHTML = svg;
    \\  b.addEventListener('click', onClick);
    \\  return b;
    \\}
    \\function mkPill(svg, text){
    \\  const s = document.createElement('span');
    \\  s.className = 'meta-pill';
    \\  if (svg){
    \\    const icon = document.createElement('span');
    \\    icon.style.display = 'inline-flex';
    \\    icon.innerHTML = svg;
    \\    if (icon.firstChild) s.appendChild(icon.firstChild);
    \\  }
    \\  const label = document.createElement('span');
    \\  label.textContent = text;
    \\  s.appendChild(label);
    \\  return s;
    \\}
    \\function copyWithFeedback(btn, text){
    \\  if (!text) return;
    \\  navigator.clipboard.writeText(text).then(()=>{
    \\    btn.classList.add('copied');
    \\    btn.innerHTML = I.check;
    \\    toast('Copied');
    \\    setTimeout(()=>{ btn.classList.remove('copied'); btn.innerHTML = I.copy; }, 1400);
    \\  }).catch(()=>{});
    \\}
    \\
    \\/* Safe DOM-only markdown-lite renderer (never uses innerHTML on untrusted text) */
    \\const SVG_NS = 'http://www.w3.org/2000/svg';
    \\const SVG_TAGS = { svg:1, g:1, path:1, circle:1, ellipse:1, rect:1, line:1, polyline:1, polygon:1, text:1, tspan:1, defs:1, linearGradient:1, radialGradient:1, stop:1, clipPath:1, title:1, desc:1 };
    \\const SVG_DRAW = { path:1, circle:1, ellipse:1, rect:1, line:1, polyline:1, polygon:1, text:1, tspan:1 };
    \\const SVG_ATTRS = { viewBox:1, width:1, height:1, id:1, fill:1, stroke:1, 'stroke-width':1, 'stroke-linecap':1, 'stroke-linejoin':1, 'stroke-dasharray':1, 'stroke-dashoffset':1, 'stroke-miterlimit':1, 'stroke-opacity':1, 'fill-opacity':1, 'fill-rule':1, 'clip-rule':1, opacity:1, 'color-interpolation':1, 'color-interpolation-filters':1, d:1, cx:1, cy:1, r:1, rx:1, ry:1, x:1, y:1, x1:1, y1:1, x2:1, y2:1, points:1, transform:1, offset:1, 'stop-color':1, 'stop-opacity':1, gradientUnits:1, gradientTransform:1, 'clip-path':1, clipPathUnits:1, 'font-size':1, 'font-family':1, 'font-weight':1, 'font-style':1, 'text-anchor':1, 'dominant-baseline':1, dx:1, dy:1, 'letter-spacing':1, 'paint-order':1, 'vector-effect':1, 'preserveAspectRatio':1 };
    \\let svgSeq = 0;
    \\
    \\function safeImageUrl(raw){
    \\  if (typeof raw !== 'string' || raw.length > 2048) return null;
    \\  try {
    \\    const u = new URL(raw);
    \\    if (u.protocol !== 'https:' || u.username || u.password) return null;
    \\    return u.href;
    \\  } catch (e) { return null; }
    \\}
    \\function makeImageNode(rawAlt, rawUrl){
    \\  const href = safeImageUrl(rawUrl);
    \\  if (!href) return null;
    \\  const alt = String(rawAlt || '').slice(0, 200);
    \\  const wrap = document.createElement('span');
    \\  wrap.className = 'chat-image-wrap';
    \\  // Show only a placeholder first. The remote image is fetched after a click,
    \\  // so showing an answer or saved history does not contact the image site.
    \\  const btn = document.createElement('button');
    \\  btn.type = 'button'; btn.className = 'chat-image-placeholder';
    \\  btn.title = 'Load image from ' + href;
    \\  const label = document.createElement('span'); label.className = 'chat-image-label';
    \\  label.textContent = alt ? ('Load image: ' + alt) : 'Load image';
    \\  const urlEl = document.createElement('span'); urlEl.className = 'chat-image-url';
    \\  urlEl.textContent = href;
    \\  btn.appendChild(label); btn.appendChild(urlEl);
    \\  btn.addEventListener('click', ()=>{
    \\    const link = document.createElement('a');
    \\    link.className = 'chat-image-link'; link.href = href; link.target = '_blank'; link.rel = 'noopener noreferrer';
    \\    const img = document.createElement('img');
    \\    img.className = 'chat-image'; img.src = href; img.alt = alt; img.decoding = 'async';
    \\    img.referrerPolicy = 'no-referrer';
    \\    img.addEventListener('error', ()=>{
    \\      img.classList.add('broken');
    \\      const fb = document.createElement('span');
    \\      fb.className = 'chat-image-fallback';
    \\      fb.textContent = '[image could not load: ' + href + ']';
    \\      link.appendChild(fb);
    \\    });
    \\    link.appendChild(img);
    \\    wrap.textContent = '';
    \\    wrap.appendChild(link);
    \\  });
    \\  wrap.appendChild(btn);
    \\  return wrap;
    \\}
    \\
    \\/* Strict SVG filter: parse the XML, keep only allowlisted elements and
    \\   attributes, drop scripts, handlers, styles and every non-local URL.
    \\   Ids get a unique prefix so they cannot clash with page ids or CSS. */
    \\function sanitizeSvg(source){
    \\  const text = String(source || '').trim();
    \\  if (!text || text.length > 8000) return null;
    \\  if (/<!(DOCTYPE|ENTITY)/i.test(text)) return null;
    \\  let doc;
    \\  try { doc = new DOMParser().parseFromString(text, 'image/svg+xml'); } catch (e) { return null; }
    \\  if (!doc || !doc.documentElement) return null;
    \\  if (doc.getElementsByTagName('parsererror').length) return null;
    \\  const root = doc.documentElement;
    \\  if (root.localName !== 'svg' || root.namespaceURI !== SVG_NS) return null;
    \\  const prefix = 'gxsvg' + (++svgSeq) + '-';
    \\  let count = 0, drawable = 0, failed = false;
    \\  const has = (obj, key) => Object.prototype.hasOwnProperty.call(obj, key);
    \\  function copyNode(node, depth){
    \\    if (failed) return null;
    \\    if (node.nodeType === 3) return document.createTextNode(node.nodeValue || '');
    \\    if (node.nodeType !== 1) return null;
    \\    if (depth > 16 || ++count > 400){ failed = true; return null; }
    \\    const name = node.localName;
    \\    if (node.namespaceURI !== SVG_NS || !has(SVG_TAGS, name)) return null;
    \\    if (has(SVG_DRAW, name)) drawable++;
    \\    const el = document.createElementNS(SVG_NS, name);
    \\    for (const attr of Array.from(node.attributes || [])){
    \\      const an = attr.name;
    \\      if (!has(SVG_ATTRS, an)) continue;
    \\      let v = attr.value;
    \\      if (typeof v !== 'string' || v.length > 4096) continue;
    \\      if (an === 'id'){
    \\        if (!/^[A-Za-z_][A-Za-z0-9_-]{0,63}$/.test(v)) continue;
    \\        el.setAttribute('id', prefix + v);
    \\        continue;
    \\      }
    \\      if (/url\s*\(/i.test(v)){
    \\        const m = /^url\(\s*#([A-Za-z_][A-Za-z0-9_-]{0,63})\s*\)$/.exec(v);
    \\        if (!m) continue;
    \\        v = 'url(#' + prefix + m[1] + ')';
    \\      }
    \\      if (/javascript:|expression\s*\(|@import|data:/i.test(v)) continue;
    \\      el.setAttribute(an, v);
    \\    }
    \\    for (const child of Array.from(node.childNodes)){
    \\      const built = copyNode(child, depth + 1);
    \\      if (failed) return null;
    \\      if (built) el.appendChild(built);
    \\    }
    \\    return el;
    \\  }
    \\  const svg = copyNode(root, 0);
    \\  if (failed || !svg || drawable === 0) return null;
    \\  return svg;
    \\}
    \\
    \\function appendInline(parent, text){
    \\  const re = /(!\[[^\]\n]*\]\(https:\/\/[^\s)]+\)|\*\*[^*]+\*\*|`[^`]+`)/g;
    \\  let last = 0, m;
    \\  while ((m = re.exec(text)) !== null){
    \\    if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    \\    const tok = m[0];
    \\    if (tok.startsWith('![')){
    \\      const im = /^!\[([^\]]*)\]\((https:\/\/[^\s)]+)\)$/.exec(tok);
    \\      const node = im ? makeImageNode(im[1], im[2]) : null;
    \\      if (node) parent.appendChild(node); else parent.appendChild(document.createTextNode(tok));
    \\    } else if (tok.startsWith('**')){
    \\      const el = document.createElement('strong');
    \\      el.textContent = tok.slice(2, -2);
    \\      parent.appendChild(el);
    \\    } else {
    \\      const el = document.createElement('code');
    \\      el.textContent = tok.slice(1, -1);
    \\      parent.appendChild(el);
    \\    }
    \\    last = re.lastIndex;
    \\  }
    \\  if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
    \\}
    \\function renderMarkdown(container, raw){
    \\  container.textContent = '';
    \\  const text = String(raw || '').replace(/\r\n/g, '\n');
    \\  const fences = text.split(/```/);
    \\  for (let i = 0; i < fences.length; i++){
    \\    if (i % 2 === 1){
    \\      const lines = fences[i].split('\n');
    \\      const lang = (lines.shift() || '').trim() || 'text';
    \\      const codeText = lines.join('\n').replace(/\n$/, '');
    \\      const svg = lang.toLowerCase() === 'svg' ? sanitizeSvg(codeText) : null;
    \\      const box = document.createElement('div'); box.className = svg ? 'svg-block' : 'code-block';
    \\      const head = document.createElement('div'); head.className = 'code-head';
    \\      const label = document.createElement('span'); label.textContent = lang;
    \\      const cbtn = document.createElement('button'); cbtn.className = 'code-copy'; cbtn.type = 'button'; cbtn.textContent = 'Copy';
    \\      cbtn.addEventListener('click', ()=>{
    \\        navigator.clipboard.writeText(codeText).then(()=>{ cbtn.textContent = 'Copied'; setTimeout(()=>cbtn.textContent = 'Copy', 1400); }).catch(()=>{});
    \\      });
    \\      head.appendChild(label); head.appendChild(cbtn);
    \\      box.appendChild(head);
    \\      if (svg){
    \\        const body = document.createElement('div'); body.className = 'svg-body';
    \\        body.appendChild(svg); box.appendChild(body);
    \\      } else {
    \\        const pre = document.createElement('pre');
    \\        const code = document.createElement('code'); code.textContent = codeText;
    \\        pre.appendChild(code); box.appendChild(pre);
    \\      }
    \\      container.appendChild(box);
    \\    } else {
    \\      const blocks = fences[i].split(/\n{2,}/);
    \\      for (const blk of blocks){
    \\        const trimmed = blk.trim();
    \\        if (!trimmed) continue;
    \\        const lines = trimmed.split('\n');
    \\        const isList = lines.every(l => /^\s*[-*]\s+/.test(l));
    \\        if (isList){
    \\          const ul = document.createElement('ul');
    \\          for (const l of lines){
    \\            const li = document.createElement('li');
    \\            appendInline(li, l.replace(/^\s*[-*]\s+/, ''));
    \\            ul.appendChild(li);
    \\          }
    \\          container.appendChild(ul);
    \\        } else {
    \\          const p = document.createElement('p');
    \\          lines.forEach((l, li)=>{ if (li > 0) p.appendChild(document.createElement('br')); appendInline(p, l); });
    \\          container.appendChild(p);
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\function add(role, text, opts){
    \\  opts = opts || {};
    \\  const welcome = document.getElementById('welcome'); if (welcome) welcome.remove();
    \\  const msg = document.createElement('div');
    \\  msg.className = 'msg ' + role + (opts.error ? ' error' : '');
    \\  const bubble = document.createElement('div'); bubble.className = 'bubble';
    \\  const content = document.createElement('div'); content.className = 'content';
    \\  let rawText = text || '';
    \\  if (opts.pending){
    \\    const dots = document.createElement('div'); dots.className = 'dots';
    \\    dots.appendChild(document.createElement('span'));
    \\    dots.appendChild(document.createElement('span'));
    \\    dots.appendChild(document.createElement('span'));
    \\    content.appendChild(dots);
    \\  } else if (role === 'bot'){
    \\    renderMarkdown(content, rawText);
    \\  } else {
    \\    content.textContent = rawText;
    \\  }
    \\  bubble.appendChild(content);
    \\
    \\  const entry = { msg, content, setText(t, isErr){ rawText = t; msg.classList.toggle('error', !!isErr); if (role === 'bot' && !isErr) renderMarkdown(content, t); else content.textContent = t; }, meta: null, footer: null };
    \\
    \\  if (role === 'bot'){
    \\    const footer = document.createElement('div'); footer.className = 'bot-footer';
    \\    const meta = document.createElement('div'); meta.className = 'meta-pills';
    \\    const actions = document.createElement('div'); actions.className = 'actions-row';
    \\    const copyBtn = iconBtn('Copy', I.copy, ()=>copyWithFeedback(copyBtn, rawText));
    \\    actions.appendChild(copyBtn);
    \\    actions.appendChild(iconBtn('Regenerate', I.regen, ()=>{ if (lastQuestion) submitQuestion(lastQuestion); }));
    \\    actions.appendChild(iconBtn('Delete', I.del, async ()=>{
    \\      const idx = msgIndexOf(msg);
    \\      msg.remove();
    \\      if (idx >= 0) await apiFetch('/v1/history/delete-message',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index:idx})}).catch(()=>{});
    \\      if (!log.querySelector('.msg')) showWelcome();
    \\      refreshHistoryMeta();
    \\    }));
    \\    footer.appendChild(actions);
    \\    footer.appendChild(meta);
    \\    bubble.appendChild(footer);
    \\    msg.appendChild(bubble);
    \\    entry.meta = meta; entry.footer = footer;
    \\  } else {
    \\    msg.appendChild(bubble);
    \\    const actions = document.createElement('div'); actions.className = 'actions-row user-actions';
    \\    const copyBtn = iconBtn('Copy', I.copy, ()=>copyWithFeedback(copyBtn, rawText));
    \\    actions.appendChild(copyBtn);
    \\    actions.appendChild(iconBtn('Edit', I.edit, ()=>{ input.value = rawText; input.focus(); autoGrow(); }));
    \\    actions.appendChild(iconBtn('Delete', I.del, async ()=>{
    \\      const idx = msgIndexOf(msg);
    \\      msg.remove();
    \\      if (idx >= 0) await apiFetch('/v1/history/delete-message',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index:idx})}).catch(()=>{});
    \\      if (!log.querySelector('.msg')) showWelcome();
    \\      refreshHistoryMeta();
    \\    }));
    \\    msg.appendChild(actions);
    \\  }
    \\  log.appendChild(msg);
    \\  log.scrollTop = log.scrollHeight;
    \\  return entry;
    \\}
    \\
    \\function showWelcome(){
    \\  log.textContent = '';
    \\  const w = document.createElement('div'); w.className = 'empty'; w.id = 'welcome';
    \\  const mark = document.createElement('div'); mark.className = 'empty-mark';
    \\  const img = document.createElement('img'); img.src = LOGO_SRC; img.alt = 'G(x) AI';
    \\  mark.appendChild(img);
    \\  const h = document.createElement('h1'); h.textContent = 'Ask G(x) AI';
    \\  const p = document.createElement('p'); p.textContent = 'Fast, local, offline-ready answers.';
    \\  const grid = document.createElement('div'); grid.className = 'suggestions';
    \\  ['What is gravity?', 'Why is the sky blue?', 'What is energy?', 'What does AI mean?'].forEach(q=>{
    \\    const btn = document.createElement('button'); btn.className = 'suggestion'; btn.type = 'button';
    \\    const span = document.createElement('span'); span.textContent = q;
    \\    const icon = document.createElement('span'); icon.innerHTML = I.arrow;
    \\    btn.appendChild(span); btn.appendChild(icon.firstChild);
    \\    btn.addEventListener('click', ()=>submitQuestion(q));
    \\    grid.appendChild(btn);
    \\  });
    \\  w.appendChild(mark); w.appendChild(h); w.appendChild(p); w.appendChild(grid);
    \\  log.appendChild(w);
    \\}
    \\
    \\function autoGrow(){ input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 180) + 'px'; }
    \\input.addEventListener('input', autoGrow);
    \\input.addEventListener('keydown', (e)=>{
    \\  if (e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); form.requestSubmit ? form.requestSubmit() : form.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true })); }
    \\});
    \\log.addEventListener('scroll', ()=>topbar.classList.toggle('scrolled', log.scrollTop > 8));
    \\
    \\function toggleSidebar(){
    \\  if (window.innerWidth <= 900){ sidebar.classList.toggle('open'); overlay.classList.toggle('open'); }
    \\  else { appEl.classList.toggle('sidebar-collapsed'); }
    \\}
    \\function closeSidebar(){ sidebar.classList.remove('open'); overlay.classList.remove('open'); }
    \\document.getElementById('menuBtn').addEventListener('click', toggleSidebar);
    \\overlay.addEventListener('click', closeSidebar);
    \\
    \\async function refreshHistoryMeta(){
    \\  try {
    \\    const r = await apiFetch('/v1/history');
    \\    if (r.status === 401){ document.getElementById('historyMeta').textContent = 'Authorization required (set API token)'; return; }
    \\    const d = await r.json();
    \\    const n = (d.messages || []).length;
    \\    document.getElementById('historyMeta').textContent = n + ' message' + (n === 1 ? '' : 's') + ' in current chat';
    \\  } catch (e) {
    \\    document.getElementById('historyMeta').textContent = 'History unavailable';
    \\  }
    \\}
    \\async function loadHistory(){
    \\  try {
    \\    const r = await apiFetch('/v1/history');
    \\    if (!r.ok){ showWelcome(); return; }
    \\    const d = await r.json();
    \\    const msgs = d.messages || [];
    \\    if (!msgs.length){ showWelcome(); return; }
    \\    log.textContent = '';
    \\    for (const m of msgs){
    \\      if (m.role === 'user') lastQuestion = m.content || lastQuestion;
    \\      if (m.role === 'user' || m.role === 'assistant') add(m.role === 'user' ? 'user' : 'bot', m.content || '');
    \\    }
    \\    log.scrollTop = log.scrollHeight;
    \\  } catch (e) { showWelcome(); }
    \\}
    \\async function loadSessions(){
    \\  try {
    \\    const r = await apiFetch('/v1/sessions');
    \\    if (!r.ok){ sessionsEl.textContent = ''; sessionCountEl.textContent = ''; return; }
    \\    const d = await r.json();
    \\    sessionsEl.textContent = '';
    \\    const list = d.sessions || [];
    \\    sessionCountEl.textContent = list.length ? String(list.length) : '';
    \\    if (!list.length){
    \\      const empty = document.createElement('div'); empty.className = 'sessions-empty'; empty.textContent = 'No chats yet';
    \\      sessionsEl.appendChild(empty);
    \\      return;
    \\    }
    \\    const cur = d.current;
    \\    list.forEach(s=>{
    \\      const item = document.createElement('div');
    \\      item.className = 'session-item' + (s.id === cur ? ' active' : '');
    \\      const title = document.createElement('div');
    \\      title.className = 'session-title';
    \\      title.textContent = s.title || 'New chat';
    \\      title.title = s.title || 'New chat';
    \\      item.addEventListener('click', async ()=>{
    \\        await apiFetch('/v1/sessions/open', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({id:s.id}) });
    \\        await loadSessions(); await loadHistory(); closeSidebar();
    \\      });
    \\      const del = document.createElement('button');
    \\      del.className = 'session-del'; del.type = 'button'; del.title = 'Delete chat'; del.setAttribute('aria-label', 'Delete chat');
    \\      del.innerHTML = I.del;
    \\      del.addEventListener('click', async (e)=>{
    \\        e.stopPropagation();
    \\        await apiFetch('/v1/sessions/delete', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({id:s.id}) });
    \\        await loadSessions(); await loadHistory();
    \\        toast('Chat deleted');
    \\      });
    \\      item.appendChild(title); item.appendChild(del); sessionsEl.appendChild(item);
    \\    });
    \\  } catch (e) {}
    \\}
    \\async function newChat(){
    \\  await apiFetch('/v1/sessions/new', { method:'POST' }).catch(()=>{});
    \\  lastQuestion = '';
    \\  await loadSessions();
    \\  showWelcome();
    \\  input.focus();
    \\  refreshHistoryMeta();
    \\  closeSidebar();
    \\}
    \\document.getElementById('newChatSide').addEventListener('click', newChat);
    \\document.getElementById('newChatTop').addEventListener('click', newChat);
    \\
    \\apiTokenInput.value = localStorage.getItem('gx_api_token') || '';
    \\document.getElementById('toggleTokenBtn').addEventListener('click', (e)=>{
    \\  const show = apiTokenInput.type === 'password';
    \\  apiTokenInput.type = show ? 'text' : 'password';
    \\  e.currentTarget.textContent = show ? 'Hide' : 'Show';
    \\});
    \\document.getElementById('saveTokenBtn').addEventListener('click', ()=>{
    \\  const v = apiTokenInput.value.trim();
    \\  if (v) localStorage.setItem('gx_api_token', v); else localStorage.removeItem('gx_api_token');
    \\  toast(v ? 'API token saved' : 'API token cleared');
    \\  loadSessions(); loadHistory(); refreshHistoryMeta();
    \\});
    \\document.getElementById('settingsBtn').addEventListener('click', ()=>{ closeSidebar(); settingsModal.classList.add('open'); refreshHistoryMeta(); });
    \\document.getElementById('closeSettings').addEventListener('click', ()=>settingsModal.classList.remove('open'));
    \\settingsModal.addEventListener('click', (e)=>{ if (e.target === settingsModal) settingsModal.classList.remove('open'); });
    \\const hintBtn = document.getElementById('hintBtn');
    \\const hintPop = document.getElementById('hintPop');
    \\hintBtn.addEventListener('click', (e)=>{ e.stopPropagation(); const open = hintPop.classList.toggle('open'); hintBtn.setAttribute('aria-expanded', open ? 'true' : 'false'); });
    \\document.addEventListener('click', (e)=>{ if (!hintPop.contains(e.target) && e.target !== hintBtn) { hintPop.classList.remove('open'); hintBtn.setAttribute('aria-expanded','false'); } });
    \\document.getElementById('clearHistoryBtn').addEventListener('click', async ()=>{
    \\  await apiFetch('/v1/history/clear', { method:'POST' }).catch(()=>{});
    \\  lastQuestion = '';
    \\  showWelcome(); refreshHistoryMeta(); await loadSessions();
    \\  toast('Chat cleared');
    \\});
    \\
    \\document.addEventListener('keydown', (e)=>{
    \\  const mod = e.ctrlKey || e.metaKey;
    \\  if (mod && e.key.toLowerCase() === 'k'){ e.preventDefault(); newChat(); }
    \\  else if (mod && e.key.toLowerCase() === 'b'){ e.preventDefault(); toggleSidebar(); }
    \\  else if (e.key === 'Escape'){ settingsModal.classList.remove('open'); closeSidebar(); }
    \\});
    \\
    \\let activeController = null;
    \\let activePending = null;
    \\let stopRequested = false;
    \\function setSendMode(mode){
    \\  if (mode === 'stop'){
    \\    send.dataset.mode = 'stop';
    \\    send.title = 'Stop';
    \\    send.setAttribute('aria-label', 'Stop generating');
    \\    send.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2.5"/></svg>';
    \\  } else {
    \\    send.dataset.mode = 'send';
    \\    send.title = 'Send (Enter)';
    \\    send.setAttribute('aria-label', 'Send message');
    \\    send.innerHTML = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 7-7 7 7"/><path d="M12 19V5"/></svg>';
    \\  }
    \\}
    \\async function submitQuestion(rawQuestion){
    \\  if (send.dataset.mode === 'stop'){
    \\    stopRequested = true;
    \\    if (activeController) activeController.abort();
    \\    return;
    \\  }
    \\  const question = String(rawQuestion || '').trim();
    \\  if (!question || send.disabled) return;
    \\  input.value = ''; autoGrow(); lastQuestion = question;
    \\  add('user', question);
    \\  const pending = add('bot', '', { pending: true });
    \\  activePending = pending;
    \\  stopRequested = false;
    \\  activeController = new AbortController();
    \\  setSendMode('stop');
    \\  try {
    \\    const res = await apiFetch('/v1/chat/completions', {
    \\      method: 'POST',
    \\      headers: { 'Content-Type': 'application/json', 'X-GX-UI': '1' },
    \\      body: JSON.stringify({ model: modelNameEl.textContent || 'gx_ai-local', messages: [{ role: 'user', content: question }] }),
    \\      signal: activeController.signal
    \\    });
    \\    const data = await res.json();
    \\    if (!res.ok){
    \\      pending.setText(data.error?.message || ('Error ' + res.status), true);
    \\    } else {
    \\      const answer = data.choices?.[0]?.message?.content || 'No answer.';
    \\      if (data.model) modelNameEl.textContent = data.model;
    \\      // Reveal answer progressively (token-like chunks) for chat UX.
    \\      const parts = answer.match(/\S+\s*/g) || [answer];
    \\      let shown = '';
    \\      pending.setText('', false);
    \\      for (let i = 0; i < parts.length; i++){
    \\        if (stopRequested) break;
    \\        shown += parts[i];
    \\        pending.setText(shown, false);
    \\        await new Promise(r => setTimeout(r, 18));
    \\      }
    \\      if (stopRequested && !shown) pending.setText('Stopped.', true);
    \\      if (data.timings && pending.meta){
    \\        pending.meta.innerHTML = '';
    \\        const modeLabel = data.mode || (data.model === 'gx_ai-lm' ? 'lm' : 'qa');
    \\        const p = data.lm_params ? (data.lm_params >= 1000000 ? (data.lm_params/1000000).toFixed(1)+'M' : Math.round(data.lm_params/1000)+'K') : '';
    \\        const label = (data.model || modelNameEl.textContent || 'gx_ai-local') + ' · ' + modeLabel + (p ? ' · ' + p : '');
    \\        pending.meta.appendChild(mkPill(I.model, label));
    \\        if (data.usage) pending.meta.appendChild(mkPill(I.tok, data.usage.prompt_tokens + '→' + data.usage.completion_tokens + ' tok'));
    \\        const dbg = data.debug || null;
    \\        if (dbg){
    \\          const conf = Number(dbg.confidence);
    \\          pending.meta.appendChild(mkPill(I.model, String(dbg.source || 'none')));
    \\          pending.meta.appendChild(mkPill(I.check, (Number.isFinite(conf) ? Math.round(Math.max(0, Math.min(1, conf)) * 100) + '%' : 'n/a')));
    \\        }
    \\        const ms = dbg ? Number(dbg.latency_ms) : data.timings.answer_ms;
    \\        const tps = dbg ? Number(dbg.tokens_per_second) : data.timings.tokens_per_second;
    \\        pending.meta.appendChild(mkPill(I.clk, (Number.isFinite(ms) ? ms : 0).toFixed(1) + ' ms'));
    \\        pending.meta.appendChild(mkPill(I.spd, Math.round(Number.isFinite(tps) ? tps : 0).toLocaleString() + ' tok/s'));
    \\      }
    \\    }
    \\    refreshHistoryMeta(); loadSessions();
    \\  } catch (err) {
    \\    if (err && err.name === 'AbortError') {
    \\      pending.setText(pending.text ? pending.text.textContent || 'Stopped.' : 'Stopped.', true);
    \\    } else {
    \\      pending.setText('Request failed: ' + err, true);
    \\    }
    \\  } finally {
    \\    activeController = null;
    \\    activePending = null;
    \\    stopRequested = false;
    \\    setSendMode('send');
    \\    log.scrollTop = log.scrollHeight;
    \\    input.focus();
    \\  }
    \\}
    \\
    \\form.addEventListener('submit', (e)=>{ e.preventDefault(); submitQuestion(input.value); });
    \\apiFetch('/v1/models').then(r=>r.ok?r.json():null).then(d=>{ const id=d?.data?.[0]?.id; if (id) modelNameEl.textContent = id; }).catch(()=>{});
    \\loadSessions(); loadHistory();
    \\</script>
    \\</body>
    \\</html>
;
test "applyChatStop truncates at stop marker" {
    const r = applyChatStop(.{ .text = "Hello END world", .new_tokens = 3 }, "END");
    try std.testing.expectEqualStrings("Hello ", r.text);
    const r2 = applyChatStop(.{ .text = "no stop here", .new_tokens = 1 }, "END");
    try std.testing.expectEqualStrings("no stop here", r2.text);
    const r3 = applyChatStop(.{ .text = "abc", .new_tokens = 1 }, null);
    try std.testing.expectEqualStrings("abc", r3.text);
}

test "tryFactMatchFromRetrieval handles empty retrieval and valid retrieval" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const test_facts = [_]qa.Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light." },
    };
    var answerer = try Answerer.init(a, &test_facts);
    defer answerer.deinit(a);

    const empty_match = answerer.tryFactMatchFromRetrieval("Why is the sky blue", &.{});
    try std.testing.expect(empty_match == null);

    var retrieved = [_]qa.Model.Retrieval{.{
        .class = 0,
        .score = 1.0,
        .prob = 1.0,
        .lexical = 1.0,
    }};
    const m = answerer.tryFactMatchFromRetrieval("Why is the sky blue", &retrieved);
    try std.testing.expect(m != null);
    if (m) |match| {
        try std.testing.expectEqualStrings("Air scatters blue light more than red light.", match.fact.a);
    }
}

test "chat request parses messages and model" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const req = try parseChatRequest(
        arena,
        "{\"model\":\"my-model\",\"messages\":[{\"role\":\"system\",\"content\":\"be nice\"},{\"role\":\"user\",\"content\":\"Why is the sky blue?\"}]}",
    );
    try std.testing.expectEqualStrings("Why is the sky blue?", req.question);
    try std.testing.expectEqualStrings("my-model", req.model);

    const parts = try parseChatRequest(
        arena,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"What\"},{\"type\":\"text\",\"text\":\"is DNA?\"}]}]}",
    );
    try std.testing.expectEqualStrings("What is DNA?", parts.question);
    try std.testing.expectEqualStrings(model_name, parts.model);

    const opts = try parseChatRequest(
        arena,
        "{\"max_tokens\":5,\"temperature\":0.7,\"stop\":\"END\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
    );
    try std.testing.expectEqual(@as(usize, 5), opts.max_tokens);
    try std.testing.expectApproxEqAbs(0.7, opts.temperature, 1e-9);
    try std.testing.expectEqualStrings("END", opts.stop.?);

    const zero = try parseChatRequest(
        arena,
        "{\"max_tokens\":0,\"temperature\":\"0.5\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
    );
    try std.testing.expectEqual(@as(usize, 0), zero.max_tokens);
    try std.testing.expectApproxEqAbs(0.2, zero.temperature, 1e-9);

    try std.testing.expectError(error.InvalidRequest, parseChatRequest(
        arena,
        "{\"max_tokens\":513,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
    ));

    try std.testing.expectError(error.InvalidJson, parseChatRequest(arena, "not json"));
    try std.testing.expectError(error.InvalidRequest, parseChatRequest(arena, "{\"messages\":[]}"));
}

test "chat response is valid JSON with escaped answer" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const json = try buildChatResponse(arena, "gx_ai-local", "Say \"hi\"\nnow", 4, 10, 2_000_000);
    try std.testing.expect(std.mem.find(u8, json, "\\\"hi\\\"\\nnow") != null);

    var parsed = try std.json.parseFromSlice(std.json.Value, arena, json, .{});
    defer parsed.deinit();
    const choices = parsed.value.object.get("choices").?;
    const message = choices.array.items[0].object.get("message").?;
    try std.testing.expectEqualStrings("Say \"hi\"\nnow", message.object.get("content").?.string);

    const usage = parsed.value.object.get("usage").?;
    try std.testing.expectEqual(@as(i64, 4), usage.object.get("prompt_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 10), usage.object.get("completion_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 14), usage.object.get("total_tokens").?.integer);
    const timings = parsed.value.object.get("timings").?;
    try std.testing.expect(timings.object.get("tokens_per_second").?.float > 0);
}

test "trinary response carries trinary text that decodes to content" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const json = try buildChatResponseEx(arena, "gx_ai-local", "qa", 0, "Hello é 世界\n", 3, 5, 1_000_000, true);
    var parsed = try std.json.parseFromSlice(std.json.Value, arena, json, .{});
    defer parsed.deinit();
    const message = parsed.value.object.get("choices").?.array.items[0].object.get("message").?;
    const content = message.object.get("content").?.string;
    const trinary = message.object.get("trinary_content").?.string;
    try std.testing.expectEqualStrings("Hello é 世界\n", content);
    const back = try trit_text.decode(arena, trinary);
    try std.testing.expectEqualStrings(content, back);
}

test "sanitizeUtf8 replaces bad bytes and keeps valid text" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const ok = try sanitizeUtf8(a, "hello é");
    try std.testing.expectEqualStrings("hello é", ok);

    const fixed = try sanitizeUtf8(a, "a\xff\xfe" ++ "b");
    try std.testing.expect(std.unicode.utf8ValidateSlice(fixed));
    try std.testing.expectEqualStrings("a\u{FFFD}\u{FFFD}b", fixed);

    const cut = try sanitizeUtf8(a, "x\xc3");
    try std.testing.expect(std.unicode.utf8ValidateSlice(cut));
    try std.testing.expectEqualStrings("x\u{FFFD}", cut);
}

test "env parsing handles quotes, comments, export, and bad lines" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const env = parseEnvData(a,
        \\# comment line
        \\GX_PORT=8080
        \\GX_HOST = "127.0.0.1" # trailing comment
        \\export GX_API_TOKEN='secret-token'
        \\GX_MODEL_NAME=My Bot # note
        \\GX_CORS_ORIGIN=http://x/#frag
        \\not a key value line
        \\1BAD=x
        \\=novalue
        \\GX_TOP_K=5
        \\GX_QA_REPHRASE=off
    );
    try std.testing.expectEqualStrings("8080", envGet(env, "GX_PORT").?);
    try std.testing.expectEqualStrings("127.0.0.1", envGet(env, "GX_HOST").?);
    try std.testing.expectEqualStrings("secret-token", envGet(env, "GX_API_TOKEN").?);
    try std.testing.expectEqualStrings("My Bot", envGet(env, "GX_MODEL_NAME").?);
    try std.testing.expectEqualStrings("http://x/#frag", envGet(env, "GX_CORS_ORIGIN").?);
    try std.testing.expectEqualStrings("5", envGet(env, "GX_TOP_K").?);
    try std.testing.expect(envGet(env, "1BAD") == null);
    try std.testing.expect(envGet(env, "not a key value line") == null);
    try std.testing.expectEqual(@as(usize, 7), env.entries.items.len);
    try std.testing.expect(!envBool(env, "GX_QA_REPHRASE", true));
    try std.testing.expect(!envBool(env, "GX_QA_REPHRASE", false));
    try std.testing.expect(envBool(env, "GX_UNSET_FLAG", true));
    try std.testing.expect(!envBool(env, "GX_UNSET_FLAG", false));
}

test "session ids use wall time and differ" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const id1 = try makeSessionId(a, io);
    defer a.free(id1);
    const id2 = try makeSessionId(a, io);
    defer a.free(id2);
    try std.testing.expect(validSessionId(id1));
    try std.testing.expect(validSessionId(id2));
    try std.testing.expect(!std.mem.eql(u8, id1, id2));
    const dash = std.mem.indexOfScalar(u8, id1, '-') orelse return error.TestUnexpectedResult;
    const ts = try std.fmt.parseInt(i96, id1[1..dash], 10);
    const now = std.Io.Clock.Timestamp.now(io, .real).raw.toNanoseconds();
    const diff = if (now > ts) now - ts else ts - now;
    try std.testing.expect(diff < 60 * 1_000_000_000);
}

test "history larger than 2 MB is kept when a message is appended" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = try a.dupe(u8, dir_buf[0..dir_len]);
    defer a.free(dir);
    const hist_path = try std.fmt.allocPrint(a, "{s}/chat.json", .{dir});
    defer a.free(hist_path);

    const big = try a.alloc(u8, 3 * 1024 * 1024);
    defer a.free(big);
    @memset(big, 'a');
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try out.writer.writeAll("[{\"role\":\"user\",\"content\":\"");
    try out.writer.writeAll(big);
    try out.writer.writeAll("\"}]");
    ensureDir(io, dir);
    try writeFile(io, dir, hist_path, out.written());

    const state = ServerState{ .answerer = undefined, .history_path = hist_path };
    appendHistory(&state, io, "hello", "world");

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const json = try historyJson(arena, io, hist_path);
    try std.testing.expect(json.len > 2 * 1024 * 1024);
    const parsed = try std.json.parseFromSlice(std.json.Value, arena, json, .{});
    const msgs = parsed.value.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), msgs.len);
    try std.testing.expectEqualStrings("hello", msgs[1].object.get("content").?.string);
    try std.testing.expectEqualStrings("world", msgs[2].object.get("content").?.string);
}

test "originAllowed accepts same origin and rejects foreign origins" {
    try std.testing.expect(originAllowed("http://127.0.0.1:8080", "127.0.0.1:8080", null));
    try std.testing.expect(originAllowed("https://localhost:8443", "localhost:8443", null));
    try std.testing.expect(!originAllowed("https://evil.example", "127.0.0.1:8080", null));
    try std.testing.expect(!originAllowed("http://127.0.0.1:8080.evil.example", "127.0.0.1:8080", null));
    try std.testing.expect(!originAllowed("null", "127.0.0.1:8080", null));
    try std.testing.expect(!originAllowed("http://127.0.0.1:8080", null, null));
    try std.testing.expect(originAllowed("https://app.example", "127.0.0.1:8080", "https://app.example"));
}

test "truncateUtf8, constantTimeEqual, and jsonGetString" {
    // 2-byte UTF-8 "é" (0xC3 0xA9): cutting at byte 2 must not split it.
    try std.testing.expectEqualStrings("a", truncateUtf8("aé", 2));
    try std.testing.expectEqualStrings("aé", truncateUtf8("aé", 3));
    try std.testing.expect(constantTimeEqual("secret-token", "secret-token"));
    try std.testing.expect(!constantTimeEqual("secret-token", "secret-tokeN"));
    try std.testing.expect(!constantTimeEqual("short", "longer"));

    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try std.testing.expectEqualStrings("s123", jsonGetString(arena, "{\"nested\":{\"id\":\"wrong\"},\"id\":\"s123\"}", "id").?);
    try std.testing.expect(jsonGetString(arena, "{\"nested\":{\"id\":\"wrong\"}}", "id") == null);
    try std.testing.expectEqualStrings("a\"b", jsonGetString(arena, "{\"id\":\"a\\\"b\"}", "id").?);
}

test "session helpers store, list, open, and delete sessions" {
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    // Session id validation.
    try std.testing.expect(validSessionId("s123-abcd"));
    try std.testing.expect(!validSessionId(""));
    try std.testing.expect(!validSessionId("../x"));
    try std.testing.expect(!validSessionId("has space"));
    try std.testing.expect(!validSessionId("toolongtoolongtoolongtoolongtoolongtoolongtoolongtoolongtoolongtoolongx"));

    // History folder names.
    try std.testing.expectEqualStrings("history", historyDir(null));
    try std.testing.expectEqualStrings("history", historyDir("history/chat.json"));
    try std.testing.expectEqualStrings(".", historyDir("chat.json"));
    try std.testing.expectEqualStrings(".", historyDir("./chat.json"));
    try std.testing.expectEqualStrings("saved/chats", historyDir("saved/chats"));

    const id_a = try makeSessionId(a, io);
    const id_b = try makeSessionId(a, io);
    try std.testing.expect(validSessionId(id_a));
    try std.testing.expect(validSessionId(id_b));

    // Current session round trip.
    try setCurrentSession(a, io, dir, id_a);
    try std.testing.expectEqualStrings(id_a, try currentSessionId(a, io, dir));

    // Save and load messages, including JSON special characters.
    const msgs = [_]ChatMsg{
        .{ .role = "user", .content = "Say \"hi\"\nplease" },
        .{ .role = "assistant", .content = "Hi\\there" },
    };
    try saveHistoryById(a, io, dir, id_a, &msgs);
    const got = try loadHistoryById(a, io, dir, id_a);
    try std.testing.expectEqual(@as(usize, 2), got.len);
    try std.testing.expectEqualStrings("user", got[0].role);
    try std.testing.expectEqualStrings("Say \"hi\"\nplease", got[0].content);
    try std.testing.expectEqualStrings("assistant", got[1].role);
    try std.testing.expectEqualStrings("Hi\\there", got[1].content);

    // A missing session reads as empty.
    const missing = try loadHistoryById(a, io, dir, id_b);
    try std.testing.expectEqual(@as(usize, 0), missing.len);

    // Session index: newest first, then delete one.
    try upsertSessionIndex(a, io, dir, id_a, "First chat");
    try upsertSessionIndex(a, io, dir, id_b, "Second chat");
    var index = try readSessionsIndex(a, io, dir);
    try std.testing.expectEqual(@as(usize, 2), index.len);
    try std.testing.expectEqualStrings(id_b, index[0].id);
    try std.testing.expectEqualStrings("Second chat", index[0].title);
    try std.testing.expectEqualStrings(id_a, index[1].id);
    try std.testing.expectEqualStrings("First chat", index[1].title);

    try deleteSessionFromIndex(a, io, dir, id_a);
    index = try readSessionsIndex(a, io, dir);
    try std.testing.expectEqual(@as(usize, 1), index.len);
    try std.testing.expectEqualStrings(id_b, index[0].id);
    try std.testing.expectEqualStrings("Second chat", index[0].title);
}

/// Send one raw HTTP request to a test listener and return the raw response.
/// The response is allocated with `alloc`.
fn testHttpRequest(
    io: std.Io,
    listener: *std.Io.net.Server,
    state: *const ServerState,
    addr: *const std.Io.net.IpAddress,
    alloc: std.mem.Allocator,
    request: []const u8,
) ![]u8 {
    var client = try addr.connect(io, .{ .mode = .stream });
    defer client.close(io);
    {
        var wbuf: [4096]u8 = undefined;
        var cw = client.writer(io, &wbuf);
        try cw.interface.writeAll(request);
        try cw.interface.flush();
    }
    const server_stream = try listener.accept(io);
    handleConnection(io, server_stream, std.heap.page_allocator, state) catch |err| {
        log.print("test handler error: {s}\n", .{@errorName(err)});
    };
    server_stream.close(io);
    var rbuf: [8192]u8 = undefined;
    var cr = client.reader(io, &rbuf);
    return try cr.interface.allocRemaining(alloc, .limited(64 * 1024));
}

fn testGetHistoryBody(
    io: std.Io,
    listener: *std.Io.net.Server,
    state: *const ServerState,
    addr: *const std.Io.net.IpAddress,
    alloc: std.mem.Allocator,
    host: []const u8,
) ![]const u8 {
    const req = try std.fmt.allocPrint(alloc, "GET /v1/history HTTP/1.1\r\nHost: {s}\r\nConnection: close\r\n\r\n", .{host});
    const resp = try testHttpRequest(io, listener, state, addr, alloc, req);
    try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200"));
    const sep = std.mem.indexOf(u8, resp, "\r\n\r\n") orelse return error.TestUnexpectedResult;
    return resp[sep + 4 ..];
}

fn clearAnswerCacheForTest(io: std.Io) void {
    answer_cache_mutex.lock(io) catch return;
    defer answer_cache_mutex.unlock(io);
    const gpa = std.heap.page_allocator;
    var it = answer_cache.iterator();
    while (it.next()) |entry| {
        gpa.free(entry.key_ptr.*);
        gpa.free(entry.value_ptr.answer);
        gpa.free(entry.value_ptr.source);
    }
    answer_cache.clearRetainingCapacity();
}

test "answer cache keeps full keys, evicts old entries, and checks configured model" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const state = ServerState{ .answerer = undefined, .model_name = "configured-model" };
    try std.testing.expect(isServerModelName(&state, model_name));
    try std.testing.expect(isServerModelName(&state, "configured-model"));
    try std.testing.expect(!isServerModelName(&state, "custom-leak-model"));

    clearAnswerCacheForTest(io);
    defer clearAnswerCacheForTest(io);

    const prefix = try a.alloc(u8, 600);
    defer a.free(prefix);
    @memset(prefix, 'a');
    const q1 = try std.fmt.allocPrint(a, "{s} one", .{prefix});
    defer a.free(q1);
    const q2 = try std.fmt.allocPrint(a, "{s} two", .{prefix});
    defer a.free(q2);
    cachePut(io, q1, "first", "qa", 0.5);
    cachePut(io, q2, "second", "doc", 0.75);
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const hit1 = cacheGet(arena, io, q1) orelse return error.TestUnexpectedResult;
    const hit2 = cacheGet(arena, io, q2) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("first", hit1.answer);
    try std.testing.expectEqualStrings("qa", hit1.source);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), hit1.confidence, 1e-9);
    try std.testing.expectEqualStrings("second", hit2.answer);
    try std.testing.expectEqualStrings("doc", hit2.source);

    clearAnswerCacheForTest(io);
    for (0..max_cache_entries) |i| {
        var buf: [64]u8 = undefined;
        const q = std.fmt.bufPrint(&buf, "evict question {d}", .{i}) catch return error.TestUnexpectedResult;
        cachePut(io, q, "answer", "qa", 1.0);
    }
    cachePut(io, "overflow question", "new answer", "doc", 0.9);
    const hit = cacheGet(arena, io, "overflow question") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("new answer", hit.answer);
    answer_cache_mutex.lock(io) catch return error.TestUnexpectedResult;
    defer answer_cache_mutex.unlock(io);
    try std.testing.expectEqual(max_cache_entries, answer_cache.count());
}

test "server request handling: bearer auth, cross-origin POST, and X-GX-UI history" {
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const hist_path = try std.fmt.allocPrint(a, "{s}/chat.json", .{dir_buf[0..dir_len]});
    const server_log_path = try std.fmt.allocPrint(a, "{s}/server.log", .{dir_buf[0..dir_len]});
    try log.init(io, server_log_path);
    defer log.deinit();

    const test_facts = [_]qa.Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light." },
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass toward each other." },
    };
    var answerer = try Answerer.init(a, &test_facts);
    const state = ServerState{ .answerer = &answerer, .history_path = hist_path, .model_name = model_name, .top_k = 3 };

    const old_token = api_token;
    const old_cors = cors_origin;
    defer {
        api_token = old_token;
        cors_origin = old_cors;
    }

    const localhost = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var listener = try localhost.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    const port = listener.socket.address.getPort();
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
    const host = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port});

    // ---- 1. Bearer token auth on /v1 routes ----
    api_token = "secret-token";
    cors_origin = null;

    // /health stays open without a token.
    const health_req = try std.fmt.allocPrint(a, "GET /health HTTP/1.1\r\nHost: {s}\r\nConnection: close\r\n\r\n", .{host});
    const health_resp = try testHttpRequest(io, &listener, &state, &addr, a, health_req);
    try std.testing.expect(std.mem.startsWith(u8, health_resp, "HTTP/1.1 200"));

    // /v1 without a token is rejected.
    const models_no_auth = try std.fmt.allocPrint(a, "GET /v1/models HTTP/1.1\r\nHost: {s}\r\nConnection: close\r\n\r\n", .{host});
    const r_no_auth = try testHttpRequest(io, &listener, &state, &addr, a, models_no_auth);
    try std.testing.expect(std.mem.startsWith(u8, r_no_auth, "HTTP/1.1 401"));

    // /v1 with a wrong token is rejected.
    const models_bad = try std.fmt.allocPrint(a, "GET /v1/models HTTP/1.1\r\nHost: {s}\r\nAuthorization: Bearer wrong-token\r\nConnection: close\r\n\r\n", .{host});
    const r_bad = try testHttpRequest(io, &listener, &state, &addr, a, models_bad);
    try std.testing.expect(std.mem.startsWith(u8, r_bad, "HTTP/1.1 401"));

    // /v1 with the right token is allowed.
    const models_ok = try std.fmt.allocPrint(a, "GET /v1/models HTTP/1.1\r\nHost: {s}\r\nAuthorization: Bearer secret-token\r\nConnection: close\r\n\r\n", .{host});
    const r_ok = try testHttpRequest(io, &listener, &state, &addr, a, models_ok);
    try std.testing.expect(std.mem.startsWith(u8, r_ok, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, r_ok, "\"id\":\"gx_ai-local\"") != null);

    // Header names are case-insensitive.
    const models_lower = try std.fmt.allocPrint(a, "GET /v1/models HTTP/1.1\r\nHost: {s}\r\nauthorization: Bearer secret-token\r\nConnection: close\r\n\r\n", .{host});
    const r_lower = try testHttpRequest(io, &listener, &state, &addr, a, models_lower);
    try std.testing.expect(std.mem.startsWith(u8, r_lower, "HTTP/1.1 200"));

    // POST routes under /v1 also need the token.
    const clear_no_auth = try std.fmt.allocPrint(a, "POST /v1/history/clear HTTP/1.1\r\nHost: {s}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{host});
    const r_clear_no_auth = try testHttpRequest(io, &listener, &state, &addr, a, clear_no_auth);
    try std.testing.expect(std.mem.startsWith(u8, r_clear_no_auth, "HTTP/1.1 401"));

    // OPTIONS preflight skips the token check.
    const opts_req = try std.fmt.allocPrint(a, "OPTIONS /v1/models HTTP/1.1\r\nHost: {s}\r\nConnection: close\r\n\r\n", .{host});
    const r_opts = try testHttpRequest(io, &listener, &state, &addr, a, opts_req);
    try std.testing.expect(std.mem.startsWith(u8, r_opts, "HTTP/1.1 204"));

    // ---- 2. Cross-origin POST check ----
    api_token = null;
    cors_origin = null;

    const evil_clear = try std.fmt.allocPrint(a, "POST /v1/history/clear HTTP/1.1\r\nHost: {s}\r\nOrigin: https://evil.example\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{host});
    const r_evil = try testHttpRequest(io, &listener, &state, &addr, a, evil_clear);
    try std.testing.expect(std.mem.startsWith(u8, r_evil, "HTTP/1.1 403"));
    try std.testing.expect(std.mem.indexOf(u8, r_evil, "Cross-origin POST is not allowed.") != null);

    // Cross-origin session actions are blocked too.
    const evil_new = try std.fmt.allocPrint(a, "POST /v1/sessions/new HTTP/1.1\r\nHost: {s}\r\nOrigin: https://evil.example\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{host});
    const r_evil_new = try testHttpRequest(io, &listener, &state, &addr, a, evil_new);
    try std.testing.expect(std.mem.startsWith(u8, r_evil_new, "HTTP/1.1 403"));

    // Same-origin POST passes.
    const same_origin = try std.fmt.allocPrint(a, "http://{s}", .{host});
    const same_clear = try std.fmt.allocPrint(a, "POST /v1/history/clear HTTP/1.1\r\nHost: {s}\r\nOrigin: {s}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{ host, same_origin });
    const r_same = try testHttpRequest(io, &listener, &state, &addr, a, same_clear);
    try std.testing.expect(std.mem.startsWith(u8, r_same, "HTTP/1.1 200"));

    // A POST without an Origin header (curl, CLI) passes.
    const plain_clear = try std.fmt.allocPrint(a, "POST /v1/history/clear HTTP/1.1\r\nHost: {s}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{host});
    const r_plain = try testHttpRequest(io, &listener, &state, &addr, a, plain_clear);
    try std.testing.expect(std.mem.startsWith(u8, r_plain, "HTTP/1.1 200"));

    // The configured GX_CORS_ORIGIN value is allowed.
    cors_origin = "https://app.example";
    const cors_clear = try std.fmt.allocPrint(a, "POST /v1/history/clear HTTP/1.1\r\nHost: {s}\r\nOrigin: https://app.example\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", .{host});
    const r_cors = try testHttpRequest(io, &listener, &state, &addr, a, cors_clear);
    try std.testing.expect(std.mem.startsWith(u8, r_cors, "HTTP/1.1 200"));
    cors_origin = null;

    // ---- 3. X-GX-UI header keeps API calls out of web chat history ----
    const chat_body = "{\"model\":\"gx_ai-local\",\"messages\":[{\"role\":\"user\",\"content\":\"Why is the sky blue?\"}]}";

    // No X-GX-UI header: a normal API call. Answer works, history stays empty.
    const api_chat = try std.fmt.allocPrint(
        a,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ host, chat_body.len, chat_body },
    );
    const r_api = try testHttpRequest(io, &listener, &state, &addr, a, api_chat);
    try std.testing.expect(std.mem.startsWith(u8, r_api, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, r_api, "Air scatters blue light more than red light.") != null);
    const hist0 = try testGetHistoryBody(io, &listener, &state, &addr, a, host);
    var j0 = try std.json.parseFromSlice(std.json.Value, a, hist0, .{});
    defer j0.deinit();
    try std.testing.expectEqual(@as(usize, 0), j0.value.object.get("messages").?.array.items.len);

    // ---- 3b. Cached JSON must not leak a custom request model ----
    const custom_gravity_body = "{\"model\":\"custom-leak-model\",\"messages\":[{\"role\":\"user\",\"content\":\"What is gravity?\"}]}";
    const custom_gravity_chat = try std.fmt.allocPrint(
        a,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ host, custom_gravity_body.len, custom_gravity_body },
    );
    const r_custom_gravity = try testHttpRequest(io, &listener, &state, &addr, a, custom_gravity_chat);
    try std.testing.expect(std.mem.startsWith(u8, r_custom_gravity, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, r_custom_gravity, "\"model\":\"custom-leak-model\"") != null);

    const default_gravity_body = "{\"model\":\"gx_ai-local\",\"messages\":[{\"role\":\"user\",\"content\":\"What is gravity?\"}]}";
    const default_gravity_chat = try std.fmt.allocPrint(
        a,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ host, default_gravity_body.len, default_gravity_body },
    );
    const r_default_gravity = try testHttpRequest(io, &listener, &state, &addr, a, default_gravity_chat);
    try std.testing.expect(std.mem.startsWith(u8, r_default_gravity, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, r_default_gravity, "\"model\":\"gx_ai-local\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_default_gravity, "custom-leak-model") == null);

    // A cached default-model answer must not be served to a custom-model request.
    const custom_sky_body = "{\"model\":\"custom-leak-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Why is the sky blue?\"}]}";
    const custom_sky_chat = try std.fmt.allocPrint(
        a,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ host, custom_sky_body.len, custom_sky_body },
    );
    const r_custom_sky = try testHttpRequest(io, &listener, &state, &addr, a, custom_sky_chat);
    try std.testing.expect(std.mem.startsWith(u8, r_custom_sky, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, r_custom_sky, "\"model\":\"custom-leak-model\"") != null);

    // With X-GX-UI: 1 the web chat page call is saved to history.
    const ui_chat = try std.fmt.allocPrint(
        a,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {s}\r\nX-GX-UI: 1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ host, chat_body.len, chat_body },
    );
    const r_ui = try testHttpRequest(io, &listener, &state, &addr, a, ui_chat);
    try std.testing.expect(std.mem.startsWith(u8, r_ui, "HTTP/1.1 200"));
    const hist1 = try testGetHistoryBody(io, &listener, &state, &addr, a, host);
    var j1 = try std.json.parseFromSlice(std.json.Value, a, hist1, .{});
    defer j1.deinit();
    const msgs1 = j1.value.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), msgs1.len);
    try std.testing.expectEqualStrings("user", msgs1[0].object.get("role").?.string);
    try std.testing.expectEqualStrings("Why is the sky blue?", msgs1[0].object.get("content").?.string);
    try std.testing.expectEqualStrings("assistant", msgs1[1].object.get("role").?.string);
    try std.testing.expectEqualStrings("Air scatters blue light more than red light.", msgs1[1].object.get("content").?.string);

    // Header name is case-insensitive; another UI call adds two more messages.
    const ui_chat_lower = try std.fmt.allocPrint(
        a,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {s}\r\nx-gx-ui: 1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ host, chat_body.len, chat_body },
    );
    const r_ui_lower = try testHttpRequest(io, &listener, &state, &addr, a, ui_chat_lower);
    try std.testing.expect(std.mem.startsWith(u8, r_ui_lower, "HTTP/1.1 200"));
    const hist2 = try testGetHistoryBody(io, &listener, &state, &addr, a, host);
    var j2 = try std.json.parseFromSlice(std.json.Value, a, hist2, .{});
    defer j2.deinit();
    try std.testing.expectEqual(@as(usize, 4), j2.value.object.get("messages").?.array.items.len);

    const server_log = try std.Io.Dir.cwd().readFileAlloc(io, server_log_path, a, .limited(64 * 1024));
    try std.testing.expect(std.mem.indexOf(u8, server_log, "GET /health 200 ") != null);
    try std.testing.expect(std.mem.indexOf(u8, server_log, "GET /v1/models 401 ") != null);
    try std.testing.expect(std.mem.indexOf(u8, server_log, "POST /v1/history/clear 403 ") != null);
    try std.testing.expect(std.mem.indexOf(u8, server_log, "POST /v1/chat/completions 200 ") != null);
    try std.testing.expect(std.mem.indexOf(u8, server_log, "ms\n") != null);
}

test "metrics endpoint reports request counts and hides unknown paths" {
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const hist_path = try std.fmt.allocPrint(a, "{s}/chat.json", .{dir_buf[0..dir_len]});

    const test_facts = [_]qa.Fact{
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass toward each other." },
    };
    var answerer = try Answerer.init(a, &test_facts);
    const state = ServerState{ .answerer = &answerer, .history_path = hist_path, .model_name = model_name, .top_k = 3 };

    const old_token = api_token;
    const old_cors = cors_origin;
    defer {
        api_token = old_token;
        cors_origin = old_cors;
        resetMetricsForTest(io);
    }
    api_token = null;
    cors_origin = null;
    resetMetricsForTest(io);

    const localhost = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var listener = try localhost.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    const port = listener.socket.address.getPort();
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
    const host = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port});

    const health_req = try std.fmt.allocPrint(a, "GET /health HTTP/1.1\r\nHost: {s}\r\nConnection: close\r\n\r\n", .{host});
    const health_resp = try testHttpRequest(io, &listener, &state, &addr, a, health_req);
    try std.testing.expect(std.mem.startsWith(u8, health_resp, "HTTP/1.1 200"));

    // An unknown path must be grouped as "other" and must not appear in the output.
    const missing_req = try std.fmt.allocPrint(a, "GET /secret-token-value?key=hidden HTTP/1.1\r\nHost: {s}\r\nConnection: close\r\n\r\n", .{host});
    const missing_resp = try testHttpRequest(io, &listener, &state, &addr, a, missing_req);
    try std.testing.expect(std.mem.startsWith(u8, missing_resp, "HTTP/1.1 404"));

    const metrics_req = try std.fmt.allocPrint(a, "GET /metrics HTTP/1.1\r\nHost: {s}\r\nConnection: close\r\n\r\n", .{host});
    const metrics_resp = try testHttpRequest(io, &listener, &state, &addr, a, metrics_req);
    try std.testing.expect(std.mem.startsWith(u8, metrics_resp, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, metrics_resp, "text/plain") != null);
    const sep = std.mem.indexOf(u8, metrics_resp, "\r\n\r\n") orelse return error.TestUnexpectedResult;
    const body = metrics_resp[sep + 4 ..];
    try std.testing.expect(std.mem.startsWith(u8, body, "gx_ai_requests_total 2\n"));
    try std.testing.expect(std.mem.indexOf(u8, body, "gx_ai_request_latency_ms_total ") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "gx_ai_requests_by_status{status=\"200\"} 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "gx_ai_requests_by_status{status=\"404\"} 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "gx_ai_requests_by_path{path=\"/health\"} 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "gx_ai_requests_by_path{path=\"other\"} 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "gx_ai_requests_by_path_status{path=\"/health\",status=\"200\"} 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "gx_ai_requests_by_path_status{path=\"other\",status=\"404\"} 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "gx_ai_request_latency_ms_total_by_path{path=\"/health\"} ") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "secret-token-value") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "hidden") == null);

    // The first /metrics response is counted before the next one.
    const metrics_resp2 = try testHttpRequest(io, &listener, &state, &addr, a, metrics_req);
    const sep2 = std.mem.indexOf(u8, metrics_resp2, "\r\n\r\n") orelse return error.TestUnexpectedResult;
    const body2 = metrics_resp2[sep2 + 4 ..];
    try std.testing.expect(std.mem.startsWith(u8, body2, "gx_ai_requests_total 3\n"));
    try std.testing.expect(std.mem.indexOf(u8, body2, "gx_ai_requests_by_status{status=\"200\"} 2\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body2, "gx_ai_requests_by_path{path=\"/metrics\"} 1\n") != null);
}

test "loopback peer check accepts localhost only" {
    try std.testing.expect(isLoopbackAddress(try std.Io.net.IpAddress.parse("127.0.0.1", 0)));
    try std.testing.expect(isLoopbackAddress(try std.Io.net.IpAddress.parse("127.10.20.30", 0)));
    try std.testing.expect(isLoopbackAddress(try std.Io.net.IpAddress.parse("::1", 0)));
    try std.testing.expect(!isLoopbackAddress(try std.Io.net.IpAddress.parse("192.168.1.2", 0)));
    try std.testing.expect(!isLoopbackAddress(try std.Io.net.IpAddress.parse("8.8.8.8", 0)));
    try std.testing.expect(!isLoopbackAddress(try std.Io.net.IpAddress.parse("2001:db8::1", 0)));
}

test "rephrase prompt asks for a short answer from the QA fact" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const fact = qa.Fact{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light." };
    const prompt = try buildRephrasePrompt(allocator, io, null, "Why is the sky blue?", fact, false);
    defer allocator.free(prompt);

    try std.testing.expect(std.mem.indexOf(u8, prompt, "short, direct answer") != null);
    try std.testing.expect(std.mem.indexOf(u8, prompt, "Use only the fact below.") != null);
    try std.testing.expect(std.mem.indexOf(u8, prompt, "Do not add headings") != null);
    try std.testing.expect(std.mem.indexOf(u8, prompt, "Question: Why is the sky blue?\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, prompt, "Fact:\nQ: Why is the sky blue\nA: Air scatters blue light more than red light.\n\nShort answer:") != null);
    try std.testing.expect(std.mem.endsWith(u8, prompt, "\nShort answer:"));
    try std.testing.expect(std.mem.indexOf(u8, prompt, "Known facts:") == null);
}

test "rephrase check requires shared key words and no new numbers" {
    const sky = qa.Fact{
        .q = "Why is the sky blue",
        .a = "The sky looks blue because air scatters sunlight. Blue light scatters more than red light, so blue spreads across the sky.",
    };
    // A grounded rewrite shares key words and keeps the numbers.
    try std.testing.expect(rephraseGrounded("Air scatters blue light, so the sky looks blue.", sky));
    // Unrelated text fails.
    try std.testing.expect(!rephraseGrounded("The moon is made of rock and dust.", sky));
    // Empty or blank text fails.
    try std.testing.expect(!rephraseGrounded("", sky));
    try std.testing.expect(!rephraseGrounded("  \n\t ", sky));
    // A new number fails, even with shared key words.
    try std.testing.expect(!rephraseGrounded("Air scatters blue light 7 times more than red light in the sky.", sky));

    const freeze = qa.Fact{
        .q = "At what temperature does water freeze",
        .a = "Water freezes at 0°C (32°F) under normal conditions.",
    };
    try std.testing.expect(rephraseGrounded("Water freezes at 0°C (32°F).", freeze));
    try std.testing.expect(!rephraseGrounded("Water freezes at 5°C.", freeze));

    const gravity = qa.Fact{ .q = "What is gravity", .a = "Gravity is a force that pulls objects with mass toward each other." };
    try std.testing.expect(rephraseGrounded("Gravity pulls objects toward each other.", gravity));
    // Only one shared key word is not enough when the fact has more.
    try std.testing.expect(!rephraseGrounded("Gravity is the answer.", gravity));
}

test "combined gx_bundle LM keeps backing sections alive" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const lm_mod = @import("lm.zig");
    var prng = std.Random.DefaultPrng.init(123);
    const cfg = lm_mod.Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const path = try std.fmt.allocPrint(allocator, "{s}/mixed-bundle.model", .{dir_buf[0..dir_len]});
    defer allocator.free(path);
    try lm_bundle.saveMixed(allocator, io, path, &model, null);

    const lm_bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(16 * 1024 * 1024));
    var sections = gx_bundle.Sections{ .lm = lm_bytes };
    var transferred = false;
    defer if (!transferred) sections.deinit(allocator);

    var backend = try loadLmBackendFromBundleSections(allocator, &sections);
    transferred = true;
    defer backend.deinit(allocator);
    try std.testing.expect(backend.bundle_sections != null);
    try std.testing.expectEqual(lm_bytes.len, backend.bundle_sections.?.lm.len);

    // Zero-copy packed weights point into the retained LM section.
    const tokens = [_]u16{ 1, 2, 3 };
    const logits = try backend.model.nextLogits(allocator, &tokens);
    defer allocator.free(logits);
    try std.testing.expectEqual(cfg.vocab_size, logits.len);
    for (logits) |v| try std.testing.expect(std.math.isFinite(v));
}

test "hybrid server rephrases QA answers with the LM and keeps the exact fallback" {
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const hist_path = try std.fmt.allocPrint(a, "{s}/chat.json", .{dir_buf[0..dir_len]});

    const test_facts = [_]qa.Fact{
        .{ .q = "What is the moon made of", .a = "The moon is mostly rock and dust." },
    };
    var answerer = try Answerer.init(a, &test_facts);

    // Tiny byte-level LM. Its text is random, so the check is that the LM path
    // runs for a QA match and that the exact QA answer stays usable.
    var prng = std.Random.DefaultPrng.init(7);
    const lm_cfg = @import("lm.zig").Config{
        .vocab_size = ByteTokenizer.vocab_size,
        .context_len = 16,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var lm_backend = LmBackend{ .model = try LanguageModel.init(a, lm_cfg, prng.random()) };
    defer lm_backend.deinit(a);

    const hybrid_state = ServerState{ .answerer = &answerer, .lm = &lm_backend, .history_path = hist_path, .model_name = model_name, .top_k = 3 };
    const qa_only_state = ServerState{ .answerer = &answerer, .history_path = hist_path, .model_name = model_name, .top_k = 3 };

    const old_token = api_token;
    defer api_token = old_token;
    api_token = null;
    const old_rephrase = qa_rephrase;
    defer qa_rephrase = old_rephrase;
    qa_rephrase = true;

    const localhost = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var listener = try localhost.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    const port = listener.socket.address.getPort();
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
    const host = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port});

    const body = "{\"messages\":[{\"role\":\"user\",\"content\":\"What is the moon made of?\"}]}";
    const req = try std.fmt.allocPrint(
        a,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ host, body.len, body },
    );

    // With an LM loaded, the QA match goes to the LM as grounded context. The
    // tiny random LM usually fails the grounding check, so the exact QA answer
    // comes back. If a reply passes, it must be grounded in the fact.
    const r_lm = try testHttpRequest(io, &listener, &hybrid_state, &addr, a, req);
    try std.testing.expect(std.mem.startsWith(u8, r_lm, "HTTP/1.1 200"));
    const lm_body = r_lm[(std.mem.indexOf(u8, r_lm, "\r\n\r\n") orelse return error.TestUnexpectedResult) + 4 ..];
    var j_lm = try std.json.parseFromSlice(std.json.Value, a, lm_body, .{});
    defer j_lm.deinit();
    const lm_model = j_lm.value.object.get("model").?.string;
    const lm_content = j_lm.value.object.get("choices").?.array.items[0].object.get("message").?.object.get("content").?.string;
    if (std.mem.eql(u8, lm_model, "gx_ai-lm")) {
        try std.testing.expect(rephraseGrounded(lm_content, test_facts[0]));
    } else {
        try std.testing.expectEqualStrings("gx_ai-local", lm_model);
        try std.testing.expectEqualStrings("The moon is mostly rock and dust.", lm_content);
    }

    // With rephrasing off, the exact QA answer comes back even with the LM loaded.
    qa_rephrase = false;
    const r_off = try testHttpRequest(io, &listener, &hybrid_state, &addr, a, req);
    try std.testing.expect(std.mem.startsWith(u8, r_off, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, r_off, "The moon is mostly rock and dust.") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_off, "\"model\":\"gx_ai-local\"") != null);
    qa_rephrase = true;

    // Without the LM, the exact QA answer is the fast path (and was not hidden
    // by a cached rephrased reply).
    const r_qa = try testHttpRequest(io, &listener, &qa_only_state, &addr, a, req);
    try std.testing.expect(std.mem.startsWith(u8, r_qa, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, r_qa, "The moon is mostly rock and dust.") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_qa, "\"model\":\"gx_ai-local\"") != null);
}

test "web chat settings sends the saved token and clears it when removed" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    const page_path = try std.fs.path.join(a, &.{ dir, "chat_page.html" });
    defer a.free(page_path);
    const js_path = try std.fs.path.join(a, &.{ dir, "web_settings_test.js" });
    defer a.free(js_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = page_path, .data = chat_page });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = js_path, .data = @embedFile("web_settings_test.js") });

    // The harness runs the real page script with a fake DOM and a stub fetch
    // that applies the server's bearer token rule. It needs node or bun.
    const runners = [_][]const u8{ "node", "bun" };
    var ran = false;
    var last_err: []const u8 = "unknown";
    for (runners) |runner| {
        const result = std.process.run(a, io, .{ .argv = &.{ runner, js_path, page_path } }) catch |err| {
            last_err = @errorName(err);
            continue;
        };
        defer a.free(result.stdout);
        defer a.free(result.stderr);
        ran = true;
        switch (result.term) {
            .exited => |code| {
                if (code == 0) return;
                log.print("{s} failed (exit {d})\nstdout:\n{s}\nstderr:\n{s}\n", .{ runner, code, result.stdout, result.stderr });
                return error.TestUnexpectedResult;
            },
            else => {
                log.print("{s} did not exit normally\nstderr:\n{s}\n", .{ runner, result.stderr });
                return error.TestUnexpectedResult;
            },
        }
    }
    if (!ran) {
        log.print("Skipping web settings test: node and bun are not available ({s})\n", .{last_err});
        return error.SkipZigTest;
    }
}

test "web chat image and SVG rendering is safe" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    // Put the render harness right after the page script.
    const body_end = std.mem.lastIndexOf(u8, chat_page, "</body>") orelse return error.TestUnexpectedResult;
    const html = try std.mem.concat(a, u8, &.{
        chat_page[0..body_end],
        "<script>\n",
        @embedFile("web_render_test.js"),
        "\n</script>\n",
        chat_page[body_end..],
    });
    defer a.free(html);

    const page_path = try std.fs.path.join(a, &.{ dir, "render_test.html" });
    defer a.free(page_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = page_path, .data = html });

    const profile_path = try std.fs.path.join(a, &.{ dir, "profile" });
    defer a.free(profile_path);
    try std.Io.Dir.cwd().createDirPath(io, profile_path);
    const profile_arg = try std.fmt.allocPrint(a, "--user-data-dir={s}", .{profile_path});
    defer a.free(profile_arg);

    var url = std.ArrayList(u8).empty;
    defer url.deinit(a);
    try url.appendSlice(a, "file://");
    for (page_path) |ch| {
        if (ch == ' ') try url.appendSlice(a, "%20") else try url.append(a, ch);
    }

    // The harness runs the real page script in a headless Chromium browser
    // and sets the page title to PASS or FAIL. Skip when no browser is found.
    const browsers = [_][]const u8{ "chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "microsoft-edge" };
    var last_err: []const u8 = "unknown";
    for (browsers) |browser| {
        const result = std.process.run(a, io, .{ .argv = &.{
            browser,                           "--headless=new",             "--disable-gpu",
            "--no-first-run",                  "--no-default-browser-check", "--disable-extensions",
            "--disable-background-networking", "--disable-sync",             profile_arg,
            "--virtual-time-budget=2000",      "--dump-dom",                 url.items,
        } }) catch |err| {
            last_err = @errorName(err);
            continue;
        };
        defer a.free(result.stdout);
        defer a.free(result.stderr);
        switch (result.term) {
            .exited => |code| {
                if (code != 0) {
                    log.print("{s} exited with code {d}\nstderr:\n{s}\n", .{ browser, code, result.stderr });
                    return error.TestUnexpectedResult;
                }
                if (std.mem.indexOf(u8, result.stdout, "GX_RENDER_PASS") != null) return;
                log.print("web render test failed in {s}\nstdout:\n{s}\nstderr:\n{s}\n", .{ browser, result.stdout, result.stderr });
                return error.TestUnexpectedResult;
            },
            else => {
                log.print("{s} did not exit normally\nstderr:\n{s}\n", .{ browser, result.stderr });
                return error.TestUnexpectedResult;
            },
        }
    }
    log.print("Skipping web render test: no Chromium browser found ({s})\n", .{last_err});
    return error.SkipZigTest;
}

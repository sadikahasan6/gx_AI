//! Small HTTP server for the local helper, like `llama-server` from llama.cpp.
//!
//! Endpoints:
//!   GET  /                      Small web chat page
//!   GET  /health                {"status":"ok"}
//!   GET  /v1/models             OpenAI-compatible model list
//!   POST /v1/chat/completions   OpenAI-compatible chat answer (no streaming)
//!
//! Usage:
//!   gx_ai serve [--model <path>] [--host 127.0.0.1] [--port 8080]
//!   zig build serve -- --port 8080
//!   zig build train -- --out gx_ai-local.model

const std = @import("std");
const qa = @import("qa.zig");
const ByteTokenizer = @import("tokenizer.zig").ByteTokenizer;
const BpeTokenizer = @import("bpe.zig").BpeTokenizer;
const LanguageModel = @import("lm.zig").LanguageModel;
const lm_bundle = @import("lm_bundle.zig");
const train = @import("train.zig");
const default_facts = @import("facts.zig").facts;

pub const default_host = "127.0.0.1";
pub const default_port: u16 = 8080;
pub const model_name = "gx_ai-local";
pub const default_model_path = "asset/gx_ai-local.model";
pub const fallback_answer = "I don't have a reliable answer for that in my local knowledge yet. Ask a basic science or general question.";

const LmBackend = struct {
    model: LanguageModel,
    bpe: ?BpeTokenizer = null,

    fn deinit(self: *LmBackend) void {
        self.model.deinit();
        if (self.bpe) |*b| b.deinit();
    }

    fn generate(self: *LmBackend, allocator: std.mem.Allocator, prompt: []const u8) ![]u8 {
        var prng = std.Random.DefaultPrng.init(42);
        const rng = prng.random();
        const prompt_tokens = if (self.bpe) |*t|
            try t.encode(allocator, prompt)
        else
            try ByteTokenizer.encode(allocator, prompt);
        defer allocator.free(prompt_tokens);
        const out_tokens = try self.model.generate(allocator, prompt_tokens, 80, 0.8, rng);
        defer allocator.free(out_tokens);
        if (self.bpe) |*t| return try t.decode(allocator, out_tokens);
        return try ByteTokenizer.decode(allocator, out_tokens);
    }
};

const ServerState = struct {
    answerer: *const Answerer,
    lm: ?*LmBackend = null,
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

    /// Return a confident local answer, or null when unsure.
    pub fn tryAnswer(self: *const Answerer, allocator: std.mem.Allocator, question: []const u8) !?[]const u8 {
        const result = try self.model.predict(allocator, question);
        if (result.confidence < qa.min_confidence or !qa.hasKnownWord(self.facts, question)) {
            return null;
        }
        return self.facts[result.class].a;
    }
};

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    const env = loadEnv(allocator, io, ".env");

    var host: []const u8 = envGet(env, "GX_HOST") orelse default_host;
    var port: u16 = if (envGet(env, "GX_PORT")) |p| (std.fmt.parseInt(u16, p, 10) catch default_port) else default_port;
    var model_path: ?[]const u8 = envGet(env, "GX_MODEL_PATH");
    var data_path: ?[]const u8 = envGet(env, "GX_DATA_DIR");
    var lm_model_path: ?[]const u8 = envGet(env, "GX_LM_MODEL");
    var lm_tok_path: ?[]const u8 = envGet(env, "GX_LM_TOK");
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) { std.debug.print("Missing value for --port.\n", .{}); return error.MissingValue; }
            port = std.fmt.parseInt(u16, args[i], 10) catch {
                std.debug.print("Invalid port: {s}\n", .{args[i]});
                return error.InvalidPort;
            };
        } else if (std.mem.eql(u8, arg, "--host")) {
            i += 1;
            if (i >= args.len) { std.debug.print("Missing value for --host.\n", .{}); return error.MissingValue; }
            host = args[i];
        } else if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) { std.debug.print("Missing value for --model.\n", .{}); return error.MissingValue; }
            model_path = args[i];
        } else if (std.mem.eql(u8, arg, "--data")) {
            i += 1;
            if (i >= args.len) { std.debug.print("Missing value for --data.\n", .{}); return error.MissingValue; }
            data_path = args[i];
        } else if (std.mem.eql(u8, arg, "--lm-model")) {
            i += 1;
            if (i >= args.len) { std.debug.print("Missing value for --lm-model.\n", .{}); return error.MissingValue; }
            lm_model_path = args[i];
        } else if (std.mem.eql(u8, arg, "--lm-tok")) {
            i += 1;
            if (i >= args.len) { std.debug.print("Missing value for --lm-tok.\n", .{}); return error.MissingValue; }
            lm_tok_path = args[i];
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            printUsage();
            return error.UnknownArgument;
        }
    }

    // Load facts from external data if provided/found, else use built-in facts.
    var facts_list = std.ArrayList(qa.Fact).empty;
    defer facts_list.deinit(allocator);
    var using_external = false;
    if (data_path) |p| {
        try train.loadPath(allocator, io, p, &facts_list);
        using_external = facts_list.items.len > 0;
    } else {
        std.Io.Dir.cwd().access(io, "data", .{}) catch {};
        if (std.Io.Dir.cwd().openDir(io, "data", .{ .iterate = true })) |d| {
            var dd = d;
            dd.close(io);
            train.loadPath(allocator, io, "data", &facts_list) catch {};
            using_external = facts_list.items.len > 0;
        } else |_| {}
    }
    const facts: []const qa.Fact = if (using_external) facts_list.items else &default_facts;
    if (using_external) std.debug.print("Loaded {d} facts from {s}.\n", .{ facts.len, data_path orelse "data" });

    var answerer: Answerer = undefined;
    const selected_model_path = model_path orelse default_model_path;
    if (qa.loadBundle(allocator, io, selected_model_path)) |bundle| {
        var b = bundle;
        const facts_from_model = b.facts.len > 0;
        const use_facts: []const qa.Fact = if (facts_from_model) b.facts else facts;
        if (b.model.class_count != use_facts.len) {
            std.debug.print(
                "Model file '{s}' has {d} classes, but facts have {d}. Retrain with: gx_ai train --data {s} --out {s}\n",
                .{ selected_model_path, b.model.class_count, use_facts.len, data_path orelse "data", selected_model_path },
            );
            b.deinit(allocator);
            return error.FactCountMismatch;
        }
        std.debug.print("Loaded model from {s} ({d} facts, {s}).\n", .{ selected_model_path, b.model.class_count, if (facts_from_model) "self-contained" else "external facts" });
        answerer = Answerer.fromModel(b.model, use_facts);
    } else |err| {
        if (model_path != null) {
            std.debug.print("Could not load model file '{s}': {s}\n", .{ selected_model_path, @errorName(err) });
            return err;
        }
        std.debug.print("No model file found at {s}; training in memory on {d} facts...\n", .{ selected_model_path, facts.len });
        var model = try qa.Model.init(allocator, facts.len);
        try model.train(allocator, facts);
        answerer = Answerer.fromModel(model, facts);
    }

    var lm_backend: ?LmBackend = null;
    if (lm_model_path) |lmp| {
        if (lm_bundle.load(allocator, io, lmp)) |bundle| {
            var b = bundle;
            if (lm_tok_path) |tp| {
                // explicit tok overrides bundle tok
                if (b.tok) |*t| t.deinit();
                b.tok = BpeTokenizer.load(allocator, io, tp) catch |err| {
                    std.debug.print("Could not load LM tokenizer '{s}': {s}\n", .{ tp, @errorName(err) });
                    b.model.deinit();
                    return err;
                };
            }
            std.debug.print("Loaded LM bundle from {s} ({d} params). Hybrid mode enabled.\n", .{ lmp, b.model.parameterCount() });
            lm_backend = .{ .model = b.model, .bpe = b.tok };
        } else |_| {
            var lm_model = LanguageModel.load(allocator, io, lmp) catch |err| {
                std.debug.print("Could not load LM model '{s}': {s}\n", .{ lmp, @errorName(err) });
                return err;
            };
            var bpe_tok: ?BpeTokenizer = null;
            if (lm_tok_path) |tp| {
                bpe_tok = BpeTokenizer.load(allocator, io, tp) catch |err| {
                    std.debug.print("Could not load LM tokenizer '{s}': {s}\n", .{ tp, @errorName(err) });
                    lm_model.deinit();
                    return err;
                };
                std.debug.print("Loaded LM tokenizer from {s} (vocab {d}).\n", .{ tp, bpe_tok.?.vocabSize() });
            }
            std.debug.print("Loaded LM model from {s} ({d} params). Hybrid mode enabled.\n", .{ lmp, lm_model.parameterCount() });
            lm_backend = .{ .model = lm_model, .bpe = bpe_tok };
        }
    }
    defer if (lm_backend) |*lm| lm.deinit();

    const state = ServerState{ .answerer = &answerer, .lm = if (lm_backend) |*lm| lm else null };

    var address = std.Io.net.IpAddress.parse(host, port) catch |err| {
        std.debug.print("Invalid host address '{s}': {s}\n", .{ host, @errorName(err) });
        return err;
    };
    var listener = try address.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    std.debug.print("gx_ai server listening on http://{s}:{d}\n", .{ host, port });
    std.debug.print("Endpoints: GET /, GET /health, GET /v1/models, POST /v1/chat/completions\n", .{});
    std.debug.print("Press Ctrl+C to stop.\n", .{});

    while (true) {
        const stream = listener.accept(io) catch |err| {
            std.debug.print("Accept failed: {s}\n", .{@errorName(err)});
            continue;
        };
        handleConnection(io, stream, allocator, &state) catch |err| {
            std.debug.print("Request failed: {s}\n", .{@errorName(err)});
        };
        stream.close(io);
    }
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

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    handleRequest(io, &request, arena_state.allocator(), state) catch |err| {
        std.debug.print("Handler error: {s}\n", .{@errorName(err)});
    };
}

fn handleRequest(
    io: std.Io,
    request: *std.http.Server.Request,
    arena: std.mem.Allocator,
    state: *const ServerState,
) !void {
    const target = std.mem.sliceTo(request.head.target, '?');

    if (request.head.method == .OPTIONS) {
        try respond(request, .no_content, "text/plain", "", &.{
            .{ .name = "access-control-allow-methods", .value = "GET, POST, OPTIONS" },
            .{ .name = "access-control-allow-headers", .value = "content-type" },
        });
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/")) {
        try respond(request, .ok, "text/html; charset=utf-8", chat_page, &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/health")) {
        try respond(request, .ok, "application/json", "{\"status\":\"ok\"}", &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/v1/models")) {
        try respond(request, .ok, "application/json", models_json, &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/chat/completions")) {
        var body_buf: [4096]u8 = undefined;
        const body_reader = request.readerExpectContinue(&body_buf) catch {
            try sendError(request, arena, .bad_request, "Could not read request body.");
            return;
        };
        const body = body_reader.allocRemaining(arena, .limited(1024 * 1024)) catch {
            try sendError(request, arena, .payload_too_large, "Request body is too large.");
            return;
        };

        const chat = parseChatRequest(arena, body) catch {
            try sendError(request, arena, .bad_request, "Send JSON like {\"messages\":[{\"role\":\"user\",\"content\":\"...\"}]}.");
            return;
        };

        const started = std.Io.Clock.Timestamp.now(io, .awake);
        var answer: []const u8 = fallback_answer;
        var used_lm = false;
        if (try state.answerer.tryAnswer(arena, chat.question)) |qa_answer| {
            answer = qa_answer;
        } else if (state.lm) |lm| {
            answer = lm.generate(arena, chat.question) catch fallback_answer;
            used_lm = true;
        }
        const answer_ns = started.raw.untilNow(io, .awake).toNanoseconds();
        // This project uses a byte tokenizer: one byte is one token.
        const prompt_tokens = (try ByteTokenizer.encode(arena, chat.question)).len;
        const completion_tokens = (try ByteTokenizer.encode(arena, answer)).len;
        const model_label = if (used_lm) "gx_ai-lm" else chat.model;
        const json = try buildChatResponse(arena, model_label, answer, prompt_tokens, completion_tokens, answer_ns);
        try respond(request, .ok, "application/json", json, &.{});
        return;
    }

    try sendError(request, arena, .not_found, "Not found.");
}

fn respond(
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
    headers[count] = .{ .name = "access-control-allow-origin", .value = "*" };
    count += 1;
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
}

fn sendError(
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
    try respond(request, status, "application/json", out.written(), &.{});
}

const ChatRequest = struct {
    question: []const u8,
    model: []const u8,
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
    return .{ .question = question, .model = model };
}

pub fn buildChatResponse(
    arena: std.mem.Allocator,
    model: []const u8,
    answer: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    answer_ns: i96,
) ![]const u8 {
    const safe_ns: f64 = @floatFromInt(@max(answer_ns, 1));
    const answer_ms = safe_ns / 1_000_000.0;
    const tokens_per_second = @as(f64, @floatFromInt(completion_tokens)) / (safe_ns / 1_000_000_000.0);

    var out: std.Io.Writer.Allocating = .init(arena);
    const w = &out.writer;
    try w.writeAll("{\"id\":\"chatcmpl-local\",\"object\":\"chat.completion\",\"created\":0,\"model\":");
    try writeJsonString(w, model);
    try w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try writeJsonString(w, answer);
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

const Env = struct { keys: std.ArrayList([]const u8), vals: std.ArrayList([]const u8) };

fn loadEnv(allocator: std.mem.Allocator, io: std.Io, path: []const u8) Env {
    var env = Env{ .keys = .empty, .vals = .empty };
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024)) catch return env;
    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
        const key = std.mem.trim(u8, line[0..eq], " \t");
        const val = std.mem.trim(u8, line[eq + 1 ..], " \t");
        env.keys.append(allocator, key) catch {};
        env.vals.append(allocator, val) catch {};
    }
    return env;
}

fn envGet(env: Env, key: []const u8) ?[]const u8 {
    for (env.keys.items, 0..) |k, idx| {
        if (std.mem.eql(u8, k, key)) return env.vals.items[idx];
    }
    return null;
}

fn printUsage() void {
    std.debug.print(
        \\Usage:
        \\  gx_ai serve [--host 127.0.0.1] [--port 8080] [--model <path>] [--data <dir>]
        \\  gx_ai train [--data <dir>] [--out <model.model>]
        \\
        \\Options:
        \\  --model <path>      Trained QA model file (default: asset/gx_ai-local.model or .env GX_MODEL_PATH)
        \\  --data <path>       JSON facts file/dir (default: ./data or .env GX_DATA_DIR)
        \\  --lm-model <path>   Optional LM model for hybrid fallback (or .env GX_LM_MODEL)
        \\  --lm-tok <path>     Optional BPE tokenizer for LM (or .env GX_LM_TOK)
        \\  --host <ip>         Bind address (default: 127.0.0.1 or .env GX_HOST)
        \\  --port <port>       Port (default: 8080 or .env GX_PORT)
        \\
        \\Endpoints:
        \\  GET  /                      Web chat page
        \\  GET  /health                Health check
        \\  GET  /v1/models             OpenAI-compatible model list
        \\  POST /v1/chat/completions   OpenAI-compatible chat answers
        \\
        \\Examples:
        \\  gx_ai train --out asset/gx_ai-local.model
        \\  gx_ai serve --model asset/gx_ai-local.model --port 8080
        \\
    , .{});
}

const models_json =
    \\{"object":"list","data":[{"id":"gx_ai-local","object":"model","created":0,"owned_by":"gx_ai"}]}
;

const chat_page =
    \\<!doctype html>
    \\<html lang="en">
    \\<head>
    \\<meta charset="utf-8">
    \\<meta name="viewport" content="width=device-width, initial-scale=1">
    \\<title>gx_ai</title>
    \\<script>
    \\  (function(){try{var t=localStorage.getItem('gx_theme');var d=t?t==='dark':window.matchMedia('(prefers-color-scheme: dark)').matches;document.documentElement.classList.toggle('dark',d);}catch(e){}})();
    \\</script>
    \\<style>
    \\  :root {
    \\    --bg: #f7f8fa;
    \\    --panel: #ffffff;
    \\    --panel-2: #f3f5f8;
    \\    --text: #1f2937;
    \\    --muted: #6b7280;
    \\    --line: #e5e7eb;
    \\    --accent: #4d6bfe;
    \\    --accent-soft: #eef2ff;
    \\    --user: #4d6bfe;
    \\    --user-text: #ffffff;
    \\    --shadow: 0 1px 2px rgba(0,0,0,.04), 0 8px 24px rgba(0,0,0,.04);
    \\  }
    \\  html.dark {
    \\      --bg: #17181c;
    \\      --panel: #1e1f24;
    \\      --panel-2: #23242a;
    \\      --text: #ececec;
    \\      --muted: #9aa0a6;
    \\      --line: #2f3138;
    \\      --accent: #5b7cff;
    \\      --accent-soft: #252a3d;
    \\      --user: #4d6bfe;
    \\      --user-text: #ffffff;
    \\    --shadow: 0 1px 2px rgba(0,0,0,.2), 0 10px 28px rgba(0,0,0,.22);
    \\  }
    \\  * { box-sizing: border-box; }
    \\  html, body { height: 100%; }
    \\  body { margin: 0; font: 15px/1.65 Inter, ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
    \\  /* custom scrollbar */
    \\  ::-webkit-scrollbar { width: 10px; height: 10px; }
    \\  ::-webkit-scrollbar-track { background: transparent; }
    \\  ::-webkit-scrollbar-thumb { background: #c9ced8; border-radius: 999px; border: 2px solid transparent; background-clip: padding-box; }
    \\  ::-webkit-scrollbar-thumb:hover { background: #9aa3b2; border: 2px solid transparent; background-clip: padding-box; }
    \\  html.dark ::-webkit-scrollbar-thumb { background: #4a4f5a; border: 2px solid transparent; background-clip: padding-box; }
    \\  html.dark ::-webkit-scrollbar-thumb:hover { background: #6b7280; border: 2px solid transparent; background-clip: padding-box; }
    \\  * { scrollbar-width: thin; scrollbar-color: #9aa3b2 transparent; }
    \\
    \\  .app { min-height: 100vh; display: grid; grid-template-rows: auto 1fr auto; }
    \\  .topbar {
    \\    position: sticky; top: 0; z-index: 10;
    \\    backdrop-filter: blur(10px);
    \\    background: color-mix(in srgb, var(--bg) 84%, transparent);
    \\    border-bottom: 1px solid var(--line);
    \\  }
    \\  .topbar-inner {
    \\    max-width: 980px; margin: 0 auto; padding: 14px 20px;
    \\    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    \\  }
    \\  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 18px; letter-spacing: .2px; }
    \\  .logo {
    \\    width: 28px; height: 28px; border-radius: 8px; background: linear-gradient(135deg, #4d6bfe, #7c8cff);
    \\    display: grid; place-items: center; color: white; font-size: 14px; font-weight: 800;
    \\    box-shadow: 0 4px 12px rgba(77,107,254,.35);
    \\  }
    \\  .brand small { color: var(--muted); font-weight: 500; font-size: 12px; margin-left: 4px; }
    \\  .top-actions { display: flex; align-items: center; gap: 8px; }
    \\  .chip {
    \\    border: 1px solid var(--line); background: var(--panel); color: var(--muted);
    \\    padding: 7px 12px; border-radius: 999px; font-size: 12px; cursor: pointer;
    \\  }
    \\  .chip:hover { color: var(--text); border-color: #cfd5df; }
    \\
    \\  .chat-wrap { max-width: 980px; width: 100%; margin: 0 auto; padding: 24px 20px 0; display: flex; flex-direction: column; min-height: 0; }
    \\  #log { flex: 1; overflow-y: auto; padding: 10px 4px 24px; display: flex; flex-direction: column; gap: 22px; }
    \\  .msg { display: flex; gap: 14px; align-items: flex-start; }
    \\  .msg.user { justify-content: flex-end; }
    \\  .avatar {
    \\    width: 30px; height: 30px; border-radius: 8px; flex: 0 0 30px;
    \\    display: grid; place-items: center; font-size: 13px; font-weight: 700;
    \\  }
    \\  .avatar.bot { background: linear-gradient(135deg, #4d6bfe, #7c8cff); color: #fff; }
    \\  .avatar.user { background: #dbe2ea; color: #374151; }
    \\  html.dark .avatar.user { background: #3a3f4a; color: #e5e7eb; }
    \\  .bubble {
    \\    max-width: min(760px, calc(100% - 60px));
    \\    padding: 0;
    \\    white-space: pre-wrap;
    \\    word-wrap: break-word;
    \\  }
    \\  .msg.user .bubble {
    \\    background: var(--user); color: var(--user-text);
    \\    padding: 12px 16px; border-radius: 18px 18px 6px 18px;
    \\    box-shadow: var(--shadow);
    \\  }
    \\  .msg.bot .bubble {
    \\    background: transparent; color: var(--text);
    \\    padding: 4px 0;
    \\  }
    \\  .name { font-size: 13px; font-weight: 600; margin-bottom: 6px; color: var(--text); }
    \\  .msg.user .name { display: none; }
    \\  .content { font-size: 15px; }
    \\  .meta {
    \\    margin-top: 10px; font-size: 12px; color: var(--muted);
    \\    display: flex; gap: 10px; align-items: center; flex-wrap: wrap;
    \\  }
    \\  .meta .dot { width: 3px; height: 3px; border-radius: 50%; background: #b0b7c3; display: inline-block; }
    \\  .copy-msg {
    \\    border: 0; background: transparent; color: var(--muted); cursor: pointer; font: inherit; font-size: 12px;
    \\    padding: 0; display: inline-flex; align-items: center; gap: 4px;
    \\  }
    \\  .copy-msg:hover { color: var(--text); }
    \\
    \\  .welcome {
    \\    margin: 32px auto 10px; text-align: center; max-width: 640px; padding: 10px 0 20px;
    \\  }
    \\  .welcome .logo-lg {
    \\    width: 44px; height: 44px; border-radius: 14px; margin: 0 auto 16px;
    \\    background: linear-gradient(135deg, #4d6bfe, #7c8cff);
    \\    display: grid; place-items: center; color: white; font-size: 20px; font-weight: 800;
    \\    box-shadow: 0 8px 24px rgba(77,107,254,.28);
    \\  }
    \\  .welcome h1 { margin: 0; font-size: 28px; line-height: 1.2; letter-spacing: -.2px; }
    \\  .welcome p { margin: 10px 0 0; color: var(--muted); font-size: 15px; }
    \\  .suggestions { margin-top: 22px; display: flex; flex-wrap: wrap; gap: 10px; justify-content: center; }
    \\  .suggestion {
    \\    border: 1px solid var(--line); background: var(--panel); color: var(--text);
    \\    padding: 10px 14px; border-radius: 14px; font: inherit; font-size: 13px; cursor: pointer;
    \\  }
    \\  .suggestion:hover { border-color: #b9c7ff; background: var(--accent-soft); }
    \\
    \\  .composer-wrap {
    \\    position: sticky; bottom: 0;
    \\    padding: 10px 20px 24px;
    \\    background: linear-gradient(to top, var(--bg) 72%, color-mix(in srgb, var(--bg) 0%, transparent));
    \\  }
    \\  .composer {
    \\    max-width: 980px; margin: 0 auto;
    \\    background: var(--panel); border: 1px solid var(--line); border-radius: 24px;
    \\    box-shadow: var(--shadow); padding: 10px 12px 10px 16px;
    \\  }
    \\  .composer form { display: flex; gap: 10px; align-items: flex-end; }
    \\  #q {
    \\    flex: 1; min-width: 0; resize: none; border: 0; outline: none; background: transparent; color: var(--text);
    \\    font: inherit; line-height: 1.5; padding: 10px 0; max-height: 180px; min-height: 24px;
    \\  }
    \\  #q::placeholder { color: #9aa0a6; }
    \\  .send {
    \\    width: 38px; height: 38px; border: 0; border-radius: 12px; cursor: pointer;
    \\    background: var(--accent); color: #fff; display: grid; place-items: center; flex: 0 0 38px;
    \\    transition: transform .08s ease, opacity .15s ease, background .15s ease;
    \\  }
    \\  .send:hover { background: #3f5ee8; }
    \\  .send:active { transform: scale(.97); }
    \\  .send:disabled { opacity: .45; cursor: default; }
    \\  .composer-hint { max-width: 980px; margin: 10px auto 0; text-align: center; font-size: 12px; color: var(--muted); }
    \\  @media (max-width: 640px) {
    \\    .topbar-inner, .chat-wrap, .composer-wrap { padding-left: 14px; padding-right: 14px; }
    \\    .welcome h1 { font-size: 24px; }
    \\    .bubble { max-width: calc(100% - 44px); }
    \\  }
    \\</style>
    \\</head>
    \\<body>
    \\<div class="app">
    \\  <header class="topbar">
    \\    <div class="topbar-inner">
    \\      <div class="brand"><div class="logo">G</div>gx_ai <small>local</small></div>
    \\      <div class="top-actions">
    \\        <button class="chip" id="themeToggle" type="button" aria-label="Toggle theme">Dark mode</button>
    \\        <button class="chip" id="newChat" type="button">New chat</button>
    \\      </div>
    \\    </div>
    \\  </header>
    \\
    \\  <main class="chat-wrap">
    \\    <div id="log">
    \\      <div class="welcome" id="welcome">
    \\        <div class="logo-lg">G</div>
    \\        <h1>Hi, I'm gx_ai.</h1>
    \\        <p>How can I help you today?</p>
    \\        <div class="suggestions">
    \\          <button class="suggestion" type="button" data-q="What is gravity?">What is gravity?</button>
    \\          <button class="suggestion" type="button" data-q="What is energy?">What is energy?</button>
    \\          <button class="suggestion" type="button" data-q="Hello">Say hello</button>
    \\        </div>
    \\      </div>
    \\    </div>
    \\  </main>
    \\
    \\  <div class="composer-wrap">
    \\    <div class="composer">
    \\      <form id="form">
    \\        <textarea id="q" rows="1" placeholder="Message gx_ai" autofocus></textarea>
    \\        <button id="send" class="send" type="submit" aria-label="Send">
    \\          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 7-7 7 7"/><path d="M12 19V5"/></svg>
    \\        </button>
    \\      </form>
    \\    </div>
    \\    <div class="composer-hint">gx_ai can make mistakes. Check important info.</div>
    \\  </div>
    \\</div>
    \\
    \\<script>
    \\const log = document.getElementById('log');
    \\const form = document.getElementById('form');
    \\const input = document.getElementById('q');
    \\const send = document.getElementById('send');
    \\const welcome = document.getElementById('welcome');
    \\
    \\// theme
    \\const themeBtn = document.getElementById('themeToggle');
    \\function applyTheme(mode) {
    \\  document.documentElement.classList.toggle('dark', mode === 'dark');
    \\  themeBtn.textContent = mode === 'dark' ? 'Light mode' : 'Dark mode';
    \\}
    \\(function() {
    \\  const saved = localStorage.getItem('gx_theme');
    \\  const mode = saved || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
    \\  applyTheme(mode);
    \\})();
    \\themeBtn.addEventListener('click', () => {
    \\  const next = document.documentElement.classList.contains('dark') ? 'light' : 'dark';
    \\  localStorage.setItem('gx_theme', next);
    \\  applyTheme(next);
    \\});
    \\
    \\function esc(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
    \\
    \\function add(role, text, metaText) {
    \\  if (welcome) welcome.style.display = 'none';
    \\  const msg = document.createElement('div');
    \\  msg.className = 'msg ' + role;
    \\
    \\  if (role === 'bot') {
    \\    const av = document.createElement('div');
    \\    av.className = 'avatar bot';
    \\    av.textContent = 'G';
    \\    msg.appendChild(av);
    \\  }
    \\
    \\  const bubble = document.createElement('div');
    \\  bubble.className = 'bubble';
    \\
    \\  if (role === 'bot') {
    \\    const name = document.createElement('div');
    \\    name.className = 'name';
    \\    name.textContent = 'gx_ai';
    \\    bubble.appendChild(name);
    \\  }
    \\
    \\  const content = document.createElement('div');
    \\  content.className = 'content';
    \\  content.textContent = text;
    \\  bubble.appendChild(content);
    \\
    \\  if (role === 'bot') {
    \\    const meta = document.createElement('div');
    \\    meta.className = 'meta';
    \\    if (metaText) {
    \\      const span = document.createElement('span');
    \\      span.textContent = metaText;
    \\      meta.appendChild(span);
    \\    }
    \\    const copy = document.createElement('button');
    \\    copy.className = 'copy-msg';
    \\    copy.type = 'button';
    \\    copy.textContent = 'Copy';
    \\    copy.addEventListener('click', async () => {
    \\      try { await navigator.clipboard.writeText(text); copy.textContent = 'Copied'; setTimeout(()=>copy.textContent='Copy', 1200); }
    \\      catch(e) { copy.textContent = 'Failed'; setTimeout(()=>copy.textContent='Copy', 1200); }
    \\    });
    \\    if (metaText) {
    \\      const dot = document.createElement('span'); dot.className='dot'; meta.appendChild(dot);
    \\    }
    \\    meta.appendChild(copy);
    \\    bubble.appendChild(meta);
    \\  }
    \\
    \\  msg.appendChild(bubble);
    \\  log.appendChild(msg);
    \\  log.scrollTop = log.scrollHeight;
    \\  return { msg, content };
    \\}
    \\
    \\function autoGrow() {
    \\  input.style.height = 'auto';
    \\  input.style.height = Math.min(input.scrollHeight, 180) + 'px';
    \\}
    \\input.addEventListener('input', autoGrow);
    \\input.addEventListener('keydown', (e) => {
    \\  if (e.key === 'Enter' && !e.shiftKey) {
    \\    e.preventDefault();
    \\    if (form.requestSubmit) form.requestSubmit(); else form.dispatchEvent(new Event('submit', {cancelable:true, bubbles:true}));
    \\  }
    \\});
    \\
    \\function showWelcome() {
    \\  log.innerHTML = '';
    \\  const w = document.createElement('div');
    \\  w.className = 'welcome'; w.id = 'welcome';
    \\  w.innerHTML = '<div class="logo-lg">G</div><h1>Hi, I&apos;m gx_ai.</h1><p>How can I help you today?</p>'
    \\    + '<div class="suggestions">'
    \\    + '<button class="suggestion" type="button" data-q="What is gravity?">What is gravity?</button>'
    \\    + '<button class="suggestion" type="button" data-q="What is energy?">What is energy?</button>'
    \\    + '<button class="suggestion" type="button" data-q="Hello">Say hello</button>'
    \\    + '</div>';
    \\  log.appendChild(w);
    \\  wireSuggestions();
    \\}
    \\function wireSuggestions() {
    \\  log.querySelectorAll('.suggestion').forEach(btn => {
    \\    btn.addEventListener('click', () => {
    \\      input.value = btn.getAttribute('data-q') || btn.textContent;
    \\      form.requestSubmit ? form.requestSubmit() : form.dispatchEvent(new Event('submit', {cancelable:true, bubbles:true}));
    \\    });
    \\  });
    \\}
    \\wireSuggestions();
    \\document.getElementById('newChat').addEventListener('click', () => { showWelcome(); input.focus(); });
    \\
    \\form.addEventListener('submit', async (event) => {
    \\  event.preventDefault();
    \\  const question = input.value.trim();
    \\  if (!question) return;
    \\  input.value = '';
    \\  autoGrow();
    \\  add('user', question);
    \\  send.disabled = true;
    \\  const pending = add('bot', 'Thinking...');
    \\  try {
    \\    const res = await fetch('/v1/chat/completions', {
    \\      method: 'POST',
    \\      headers: { 'Content-Type': 'application/json' },
    \\      body: JSON.stringify({ model: 'gx_ai-local', messages: [{ role: 'user', content: question }] }),
    \\    });
    \\    const data = await res.json();
    \\    const text = data.choices?.[0]?.message?.content || data.error?.message || 'No answer.';
    \\    pending.content.textContent = text;
    \\    const meta = pending.msg.querySelector('.meta');
    \\    if (data.timings && meta) {
    \\      const info = data.usage.prompt_tokens + ' in · ' + data.usage.completion_tokens + ' out · '
    \\        + data.timings.answer_ms.toFixed(2) + ' ms · '
    \\        + data.timings.tokens_per_second.toLocaleString(undefined, { maximumFractionDigits: 1 }) + ' tok/s';
    \\      const span = document.createElement('span');
    \\      span.textContent = info;
    \\      meta.insertBefore(span, meta.firstChild);
    \\      const dot = document.createElement('span'); dot.className='dot';
    \\      meta.insertBefore(dot, meta.children[1] || null);
    \\    }
    \\  } catch (err) {
    \\    pending.content.textContent = 'Request failed: ' + err;
    \\  } finally {
    \\    send.disabled = false;
    \\    input.focus();
    \\  }
    \\});
    \\</script>
    \\</body>
    \\</html>
;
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

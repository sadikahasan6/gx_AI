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
const gx_bundle = @import("gx_bundle.zig");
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
    history_path: ?[]const u8 = null,
    model_name: []const u8 = "gx_ai-local",
    top_k: usize = 3,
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

    /// Return a confident local answer, or null when unsure.
    pub fn tryAnswer(self: *const Answerer, allocator: std.mem.Allocator, question: []const u8) !?[]const u8 {
        const result = try self.model.predict(allocator, question);
        if (result.confidence < qa.min_confidence or !qa.hasKnownWord(self.facts, question)) {
            return null;
        }
        return self.facts[result.class].a;
    }
};


pub fn runMerge(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    var qa_path: ?[]const u8 = null;
    var lm_path: ?[]const u8 = null;
    var tok_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--qa")) { i += 1; if (i >= args.len) return error.MissingValue; qa_path = args[i]; }
        else if (std.mem.eql(u8, a, "--lm")) { i += 1; if (i >= args.len) return error.MissingValue; lm_path = args[i]; }
        else if (std.mem.eql(u8, a, "--tok")) { i += 1; if (i >= args.len) return error.MissingValue; tok_path = args[i]; }
        else if (std.mem.eql(u8, a, "--out")) { i += 1; if (i >= args.len) return error.MissingValue; out_path = args[i]; }
        else { std.debug.print("Unknown merge arg: {s}\n", .{a}); return error.UnknownArgument; }
    }
    const out = out_path orelse {
        std.debug.print("Usage: gx_ai merge --qa qa.model --lm lm.model [--tok tok.json] --out combined.model\n", .{});
        return error.MissingValue;
    };
    try gx_bundle.save(allocator, io, out, qa_path, lm_path, tok_path);
    std.debug.print("Merged model saved to {s}\n", .{out});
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
    var model_display_name: []const u8 = envGet(env, "GX_MODEL_NAME") orelse model_name;
    var top_k: usize = if (envGet(env, "GX_TOP_K")) |v| (std.fmt.parseInt(usize, v, 10) catch 3) else 3;
    if (top_k == 0) top_k = 1;
    cors_origin = envGet(env, "GX_CORS_ORIGIN");
    api_token = envGet(env, "GX_API_TOKEN");
    if (api_token) |t| {
        if (t.len == 0) api_token = null;
    }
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
        } else if (std.mem.eql(u8, arg, "--history")) {
            i += 1;
            if (i >= args.len) { std.debug.print("Missing value for --history.\n", .{}); return error.MissingValue; }
            history_path = args[i];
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
    var lm_backend: ?LmBackend = null;
    const selected_model_path = model_path orelse default_model_path;
    var loaded_combined = false;

    if (gx_bundle.load(allocator, io, selected_model_path)) |bundle| {
        var b = bundle;
        defer b.deinit(allocator);
        loaded_combined = true;

        if (b.qa.len > 0) {
            const qa_tmp = try gx_bundle.writeTemp(allocator, io, selected_model_path, ".qa.tmp", b.qa);
            defer { std.Io.Dir.cwd().deleteFile(io, qa_tmp) catch {}; allocator.free(qa_tmp); }
            var qa_loaded = try qa.loadBundle(allocator, io, qa_tmp);
            const facts_from_model = qa_loaded.facts.len > 0;
            const use_facts: []const qa.Fact = if (facts_from_model) qa_loaded.facts else facts;
            if (qa_loaded.model.class_count != use_facts.len) {
                std.debug.print("Combined model '{s}' QA class mismatch ({d} vs {d}).\n", .{ selected_model_path, qa_loaded.model.class_count, use_facts.len });
                qa_loaded.deinit(allocator);
                return error.FactCountMismatch;
            }
            answerer = Answerer.fromModel(qa_loaded.model, use_facts);
            std.debug.print("Loaded combined model from {s} (QA facts: {d}).\n", .{ selected_model_path, qa_loaded.model.class_count });
        } else {
            std.debug.print("Combined model '{s}' has no QA section; training QA in memory on {d} facts...\n", .{ selected_model_path, facts.len });
            var model = try qa.Model.init(allocator, facts.len);
            try model.train(allocator, facts);
            answerer = Answerer.fromModel(model, facts);
        }

        if (b.lm.len > 0) {
            const lm_tmp = try gx_bundle.writeTemp(allocator, io, selected_model_path, ".lm.tmp", b.lm);
            defer { std.Io.Dir.cwd().deleteFile(io, lm_tmp) catch {}; allocator.free(lm_tmp); }
            var lm_model = try LanguageModel.load(allocator, io, lm_tmp);
            var bpe_tok: ?BpeTokenizer = null;
            if (b.tok.len > 0) {
                const tok_tmp = try gx_bundle.writeTemp(allocator, io, selected_model_path, ".tok.tmp", b.tok);
                defer { std.Io.Dir.cwd().deleteFile(io, tok_tmp) catch {}; allocator.free(tok_tmp); }
                bpe_tok = try BpeTokenizer.load(allocator, io, tok_tmp);
            }
            std.debug.print("Loaded LM from combined model ({d} params). Hybrid mode enabled.\n", .{lm_model.parameterCount()});
            lm_backend = .{ .model = lm_model, .bpe = bpe_tok };
        }
    } else |_| {}

    if (!loaded_combined) {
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
    }

    // explicit --lm-model overrides/adds LM (even if combined had one)
    if (lm_model_path) |lmp| {
        if (lm_backend) |*old_lm| old_lm.deinit();
        if (lm_bundle.load(allocator, io, lmp)) |bundle| {
            var b = bundle;
            if (lm_tok_path) |tp| {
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

    const resolved_history = history_path orelse "history/chat.json";
    ensureDir(io, historyDir(resolved_history));
    if (std.mem.eql(u8, model_display_name, model_name)) {
        if (model_path) |mp| {
            const base = std.fs.path.basename(mp);
            model_display_name = if (std.mem.endsWith(u8, base, ".model")) base[0 .. base.len - ".model".len] else base;
        }
    }
    const state = ServerState{ .answerer = &answerer, .lm = if (lm_backend) |*lm| lm else null, .history_path = resolved_history, .model_name = model_display_name, .top_k = top_k };
    std.debug.print("History: {s}\n", .{resolved_history});
    std.debug.print("Model name: {s}\n", .{model_display_name});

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

const ChatMsg = struct { role: []const u8, content: []const u8 };

fn historyDir(path: ?[]const u8) []const u8 {
    const p = path orelse "history/chat.json";
    // if path points to a .json file, use its parent dir
    if (std.mem.endsWith(u8, p, ".json")) return std.fs.path.dirname(p) orelse "history";
    return p;
}

fn ensureDir(io: std.Io, dir: []const u8) void {
    std.Io.Dir.cwd().createDirPath(io, dir) catch {};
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

fn readFileMaybe(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024)) catch null;
}

fn writeFile(io: std.Io, dir: []const u8, path: []const u8, bytes: []const u8) !void {
    ensureDir(io, dir);
    if (std.fs.path.dirname(path)) |d| ensureDir(io, d);
    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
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
    const ts = std.Io.Clock.Timestamp.now(io, .awake).raw.toNanoseconds();
    return std.fmt.allocPrint(allocator, "s{d}", .{ts});
}

fn loadHistoryById(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, id: []const u8) ![]ChatMsg {
    const sp = try sessionFileAlloc(allocator, dir, id);
    defer allocator.free(sp);
    const data = readFileMaybe(allocator, io, sp) orelse return try allocator.alloc(ChatMsg, 0);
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
        const max: usize = @min(text.len, 40);
        if (max == 0) break;
        return try allocator.dupe(u8, text[0..max]);
    }
    return try allocator.dupe(u8, "New chat");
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
        try w.writeAll("{\"id\":"); try writeJsonString(w, it.id);
        try w.writeAll(",\"title\":"); try writeJsonString(w, it.title);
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
        try w.writeAll("{\"id\":"); try writeJsonString(w, idv.string);
        try w.writeAll(",\"title\":"); try writeJsonString(w, tv.string);
        try w.writeByte('}');
    }
    try w.writeAll("]\n");
    const bytes = try out.toOwnedSlice();
    defer allocator.free(bytes);
    try writeFile(io, dir, ip, bytes);
}

fn appendHistory(state: *const ServerState, io: std.Io, user: []const u8, assistant: []const u8) void {
    const dir = historyDir(state.history_path);
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const id = currentSessionId(a, io, dir) catch return;
    const msgs = loadHistoryById(a, io, dir, id) catch return;
    var list: std.ArrayList(ChatMsg) = .empty;
    list.appendSlice(a, msgs) catch return;
    const was_empty = list.items.len == 0;
    list.append(a, .{ .role = "user", .content = user }) catch return;
    list.append(a, .{ .role = "assistant", .content = assistant }) catch return;
    const start_idx: usize = if (list.items.len > 200) list.items.len - 200 else 0;
    saveHistoryById(a, io, dir, id, list.items[start_idx..]) catch return;
    if (was_empty) {
        const title = if (user.len > 40) user[0..40] else user;
        upsertSessionIndex(a, io, dir, id, title) catch {};
    }
}

fn clearHistory(state: *const ServerState, io: std.Io) void {
    const dir = historyDir(state.history_path);
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const id = currentSessionId(a, io, dir) catch return;
    saveHistoryById(a, io, dir, id, &.{}) catch {};
}

fn buildLmPrompt(allocator: std.mem.Allocator, io: std.Io, history_path: ?[]const u8, question: []const u8, facts_context: []const u8) ![]const u8 {
    const dir = historyDir(history_path);
    const id = currentSessionId(allocator, io, dir) catch return question;
    const msgs = loadHistoryById(allocator, io, dir, id) catch return question;
    var out: std.ArrayList(u8) = .empty;
    if (facts_context.len > 0) {
        try out.appendSlice(allocator, "Known facts:\n");
        try out.appendSlice(allocator, facts_context);
        try out.appendSlice(allocator, "\n");
    }
    const start_idx: usize = if (msgs.len > 6) msgs.len - 6 else 0;
    for (msgs[start_idx..]) |m| {
        try out.appendSlice(allocator, if (std.mem.eql(u8, m.role, "user")) "User: " else "Assistant: ");
        try out.appendSlice(allocator, m.content);
        try out.appendSlice(allocator, "\n");
    }
    try out.appendSlice(allocator, "User: ");
    try out.appendSlice(allocator, question);
    try out.appendSlice(allocator, "\nAssistant:");
    return out.toOwnedSlice(allocator);
}

fn historyJson(allocator: std.mem.Allocator, io: std.Io, path: ?[]const u8) ![]const u8 {
    const dir = historyDir(path);
    const id = try currentSessionId(allocator, io, dir);
    const msgs = loadHistoryById(allocator, io, dir, id) catch return try allocator.dupe(u8, "{\"messages\":[]}");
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
    const dir = historyDir(path);
    const id = try currentSessionId(allocator, io, dir);
    const ip = try sessionsIndexPathAlloc(allocator, dir);
    defer allocator.free(ip);
    const data = readFileMaybe(allocator, io, ip) orelse "[]\n";
    var out: std.Io.Writer.Allocating = .init(allocator);
    const w = &out.writer;
    try w.writeAll("{\"current\":");
    try writeJsonString(w, id);
    try w.writeAll(",\"sessions\":");
    try w.writeAll(std.mem.trim(u8, data, " \t\r\n"));
    try w.writeAll("}");
    return out.toOwnedSlice();
}

fn handleRequest(
    io: std.Io,
    request: *std.http.Server.Request,
    arena: std.mem.Allocator,
    state: *const ServerState,
) !void {
    const target = std.mem.sliceTo(request.head.target, '?');

    if (api_token) |token| {
        if (request.head.method != .OPTIONS and std.mem.startsWith(u8, target, "/v1/")) {
            var authorized = false;
            var it = request.iterateHeaders();
            while (it.next()) |h| {
                if (std.ascii.eqlIgnoreCase(h.name, "authorization")) {
                    const v = std.mem.trim(u8, h.value, " ");
                    if (std.mem.startsWith(u8, v, "Bearer ") and std.mem.eql(u8, v[7..], token)) authorized = true;
                }
            }
            if (!authorized) {
                try respond(request, .unauthorized, "application/json", "{\"error\":{\"message\":\"Unauthorized.\",\"type\":\"invalid_request_error\"}}", &.{});
                return;
            }
        }
    }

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
        const json = try std.fmt.allocPrint(arena, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"created\":0,\"owned_by\":\"gx_ai\"}}]}}", .{state.model_name});
        try respond(request, .ok, "application/json", json, &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/v1/history")) {
        const json = try historyJson(arena, io, state.history_path);
        try respond(request, .ok, "application/json", json, &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/history/clear")) {
        clearHistory(state, io);
        try respond(request, .ok, "application/json", "{\"ok\":true}", &.{});
        return;
    }

    if (request.head.method == .GET and std.mem.eql(u8, target, "/v1/sessions")) {
        const json = try sessionsJson(arena, io, state.history_path);
        try respond(request, .ok, "application/json", json, &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/sessions/new")) {
        const dir = historyDir(state.history_path);
        const id = makeSessionId(arena, io) catch { try sendError(request, arena, .internal_server_error, "Could not create session."); return; };
        const sp = sessionFileAlloc(arena, dir, id) catch { try sendError(request, arena, .internal_server_error, "Could not create session."); return; };
        writeFile(io, dir, sp, "[]\n") catch {};
        setCurrentSession(arena, io, dir, id) catch {};
        // don't add to sidebar until first message is sent
        try respond(request, .ok, "application/json", "{\"ok\":true}", &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/sessions/open")) {
        var body_buf: [1024]u8 = undefined;
        const body_reader = request.readerExpectContinue(&body_buf) catch { try sendError(request, arena, .bad_request, "Bad body."); return; };
        const body = body_reader.allocRemaining(arena, .limited(16 * 1024)) catch { try sendError(request, arena, .bad_request, "Bad body."); return; };
        const id = jsonGetString(body, "id") orelse { try sendError(request, arena, .bad_request, "Missing id."); return; };
        if (!validSessionId(id)) { try sendError(request, arena, .bad_request, "Invalid id."); return; }
        const dir = historyDir(state.history_path);
        setCurrentSession(arena, io, dir, id) catch {};
        try respond(request, .ok, "application/json", "{\"ok\":true}", &.{});
        return;
    }

    if (request.head.method == .POST and std.mem.eql(u8, target, "/v1/sessions/delete")) {
        var body_buf: [1024]u8 = undefined;
        const body_reader = request.readerExpectContinue(&body_buf) catch { try sendError(request, arena, .bad_request, "Bad body."); return; };
        const body = body_reader.allocRemaining(arena, .limited(16 * 1024)) catch { try sendError(request, arena, .bad_request, "Bad body."); return; };
        const id = jsonGetString(body, "id") orelse { try sendError(request, arena, .bad_request, "Missing id."); return; };
        if (!validSessionId(id)) { try sendError(request, arena, .bad_request, "Invalid id."); return; }
        const dir = historyDir(state.history_path);
        deleteSessionFromIndex(arena, io, dir, id) catch {};
        const sp = sessionFileAlloc(arena, dir, id) catch null;
        if (sp) |p| std.Io.Dir.cwd().deleteFile(io, p) catch {};
        // if deleted current, make a new one
        const cur = currentSessionId(arena, io, dir) catch null;
        if (cur) |cid| {
            if (std.mem.eql(u8, cid, id)) {
                const nid = makeSessionId(arena, io) catch null;
                if (nid) |n| { setCurrentSession(arena, io, dir, n) catch {}; upsertSessionIndex(arena, io, dir, n, "New chat") catch {}; }
            }
        }
        try respond(request, .ok, "application/json", "{\"ok\":true}", &.{});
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
        const retrieved = state.answerer.retrieve(arena, chat.question, state.top_k) catch null;
        defer if (retrieved) |r| arena.free(r);
        const qa_answer = try state.answerer.tryAnswer(arena, chat.question);
        if (qa_answer) |a| {
            answer = a;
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
                    try facts_ctx.appendSlice(arena, "\n");
                }
            }
            const prompt = buildLmPrompt(arena, io, state.history_path, chat.question, facts_ctx.items) catch chat.question;
            answer = lm.generate(arena, prompt) catch blk: {
                // grounded fallback: if LM fails, return the best retrieved fact
                if (retrieved) |r| {
                    if (r.len > 0 and r[0].score >= 0.25 and r[0].class < state.answerer.facts.len) break :blk state.answerer.facts[r[0].class].a;
                }
                break :blk fallback_answer;
            };
            used_lm = true;
        } else if (retrieved) |r| {
            // no LM: prefer the best retrieved fact over the generic fallback
            if (r.len > 0 and r[0].score >= 0.25 and r[0].class < state.answerer.facts.len and qa.hasKnownWord(state.answerer.facts, chat.question)) {
                answer = state.answerer.facts[r[0].class].a;
            }
        }
        const answer_ns = started.raw.untilNow(io, .awake).toNanoseconds();
        // This project uses a byte tokenizer: one byte is one token.
        const prompt_tokens = (try ByteTokenizer.encode(arena, chat.question)).len;
        const completion_tokens = (try ByteTokenizer.encode(arena, answer)).len;
        const model_label = if (used_lm) "gx_ai-lm" else if (std.mem.eql(u8, chat.model, model_name)) state.model_name else chat.model;
        appendHistory(state, io, chat.question, answer);
        const json = try buildChatResponse(arena, model_label, answer, prompt_tokens, completion_tokens, answer_ns);
        try respond(request, .ok, "application/json", json, &.{});
        return;
    }

    try sendError(request, arena, .not_found, "Not found.");
}

fn jsonGetString(body: []const u8, key: []const u8) ?[]const u8 {
    // very small extractor for {"key":"value"}
    var buf: [128]u8 = undefined;
    const needle = std.fmt.bufPrint(&buf, "\"{s}\"", .{key}) catch return null;
    const k = std.mem.indexOf(u8, body, needle) orelse return null;
    const after = body[k + needle.len ..];
    const colon = std.mem.indexOfScalar(u8, after, ':') orelse return null;
    var i: usize = colon + 1;
    while (i < after.len and (after[i] == ' ' or after[i] == '\t' or after[i] == '\n' or after[i] == '\r')) : (i += 1) {}
    if (i >= after.len or after[i] != '"') return null;
    i += 1;
    const start = i;
    while (i < after.len) : (i += 1) {
        if (after[i] == '\\') { i += 1; continue; }
        if (after[i] == '"') return after[start..i];
    }
    return null;
}

var cors_origin: ?[]const u8 = null;
var api_token: ?[]const u8 = null;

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
    \\  :root { --bg:#fcfcfc; --surface:#fff; --side:#f7f7f7; --text:#171717; --muted:#737373; --line:#e5e5e5; --soft:#f2f2f2; --user-bubble:rgba(0,0,0,.05); --accent:#171717; --accent-fg:#fff; }
    \\  html.dark { --bg:#171717; --surface:#212121; --side:#1b1b1b; --text:#ececec; --muted:#a3a3a3; --line:#333; --soft:#2a2a2a; --user-bubble:rgba(255,255,255,.08); --accent:#f5f5f5; --accent-fg:#171717; }
    \\  *{box-sizing:border-box} html,body{height:100%}
    \\  body{margin:0;font:15px/1.7 ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);-webkit-font-smoothing:antialiased}
    \\  ::-webkit-scrollbar{width:10px;height:10px} ::-webkit-scrollbar-track{background:transparent}
    \\  ::-webkit-scrollbar-thumb{background:#d4d4d4;border-radius:999px;border:2px solid transparent;background-clip:padding-box}
    \\  html.dark ::-webkit-scrollbar-thumb{background:#444;border:2px solid transparent;background-clip:padding-box}
    \\  *{scrollbar-width:thin;scrollbar-color:#a3a3a3 transparent}
    \\  .app{height:100vh;display:flex;overflow:hidden}
    \\  .sidebar{width:280px;flex:0 0 280px;background:var(--side);border-right:1px solid var(--line);display:flex;flex-direction:column;height:100vh;overflow:hidden;transition:margin-left .18s ease,width .18s ease}
    \\  .app.sidebar-collapsed .sidebar{margin-left:-280px}
    \\  .side-top{padding:14px;display:flex;align-items:center;justify-content:space-between;gap:8px}
    \\  .side-brand{display:flex;align-items:center;gap:10px;font-weight:600;font-size:15px}
    \\  .logo-img{height:26px;width:auto;display:block} html.dark .logo-img{filter:brightness(1.15) saturate(.9)}
    \\  .side-actions{padding:0 12px 10px}
    \\  .new-chat-btn{width:100%;display:flex;align-items:center;gap:10px;padding:10px 12px;border:1px solid var(--line);background:transparent;color:var(--text);border-radius:10px;font:inherit;font-size:14px;cursor:pointer}
    \\  .new-chat-btn:hover{background:var(--soft)}
    \\  .side-section{padding:10px 16px 6px;font-size:12px;color:var(--muted);font-weight:500}
    \\  .sessions{flex:1;overflow-y:auto;padding:0 8px 12px;display:flex;flex-direction:column;gap:2px;min-height:0}
    \\  .session-item{display:flex;align-items:center;gap:8px;padding:9px 10px;border-radius:10px;cursor:pointer;color:var(--text);font-size:14px}
    \\  .session-item:hover{background:var(--soft)}
    \\  .session-item.active{background:var(--soft)}
    \\  .session-title{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    \\  .session-del{border:0;background:transparent;color:var(--muted);cursor:pointer;padding:4px;border-radius:6px;display:none}
    \\  .session-item:hover .session-del{display:inline-grid;place-items:center}
    \\  .session-del:hover{color:#dc2626;background:rgba(220,38,38,.08)}
    \\  .side-foot{padding:12px;border-top:1px solid var(--line);display:flex;gap:6px}
    \\  .side-icon-btn{width:36px;height:36px;border:0;background:transparent;color:var(--muted);border-radius:10px;cursor:pointer;display:inline-grid;place-items:center}
    \\  .side-icon-btn:hover{background:var(--soft);color:var(--text)}
    \\  .main-wrap{flex:1;min-width:0;display:flex;flex-direction:column;height:100vh;overflow:hidden}
    \\  .topbar{height:56px;display:flex;align-items:center;justify-content:space-between;padding:0 16px;position:sticky;top:0;background:color-mix(in srgb,var(--bg) 88%,transparent);backdrop-filter:blur(10px);z-index:10}
    \\  .topbar-left{display:flex;align-items:center;gap:10px}
    \\  .menu-btn{display:none}
    \\  .model-top{font-size:13px;color:var(--muted)}
    \\  .actions{display:flex;align-items:center;gap:4px}
    \\  .icon-btn{width:36px;height:36px;border:0;background:transparent;color:var(--muted);border-radius:10px;cursor:pointer;display:inline-grid;place-items:center}
    \\  .icon-btn:hover{background:var(--soft);color:var(--text)}
    \\  .main{flex:1;display:flex;flex-direction:column;width:100%;max-width:52rem;margin:0 auto;padding:0 20px;min-height:0;overflow:hidden}
    \\  #log{flex:1;overflow-y:auto;padding:24px 14px 24px 4px;display:flex;flex-direction:column;gap:28px;min-height:0;scrollbar-gutter:stable}
    \\  .empty{margin:auto;text-align:center;padding:48px 20px 72px}
    \\  .empty h1{margin:0;font-size:34px;font-weight:600;letter-spacing:-.02em}
    \\  .empty p{margin:10px 0 0;color:var(--muted);font-size:16px}
    \\  .suggestions{margin-top:28px;display:flex;flex-wrap:wrap;gap:8px;justify-content:center}
    \\  .suggestion{border:1px solid var(--line);background:transparent;color:var(--text);padding:10px 14px;border-radius:999px;font:inherit;font-size:13px;cursor:pointer}
    \\  .suggestion:hover{background:var(--soft)}
    \\  .msg{display:flex;flex-direction:column}.msg.user{align-items:flex-end}.msg.bot{align-items:flex-start}
    \\  .bubble{max-width:min(48rem,92%);white-space:pre-wrap;word-wrap:break-word;font-size:15px;line-height:1.75}
    \\  .msg.user .bubble{background:var(--user-bubble);padding:10px 16px;border-radius:18px;color:var(--text)}
    \\  .msg.bot .bubble{padding:0 2px;color:var(--text)}
    \\  .meta{margin-top:10px;font-size:12px;color:var(--muted);display:flex;gap:8px;align-items:center;flex-wrap:wrap}
    \\  .msg.user .meta{justify-content:flex-end}
    \\  .meta-pills{display:inline-flex;gap:4px 10px;align-items:center;flex-wrap:wrap}
    \\  .meta-pill{display:inline-flex;gap:5px;align-items:center;padding:2px 4px;border-radius:6px;color:var(--muted);font-size:12px}
    \\  .meta-pill svg{flex:0 0 auto;opacity:.85}
    \\  .actions-row{margin-top:8px;display:flex;gap:8px;align-items:center;opacity:.85}
    \\  .msg.user .actions-row{justify-content:flex-end}.user-actions{margin-top:6px;padding-right:2px}
    \\  .action-btn{border:0;background:transparent;color:var(--muted);cursor:pointer;padding:4px;display:inline-grid;place-items:center;border-radius:6px}
    \\  .action-btn:hover{color:var(--text);background:var(--soft)}
    \\  .composer-wrap{padding:10px 20px 24px;position:sticky;bottom:0;background:linear-gradient(to top,var(--bg) 72%,transparent)}
    \\  .composer{max-width:52rem;margin:0 auto;background:var(--surface);border:1px solid var(--line);border-radius:24px;box-shadow:0 1px 2px rgba(0,0,0,.04)}
    \\  .composer:focus-within{border-color:color-mix(in srgb,var(--muted) 35%,var(--line));box-shadow:0 2px 8px rgba(0,0,0,.06)}
    \\  .composer form{padding:14px 14px 10px 18px}
    \\  #q{width:100%;min-width:0;border:0;outline:none;resize:none;background:transparent;color:var(--text);font:inherit;font-size:15px;line-height:1.6;min-height:24px;max-height:200px;padding:2px 0}
    \\  #q::placeholder{color:#9ca3af}
    \\  .composer-bar{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-top:10px}
    \\  .left-tools{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px;min-width:0}
    \\  .model-chip{display:inline-flex;align-items:center;gap:6px;padding:6px 8px;border-radius:8px;color:var(--muted);font-size:13px;white-space:nowrap}
    \\  .send{width:34px;height:34px;border:0;border-radius:999px;background:var(--accent);color:var(--accent-fg);cursor:pointer;display:grid;place-items:center;flex:0 0 34px}
    \\  .send:hover{opacity:.88}.send:disabled{opacity:.35;cursor:default}
    \\  .footnote{max-width:52rem;margin:10px auto 0;text-align:center;font-size:12px;color:var(--muted)}
    \\  .modal-backdrop{position:fixed;inset:0;background:rgba(0,0,0,.35);display:none;place-items:center;z-index:50;padding:20px}
    \\  .modal-backdrop.open{display:grid}
    \\  html.dark .modal-backdrop{background:rgba(0,0,0,.55)}
    \\  .modal{width:min(560px,100%);background:var(--surface);border:1px solid var(--line);border-radius:18px;box-shadow:0 20px 60px rgba(0,0,0,.18)}
    \\  .modal-head{display:flex;align-items:center;justify-content:space-between;padding:16px 18px;border-bottom:1px solid var(--line)}
    \\  .modal-head h2{margin:0;font-size:18px;font-weight:600}
    \\  .modal-body{padding:16px 18px;display:flex;flex-direction:column;gap:16px}
    \\  .setting-row{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
    \\  .setting-title{font-weight:500}.setting-desc{color:var(--muted);font-size:13px;margin-top:4px}.setting-meta{color:var(--muted);font-size:13px}
    \\  .btn-danger{border:1px solid #dc2626;background:transparent;color:#dc2626;padding:8px 12px;border-radius:10px;font:inherit;font-size:13px;cursor:pointer}
    \\  .btn-danger:hover{background:rgba(220,38,38,.08)}
    \\  @media (max-width:900px){
    \\    .app{height:auto;min-height:100vh;overflow:visible}
    \\    .main-wrap{height:auto;min-height:100vh;overflow:visible}
    \\    .sidebar{position:fixed;left:0;top:0;bottom:0;height:100vh;z-index:40;transform:translateX(-105%);transition:transform .18s ease;box-shadow:none;margin-left:0 !important;width:280px}
    \\    .sidebar.open{transform:translateX(0);box-shadow:0 10px 40px rgba(0,0,0,.2)}
    \\    .menu-btn{display:inline-grid}
    \\    .side-overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,.25);z-index:35}
    \\    .side-overlay.open{display:block}
    \\  }
    \\  @media (max-width:640px){.main,.composer-wrap{padding-left:14px;padding-right:14px}.empty h1{font-size:28px}.bubble{max-width:96%}}
    \\</style>
    \\</head>
    \\<body>
    \\<div class="app">
    \\  <aside class="sidebar" id="sidebar">
    \\    <div class="side-top">
    \\      <div class="side-brand"><img src="data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0iVVRGLTgiPz4KPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHhtbG5zOnhsaW5rPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5L3hsaW5rIiB2aWV3Qm94PSIwIDAgNTEyIDUxMiI+CiAgPGRlZnM+CiAgICA8c3R5bGU+CiAgICAgIC5jbHMtMXtmb250LWZhbWlseTpDYXJsaXRvLCBzYW5zLXNlcmlmO2ZvbnQtc2l6ZToyMDBweDtmaWxsOiMwMDU3NTF9CiAgICAgIC5jbHMtMntmaWxsOiMwMDhhYzJ9CiAgICAgIC5jbHMtM3tmaWxsOiNhMzA4NDJ9CiAgICAgIC5jbHMtNHtmaWxsOiMwMDdkYTN9CiAgICA8L3N0eWxlPgogIDwvZGVmcz4KICA8dGl0bGU+QXJ0Ym9hcmQgMTwvdGl0bGU+CiAgPGcgaWQ9IkxheWVyXzEiIGRhdGEtbmFtZT0iTGF5ZXIgMSI+CiAgICA8dGV4dCB0cmFuc2Zvcm09Im1hdHJpeCgxLjUwMSAwIDAgMS43MDIgMjkuMzcxIDM1NS40NDMpIiB4PSIwIiB5PSIwIiB4bWw6c3BhY2U9InByZXNlcnZlIiBjbGFzcz0iY2xzLTEiPjx0c3BhbiB4PSIwIiB5PSIwIj5nPC90c3Bhbj48dHNwYW4geD0iOTQuMTQxIiB5PSIwIiBjbGFzcz0iY2xzLTIiPig8L3RzcGFuPjx0c3BhbiB4PSIxNTQuNzg1IiB5PSIwIiBjbGFzcz0iY2xzLTMiPng8L3RzcGFuPjx0c3BhbiB4PSIyNDEuNDA2IiB5PSIwIiBjbGFzcz0iY2xzLTQiPik8L3RzcGFuPjwvdGV4dD4KICA8L2c+Cjwvc3ZnPgo=" alt="gx_ai" class="logo-img"><span>gx_ai</span></div>
    \\    </div>
    \\    <div class="side-actions"><button class="new-chat-btn" id="newChatSide" type="button"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14"/><path d="M5 12h14"/></svg>New chat</button></div>
    \\    <div class="side-section">Recent chats</div>
    \\    <div class="sessions" id="sessions"></div>
    \\    <div class="side-foot">
    \\      <button class="side-icon-btn" id="themeToggle" type="button" aria-label="Toggle theme" title="Toggle theme">
    \\        <svg id="iconSun" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
    \\        <svg id="iconMoon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" style="display:none"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>
    \\      </button>
    \\      <button class="side-icon-btn" id="settingsBtn" type="button" aria-label="Settings" title="Settings">
    \\        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 1-2.1-.27l-.13-.13a2 2 0 0 0-2.83 0l-.31.31a2 2 0 0 0 0 2.83l.13.13a2 2 0 0 1 .27 2.1l-.09.15a2 2 0 0 1-1.74 1H2a2 2 0 0 0-2 2v.44a2 2 0 0 0 2 2h.18a2 2 0 0 1 1.74 1l.09.15a2 2 0 0 1-.27 2.1l-.13.13a2 2 0 0 0 0 2.83l.31.31a2 2 0 0 0 2.83 0l.13-.13a2 2 0 0 1 2.1-.27l.15.09a2 2 0 0 1 1 1.74V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 1 2.1.27l.13.13a2 2 0 0 0 2.83 0l.31-.31a2 2 0 0 0 0-2.83l-.13-.13a2 2 0 0 1-.27-2.1l.09-.15a2 2 0 0 1 1.74-1H22a2 2 0 0 0 2-2v-.44a2 2 0 0 0-2-2h-.18a2 2 0 0 1-1.74-1l-.09-.15a2 2 0 0 1 .27-2.1l.13-.13a2 2 0 0 0 0-2.83l-.31-.31a2 2 0 0 0-2.83 0l-.13.13a2 2 0 0 1-2.1.27l-.15-.09a2 2 0 0 1-1-1.74V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg>
    \\      </button>
    \\    </div>
    \\  </aside>
    \\  <div class="side-overlay" id="sideOverlay"></div>
    \\  <div class="main-wrap">
    \\    <header class="topbar">
    \\      <div class="topbar-left">
    \\        <button class="icon-btn" id="menuBtn" type="button" aria-label="Toggle sidebar" title="Toggle sidebar"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg></button>
    \\        <span class="model-top" id="modelTop">local model</span>
    \\      </div>
    \\      <div class="actions"></div>
    \\    </header>
    \\    <main class="main">
    \\      <div id="log">
    \\        <div class="empty" id="welcome">
    \\          <h1>Hello there</h1>
    \\          <p>How can I help you today?</p>
    \\          <div class="suggestions">
    \\            <button class="suggestion" type="button" data-q="What is gravity?">What is gravity?</button>
    \\            <button class="suggestion" type="button" data-q="What is energy?">What is energy?</button>
    \\            <button class="suggestion" type="button" data-q="Hello">Hello</button>
    \\          </div>
    \\        </div>
    \\      </div>
    \\    </main>
    \\    <div class="composer-wrap">
    \\      <div class="composer">
    \\        <form id="form">
    \\          <textarea id="q" rows="1" placeholder="Type a message..." autofocus></textarea>
    \\          <div class="composer-bar">
    \\            <div class="left-tools"><span class="model-chip"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2 2 7l10 5 10-5-10-5Z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/></svg><span id="modelName">gx_ai-local</span></span></div>
    \\            <button id="send" class="send" type="submit" aria-label="Send"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 7-7 7 7"/><path d="M12 19V5"/></svg></button>
    \\          </div>
    \\        </form>
    \\      </div>
    \\      <div class="footnote">gx_ai can make mistakes. Check important info.</div>
    \\    </div>
    \\  </div>
    \\</div>
    \\<div class="modal-backdrop" id="settingsModal">
    \\  <div class="modal">
    \\    <div class="modal-head"><h2>Settings</h2><button class="icon-btn" id="closeSettings" type="button" aria-label="Close"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg></button></div>
    \\    <div class="modal-body">
    \\      <div class="setting-row"><div><div class="setting-title">Chat history</div><div class="setting-desc">Saved locally in this project's <code>history/</code> folder. gx_ai uses recent messages for context.</div></div></div>
    \\      <div class="setting-row"><div class="setting-meta" id="historyMeta">Loading...</div><button class="btn-danger" id="clearHistoryBtn" type="button">Delete current chat</button></div>
    \\    </div>
    \\  </div>
    \\</div>
    \\<script>
    \\const log = document.getElementById('log');
    \\const form = document.getElementById('form');
    \\const input = document.getElementById('q');
    \\const send = document.getElementById('send');
    \\const themeBtn = document.getElementById('themeToggle');
    \\const modelNameEl = document.getElementById('modelName');
    \\const modelTop = document.getElementById('modelTop');
    \\const sessionsEl = document.getElementById('sessions');
    \\function applyTheme(mode){ const dark = mode==='dark'; document.documentElement.classList.toggle('dark', dark); document.getElementById('iconSun').style.display = dark?'none':'block'; document.getElementById('iconMoon').style.display = dark?'block':'none'; themeBtn.title = dark?'Switch to light mode':'Switch to dark mode'; }
    \\(function(){ const saved = localStorage.getItem('gx_theme'); applyTheme(saved || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')); })();
    \\themeBtn.addEventListener('click', () => { const next = document.documentElement.classList.contains('dark') ? 'light' : 'dark'; localStorage.setItem('gx_theme', next); applyTheme(next); });
    \\
    \\const I = {
    \\  copy:'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>',
    \\  edit:'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.375 2.625a1 1 0 0 1 3 3l-9.013 9.014a2 2 0 0 1-.853.505l-2.873.84a.5.5 0 0 1-.62-.62l.84-2.873a2 2 0 0 1 .506-.852z"/></svg>',
    \\  regen:'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg>',
    \\  del:'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 11v6"/><path d="M14 11v6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>',
    \\  model:'<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M11 21.73a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73z"/><path d="M12 22V12"/><polyline points="3.29 7 12 12 20.71 7"/><path d="m7.5 4.27 9 5.15"/></svg>',
    \\  tok:'<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="7" cy="12" r="3"/><path d="M10 9v6"/><circle cx="17" cy="12" r="3"/><path d="M14 7v8"/><path d="M22 17v1c0 .5-.5 1-1 1H3c-.5 0-1-.5-1-1v-1"/></svg>',
    \\  clk:'<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg>',
    \\  spd:'<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></svg>'
    \\};
    \\let lastQuestion = '';
    \\function iconBtn(title, svg, onClick){ const b=document.createElement('button'); b.className='action-btn'; b.type='button'; b.title=title; b.setAttribute('aria-label',title); b.innerHTML=svg; b.addEventListener('click', onClick); return b; }
    \\function mkPill(svg,t){ const s=document.createElement('span'); s.className='meta-pill'; s.innerHTML=svg+'<span>'+t+'</span>'; return s; }
    \\function add(role, text, metaInfo){
    \\  const welcome = document.getElementById('welcome'); if (welcome) welcome.remove();
    \\  const msg = document.createElement('div'); msg.className = 'msg ' + role;
    \\  const bubble = document.createElement('div'); bubble.className = 'bubble';
    \\  const content = document.createElement('div'); content.className = 'content'; content.textContent = text; bubble.appendChild(content);
    \\  if (role === 'bot') {
    \\    const meta = document.createElement('div'); meta.className = 'meta';
    \\    if (metaInfo) {
    \\      const wrap = document.createElement('span'); wrap.className='meta-pills';
    \\      if (metaInfo.model) wrap.appendChild(mkPill(I.model, metaInfo.model));
    \\      if (metaInfo.tokens) wrap.appendChild(mkPill(I.tok, metaInfo.tokens));
    \\      if (metaInfo.time) wrap.appendChild(mkPill(I.clk, metaInfo.time));
    \\      if (metaInfo.speed) wrap.appendChild(mkPill(I.spd, metaInfo.speed));
    \\      meta.appendChild(wrap);
    \\    }
    \\    bubble.appendChild(meta);
    \\    const actions = document.createElement('div'); actions.className='actions-row';
    \\    actions.appendChild(iconBtn('Copy', I.copy, async ()=>{ try{ await navigator.clipboard.writeText(content.textContent||''); }catch(e){} }));
    \\    actions.appendChild(iconBtn('Edit', I.edit, ()=>{ input.value = content.textContent||''; input.focus(); autoGrow(); }));
    \\    actions.appendChild(iconBtn('Regenerate', I.regen, ()=>{ if (lastQuestion) { input.value = lastQuestion; if (form.requestSubmit) form.requestSubmit(); else form.dispatchEvent(new Event('submit',{cancelable:true,bubbles:true})); } }));
    \\    actions.appendChild(iconBtn('Delete', I.del, ()=>{ msg.remove(); if (!log.querySelector('.msg')) showWelcome(); }));
    \\    bubble.appendChild(actions);
    \\    msg.appendChild(bubble); log.appendChild(msg); log.scrollTop = log.scrollHeight; return { msg, content, meta };
    \\  } else {
    \\    msg.appendChild(bubble);
    \\    const meta = document.createElement('div'); meta.className = 'meta';
    \\    if (metaInfo) {
    \\      const wrap = document.createElement('span'); wrap.className='meta-pills';
    \\      if (metaInfo.tokensIn) wrap.appendChild(mkPill(I.tok, metaInfo.tokensIn));
    \\      if (metaInfo.time) wrap.appendChild(mkPill(I.clk, metaInfo.time));
    \\      if (metaInfo.speed) wrap.appendChild(mkPill(I.spd, metaInfo.speed));
    \\      meta.appendChild(wrap);
    \\    }
    \\    msg.appendChild(meta);
    \\    const actions = document.createElement('div'); actions.className='actions-row user-actions';
    \\    actions.appendChild(iconBtn('Copy', I.copy, async ()=>{ try{ await navigator.clipboard.writeText(content.textContent||''); }catch(e){} }));
    \\    actions.appendChild(iconBtn('Edit', I.edit, ()=>{ input.value = content.textContent||''; input.focus(); autoGrow(); }));
    \\    actions.appendChild(iconBtn('Delete', I.del, ()=>{ msg.remove(); if (!log.querySelector('.msg')) showWelcome(); }));
    \\    msg.appendChild(actions);
    \\    log.appendChild(msg); log.scrollTop = log.scrollHeight; return { msg, content, meta };
    \\  }
    \\}
    \\function autoGrow(){ input.style.height='auto'; input.style.height=Math.min(input.scrollHeight,200)+'px'; }
    \\input.addEventListener('input', autoGrow);
    \\input.addEventListener('keydown', (e)=>{ if (e.key==='Enter' && !e.shiftKey){ e.preventDefault(); if (form.requestSubmit) form.requestSubmit(); else form.dispatchEvent(new Event('submit',{cancelable:true,bubbles:true})); } });
    \\function showWelcome(){ log.innerHTML=''; const w=document.createElement('div'); w.className='empty'; w.id='welcome'; w.innerHTML='<h1>Hello there</h1><p>How can I help you today?</p><div class="suggestions"><button class="suggestion" type="button" data-q="What is gravity?">What is gravity?</button><button class="suggestion" type="button" data-q="What is energy?">What is energy?</button><button class="suggestion" type="button" data-q="Hello">Hello</button></div>'; log.appendChild(w); wireSuggestions(); }
    \\function wireSuggestions(){ log.querySelectorAll('.suggestion').forEach(btn=>{ btn.addEventListener('click', ()=>{ input.value = btn.getAttribute('data-q') || btn.textContent; if (form.requestSubmit) form.requestSubmit(); else form.dispatchEvent(new Event('submit',{cancelable:true,bubbles:true})); }); }); }
    \\wireSuggestions();
    \\
    \\async function refreshHistoryMeta(){ try{ const r=await fetch('/v1/history'); const d=await r.json(); const n=(d.messages||[]).length; document.getElementById('historyMeta').textContent = n + ' message' + (n===1?'':'s') + ' in current chat'; }catch(e){ document.getElementById('historyMeta').textContent='History unavailable'; } }
    \\async function loadHistory(){ try{ const r=await fetch('/v1/history'); const d=await r.json(); const msgs=d.messages||[]; if(!msgs.length){ showWelcome(); return; } log.innerHTML=''; for(const m of msgs){ if(m.role==='user'||m.role==='assistant') add(m.role==='user'?'user':'bot', m.content||''); } log.scrollTop = log.scrollHeight; }catch(e){} }
    \\async function loadSessions(){ try{ const r=await fetch('/v1/sessions'); const d=await r.json(); sessionsEl.innerHTML=''; const cur=d.current; (d.sessions||[]).forEach(s=>{ const item=document.createElement('div'); item.className='session-item'+(s.id===cur?' active':''); const title=document.createElement('div'); title.className='session-title'; title.textContent=s.title||'New chat'; title.title=s.title||'New chat'; title.onclick=async()=>{ await fetch('/v1/sessions/open',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:s.id})}); await loadSessions(); await loadHistory(); closeSidebar(); };
    \\  const del=document.createElement('button'); del.className='session-del'; del.type='button'; del.title='Delete'; del.innerHTML='<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>'; del.onclick=async(e)=>{ e.stopPropagation(); await fetch('/v1/sessions/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:s.id})}); await loadSessions(); await loadHistory(); };
    \\  item.appendChild(title); item.appendChild(del); sessionsEl.appendChild(item); }); }catch(e){} }
    \\async function newChat(){ await fetch('/v1/sessions/new',{method:'POST'}); await loadSessions(); showWelcome(); input.focus(); refreshHistoryMeta(); closeSidebar(); }
    \\document.getElementById('newChatSide').addEventListener('click', newChat);
    \\const settingsModal=document.getElementById('settingsModal');
    \\document.getElementById('settingsBtn').addEventListener('click', ()=>{ settingsModal.classList.add('open'); refreshHistoryMeta(); });
    \\document.getElementById('closeSettings').addEventListener('click', ()=>settingsModal.classList.remove('open'));
    \\settingsModal.addEventListener('click', (e)=>{ if(e.target===settingsModal) settingsModal.classList.remove('open'); });
    \\document.getElementById('clearHistoryBtn').addEventListener('click', async ()=>{ await fetch('/v1/history/clear',{method:'POST'}); showWelcome(); refreshHistoryMeta(); await loadSessions(); });
    \\
    \\const sidebar=document.getElementById('sidebar'); const overlay=document.getElementById('sideOverlay');
    \\function closeSidebar(){ sidebar.classList.remove('open'); overlay.classList.remove('open'); }
    \\document.getElementById('menuBtn').addEventListener('click', ()=>{
    \\  if (window.innerWidth <= 900) { sidebar.classList.toggle('open'); overlay.classList.toggle('open'); }
    \\  else { document.querySelector('.app').classList.toggle('sidebar-collapsed'); }
    \\});
    \\overlay.addEventListener('click', closeSidebar);
    \\
    \\fetch('/v1/models').then(r=>r.json()).then(d=>{ const id=d?.data?.[0]?.id; if(id){ modelNameEl.textContent=id; modelTop.textContent=id; } }).catch(()=>{});
    \\loadSessions(); loadHistory();
    \\form.addEventListener('submit', async (event) => {
    \\  event.preventDefault();
    \\  const question = input.value.trim(); if (!question) return;
    \\  input.value = ''; autoGrow(); lastQuestion = question;
    \\  const userMsg = add('user', question);
    \\  send.disabled = true; const pending = add('bot', 'Thinking...');
    \\  try {
    \\    const res = await fetch('/v1/chat/completions', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ model: modelNameEl.textContent || 'gx_ai-local', messages:[{role:'user', content: question}] }) });
    \\    const data = await res.json();
    \\    pending.content.textContent = data.choices?.[0]?.message?.content || data.error?.message || 'No answer.';
    \\    if (data.model) { modelNameEl.textContent = data.model; modelTop.textContent = data.model; }
    \\    const botMeta = pending.msg.querySelector('.meta');
    \\    if (data.timings && botMeta) {
    \\      const wrap = document.createElement('span'); wrap.className='meta-pills';
    \\      wrap.appendChild(mkPill(I.model, data.model || modelNameEl.textContent || 'gx_ai-local'));
    \\      wrap.appendChild(mkPill(I.tok, data.usage.prompt_tokens + ' in · ' + data.usage.completion_tokens + ' out'));
    \\      wrap.appendChild(mkPill(I.clk, data.timings.answer_ms.toFixed(2) + ' ms'));
    \\      wrap.appendChild(mkPill(I.spd, data.timings.tokens_per_second.toLocaleString(undefined,{maximumFractionDigits:1}) + ' tok/s'));
    \\      botMeta.appendChild(wrap);
    \\    }
    \\    if (data.timings && userMsg.meta) {
    \\      userMsg.meta.innerHTML = '';
    \\      const wrap = document.createElement('span'); wrap.className='meta-pills';
    \\      wrap.appendChild(mkPill(I.tok, (data.usage?.prompt_tokens ?? 0) + ' in'));
    \\      wrap.appendChild(mkPill(I.clk, data.timings.answer_ms.toFixed(2) + ' ms'));
    \\      wrap.appendChild(mkPill(I.spd, data.timings.tokens_per_second.toLocaleString(undefined,{maximumFractionDigits:1}) + ' tok/s'));
    \\      userMsg.meta.appendChild(wrap);
    \\    }
    \\    refreshHistoryMeta(); loadSessions();
    \\  } catch (err) { pending.content.textContent = 'Request failed: ' + err; }
    \\  finally { send.disabled = false; input.focus(); }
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

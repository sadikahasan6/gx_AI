//! Small HTTP server for the local helper, like `llama-server` from llama.cpp.
//!
//! Endpoints:
//!   GET  /                      Small web chat page
//!   GET  /health                {"status":"ok"}
//!   GET  /v1/models             OpenAI-compatible model list
//!   POST /v1/chat/completions   OpenAI-compatible chat answer (no streaming)
//!
//! Usage:
//!   gx_ai serve [--host 127.0.0.1] [--port 8080]
//!   zig build serve -- --port 8080

const std = @import("std");
const qa = @import("qa.zig");
const default_facts = @import("facts.zig").facts;

pub const default_host = "127.0.0.1";
pub const default_port: u16 = 8080;
pub const model_name = "gx_ai-local";
pub const fallback_answer = "I don't have a reliable answer for that in my local knowledge yet. Ask a basic science or general question.";

/// Trained model that answers questions from one fact list.
pub const Answerer = struct {
    model: qa.Model,
    facts: []const qa.Fact,

    pub fn init(allocator: std.mem.Allocator, facts: []const qa.Fact) !Answerer {
        var model = try qa.Model.init(allocator, facts.len);
        try model.train(allocator, facts);
        return .{ .model = model, .facts = facts };
    }

    pub fn deinit(self: *Answerer, allocator: std.mem.Allocator) void {
        allocator.free(self.model.weights);
        allocator.free(self.model.bias);
    }

    /// Return the best local answer, or the fallback text when unsure.
    pub fn answer(self: *const Answerer, allocator: std.mem.Allocator, question: []const u8) ![]const u8 {
        const result = try self.model.predict(allocator, question);
        if (result.confidence < qa.min_confidence or !qa.hasKnownWord(self.facts, question)) {
            return fallback_answer;
        }
        return self.facts[result.class].a;
    }
};

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;

    var host: []const u8 = default_host;
    var port: u16 = default_port;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) {
                std.debug.print("Missing value for --port.\n", .{});
                return error.MissingValue;
            }
            port = std.fmt.parseInt(u16, args[i], 10) catch {
                std.debug.print("Invalid port: {s}\n", .{args[i]});
                return error.InvalidPort;
            };
        } else if (std.mem.eql(u8, arg, "--host")) {
            i += 1;
            if (i >= args.len) {
                std.debug.print("Missing value for --host.\n", .{});
                return error.MissingValue;
            }
            host = args[i];
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            printUsage();
            return error.UnknownArgument;
        }
    }

    std.debug.print("Training local model on {d} facts...\n", .{default_facts.len});
    var answerer = try Answerer.init(allocator, &default_facts);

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
        handleConnection(io, stream, allocator, &answerer) catch |err| {
            std.debug.print("Request failed: {s}\n", .{@errorName(err)});
        };
        stream.close(io);
    }
}

fn handleConnection(io: std.Io, stream: std.Io.net.Stream, gpa: std.mem.Allocator, answerer: *const Answerer) !void {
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
    handleRequest(&request, arena_state.allocator(), answerer) catch |err| {
        std.debug.print("Handler error: {s}\n", .{@errorName(err)});
    };
}

fn handleRequest(
    request: *std.http.Server.Request,
    arena: std.mem.Allocator,
    answerer: *const Answerer,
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

        const answer = try answerer.answer(arena, chat.question);
        const json = try buildChatResponse(arena, chat.model, answer);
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

pub fn buildChatResponse(arena: std.mem.Allocator, model: []const u8, answer: []const u8) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(arena);
    const w = &out.writer;
    try w.writeAll("{\"id\":\"chatcmpl-local\",\"object\":\"chat.completion\",\"created\":0,\"model\":");
    try writeJsonString(w, model);
    try w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try writeJsonString(w, answer);
    try w.writeAll("},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":0,\"total_tokens\":0}}");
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

fn printUsage() void {
    std.debug.print(
        \\Usage:
        \\  gx_ai serve [--host 127.0.0.1] [--port 8080]
        \\
        \\Starts a small web server with:
        \\  GET  /                      Chat page in the browser
        \\  GET  /health                Health check
        \\  GET  /v1/models             OpenAI-compatible model list
        \\  POST /v1/chat/completions   OpenAI-compatible chat answers (no streaming)
        \\
        \\Examples:
        \\  zig build serve -- --port 8080
        \\  curl http://127.0.0.1:8080/v1/chat/completions \
        \\    -H "Content-Type: application/json" \
        \\    -d '{{"messages":[{{"role":"user","content":"Why is the sky blue?"}}]}}'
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
    \\<title>gx_ai · local chat</title>
    \\<style>
    \\  :root {
    \\    color-scheme: dark;
    \\    --bg: #06070f;
    \\    --panel: rgba(19, 22, 40, 0.72);
    \\    --line: rgba(255, 255, 255, 0.09);
    \\    --ink: #eef0ff;
    \\    --muted: #949cc0;
    \\    --violet: #7c5cff;
    \\    --cyan: #22d3ee;
    \\  }
    \\  * { box-sizing: border-box; }
    \\  html, body { height: 100%; }
    \\  body {
    \\    margin: 0;
    \\    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
    \\    color: var(--ink);
    \\    background: var(--bg);
    \\    overflow: hidden;
    \\  }
    \\  body::before, body::after {
    \\    content: "";
    \\    position: fixed;
    \\    width: 60vmax;
    \\    height: 60vmax;
    \\    border-radius: 50%;
    \\    filter: blur(90px);
    \\    opacity: 0.45;
    \\    pointer-events: none;
    \\    z-index: 0;
    \\  }
    \\  body::before {
    \\    background: radial-gradient(circle, #6d3cff, transparent 65%);
    \\    top: -25vmax; left: -15vmax;
    \\    animation: drift1 18s ease-in-out infinite alternate;
    \\  }
    \\  body::after {
    \\    background: radial-gradient(circle, #0ea5e9, transparent 65%);
    \\    bottom: -28vmax; right: -18vmax;
    \\    animation: drift2 22s ease-in-out infinite alternate;
    \\  }
    \\  @keyframes drift1 { to { transform: translate(8vmax, 6vmax) scale(1.1); } }
    \\  @keyframes drift2 { to { transform: translate(-7vmax, -5vmax) scale(1.15); } }
    \\  .app {
    \\    position: relative;
    \\    z-index: 1;
    \\    max-width: 860px;
    \\    height: 100%;
    \\    margin: 0 auto;
    \\    padding: 18px;
    \\    display: flex;
    \\    flex-direction: column;
    \\    gap: 14px;
    \\  }
    \\  header {
    \\    display: flex;
    \\    align-items: center;
    \\    gap: 12px;
    \\    padding: 12px 16px;
    \\    background: var(--panel);
    \\    border: 1px solid var(--line);
    \\    border-radius: 16px;
    \\    backdrop-filter: blur(16px);
    \\    -webkit-backdrop-filter: blur(16px);
    \\  }
    \\  .logo {
    \\    width: 38px; height: 38px;
    \\    display: grid; place-items: center;
    \\    border-radius: 11px;
    \\    font-weight: 800; font-size: 14px; letter-spacing: -0.02em;
    \\    color: #fff;
    \\    background: linear-gradient(135deg, var(--violet), var(--cyan));
    \\    box-shadow: 0 0 24px rgba(124, 92, 255, 0.55);
    \\  }
    \\  .titles { flex: 1; min-width: 0; }
    \\  h1 { margin: 0; font-size: 18px; letter-spacing: -0.01em; }
    \\  h1 span {
    \\    background: linear-gradient(90deg, #c4b5fd, #67e8f9);
    \\    -webkit-background-clip: text;
    \\    background-clip: text;
    \\    color: transparent;
    \\  }
    \\  .hint { display: block; margin-top: 2px; color: var(--muted); font-size: 12px; }
    \\  .badge {
    \\    display: inline-flex; align-items: center; gap: 7px;
    \\    padding: 6px 11px; border-radius: 999px;
    \\    font-size: 12px; color: #a7f3d0;
    \\    background: rgba(16, 185, 129, 0.1);
    \\    border: 1px solid rgba(16, 185, 129, 0.3);
    \\    white-space: nowrap;
    \\  }
    \\  .badge::before {
    \\    content: ""; width: 7px; height: 7px; border-radius: 50%;
    \\    background: #34d399;
    \\    box-shadow: 0 0 10px #34d399;
    \\    animation: pulse 1.8s ease-in-out infinite;
    \\  }
    \\  @keyframes pulse { 50% { opacity: 0.35; } }
    \\  .chat {
    \\    flex: 1;
    \\    min-height: 0;
    \\    display: flex;
    \\    flex-direction: column;
    \\    background: var(--panel);
    \\    border: 1px solid var(--line);
    \\    border-radius: 20px;
    \\    backdrop-filter: blur(16px);
    \\    -webkit-backdrop-filter: blur(16px);
    \\    overflow: hidden;
    \\  }
    \\  #log {
    \\    flex: 1;
    \\    overflow-y: auto;
    \\    padding: 20px;
    \\    display: flex;
    \\    flex-direction: column;
    \\    gap: 12px;
    \\    scrollbar-width: thin;
    \\    scrollbar-color: rgba(255,255,255,0.16) transparent;
    \\  }
    \\  #log::-webkit-scrollbar { width: 8px; }
    \\  #log::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.14); border-radius: 999px; }
    \\  .msg {
    \\    max-width: 78%;
    \\    padding: 11px 15px;
    \\    border-radius: 16px;
    \\    white-space: pre-wrap;
    \\    line-height: 1.5;
    \\    font-size: 15px;
    \\    animation: rise 0.25s ease-out both;
    \\  }
    \\  @keyframes rise { from { opacity: 0; transform: translateY(8px); } }
    \\  .user {
    \\    align-self: flex-end;
    \\    color: #fff;
    \\    background: linear-gradient(135deg, #7c5cff, #3b82f6);
    \\    border-bottom-right-radius: 5px;
    \\    box-shadow: 0 8px 24px rgba(80, 70, 255, 0.3);
    \\  }
    \\  .bot {
    \\    align-self: flex-start;
    \\    background: rgba(255, 255, 255, 0.055);
    \\    border: 1px solid rgba(255, 255, 255, 0.1);
    \\    border-bottom-left-radius: 5px;
    \\  }
    \\  .typing { display: inline-flex; gap: 5px; padding: 14px 16px; }
    \\  .typing i {
    \\    width: 7px; height: 7px; border-radius: 50%;
    \\    background: #a5b4fc;
    \\    animation: bounce 1.1s ease-in-out infinite;
    \\  }
    \\  .typing i:nth-child(2) { animation-delay: 0.15s; }
    \\  .typing i:nth-child(3) { animation-delay: 0.3s; }
    \\  @keyframes bounce { 0%, 60%, 100% { transform: translateY(0); opacity: 0.5; } 30% { transform: translateY(-5px); opacity: 1; } }
    \\  .chips {
    \\    display: flex; flex-wrap: wrap; gap: 8px;
    \\    padding: 0 20px 12px;
    \\  }
    \\  .chip {
    \\    padding: 7px 12px; border-radius: 999px;
    \\    font: inherit; font-size: 13px;
    \\    color: var(--muted);
    \\    background: rgba(255,255,255,0.04);
    \\    border: 1px solid var(--line);
    \\    cursor: pointer;
    \\    transition: color 0.15s, border-color 0.15s, background 0.15s;
    \\  }
    \\  .chip:hover { color: var(--ink); border-color: rgba(124, 92, 255, 0.6); background: rgba(124, 92, 255, 0.12); }
    \\  form {
    \\    display: flex; gap: 10px;
    \\    padding: 14px;
    \\    border-top: 1px solid var(--line);
    \\    background: rgba(6, 8, 18, 0.4);
    \\  }
    \\  input {
    \\    flex: 1; min-width: 0;
    \\    padding: 13px 16px;
    \\    border-radius: 12px;
    \\    border: 1px solid var(--line);
    \\    background: rgba(255,255,255,0.045);
    \\    color: inherit;
    \\    font: inherit; font-size: 15px;
    \\    outline: none;
    \\    transition: border-color 0.15s, box-shadow 0.15s;
    \\  }
    \\  input::placeholder { color: #6b7396; }
    \\  input:focus {
    \\    border-color: rgba(124, 92, 255, 0.75);
    \\    box-shadow: 0 0 0 3px rgba(124, 92, 255, 0.18);
    \\  }
    \\  button#send {
    \\    padding: 13px 22px;
    \\    border: 0; border-radius: 12px;
    \\    font: inherit; font-size: 15px; font-weight: 600;
    \\    color: #fff; cursor: pointer;
    \\    background: linear-gradient(135deg, var(--violet), #3b82f6 55%, var(--cyan));
    \\    box-shadow: 0 8px 24px rgba(90, 90, 255, 0.35);
    \\    transition: transform 0.15s, filter 0.15s, opacity 0.15s;
    \\  }
    \\  button#send:hover:not(:disabled) { transform: translateY(-1px); filter: brightness(1.1); }
    \\  button#send:active:not(:disabled) { transform: translateY(0); }
    \\  button#send:disabled { opacity: 0.55; cursor: default; }
    \\  @media (max-width: 560px) {
    \\    .app { padding: 10px; gap: 10px; }
    \\    .msg { max-width: 90%; }
    \\    .badge { display: none; }
    \\  }
    \\</style>
    \\</head>
    \\<body>
    \\<div class="app">
    \\  <header>
    \\    <div class="logo">gx</div>
    \\    <div class="titles">
    \\      <h1><span>gx_ai</span> local chat</h1>
    \\      <span class="hint">Hand-written science and general facts. No internet.</span>
    \\    </div>
    \\    <span class="badge">local · offline</span>
    \\  </header>
    \\  <div class="chat">
    \\    <div id="log"><div class="msg bot">Hello! Ask me a simple science or general question.</div></div>
    \\    <div class="chips" id="chips">
    \\      <button class="chip" type="button">Why is the sky blue?</button>
    \\      <button class="chip" type="button">What is DNA?</button>
    \\      <button class="chip" type="button">What is gravity?</button>
    \\      <button class="chip" type="button">How many planets are in the solar system?</button>
    \\    </div>
    \\    <form id="form">
    \\      <input id="q" autocomplete="off" placeholder="Ask a question..." autofocus>
    \\      <button id="send" type="submit">Send</button>
    \\    </form>
    \\  </div>
    \\</div>
    \\<script>
    \\const log = document.getElementById('log');
    \\const form = document.getElementById('form');
    \\const input = document.getElementById('q');
    \\const send = document.getElementById('send');
    \\const chips = document.getElementById('chips');
    \\function add(role, text) {
    \\  const el = document.createElement('div');
    \\  el.className = 'msg ' + role;
    \\  el.textContent = text;
    \\  log.appendChild(el);
    \\  log.scrollTop = log.scrollHeight;
    \\  return el;
    \\}
    \\function showTyping() {
    \\  const el = document.createElement('div');
    \\  el.className = 'msg bot typing';
    \\  el.innerHTML = '<i></i><i></i><i></i>';
    \\  log.appendChild(el);
    \\  log.scrollTop = log.scrollHeight;
    \\  return el;
    \\}
    \\async function ask(question) {
    \\  add('user', question);
    \\  send.disabled = true;
    \\  const typing = showTyping();
    \\  try {
    \\    const res = await fetch('/v1/chat/completions', {
    \\      method: 'POST',
    \\      headers: { 'Content-Type': 'application/json' },
    \\      body: JSON.stringify({ model: 'gx_ai-local', messages: [{ role: 'user', content: question }] }),
    \\    });
    \\    const data = await res.json();
    \\    const text = data.choices?.[0]?.message?.content || data.error?.message || 'No answer.';
    \\    typing.remove();
    \\    add('bot', text);
    \\  } catch (err) {
    \\    typing.remove();
    \\    add('bot', 'Request failed: ' + err);
    \\  } finally {
    \\    send.disabled = false;
    \\    input.focus();
    \\  }
    \\}
    \\form.addEventListener('submit', (event) => {
    \\  event.preventDefault();
    \\  const question = input.value.trim();
    \\  if (!question) return;
    \\  input.value = '';
    \\  ask(question);
    \\});
    \\chips.addEventListener('click', (event) => {
    \\  const chip = event.target.closest('.chip');
    \\  if (!chip || send.disabled) return;
    \\  ask(chip.textContent.trim());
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

    const json = try buildChatResponse(arena, "gx_ai-local", "Say \"hi\"\nnow");
    try std.testing.expect(std.mem.find(u8, json, "\\\"hi\\\"\\nnow") != null);

    var parsed = try std.json.parseFromSlice(std.json.Value, arena, json, .{});
    defer parsed.deinit();
    const choices = parsed.value.object.get("choices").?;
    const message = choices.array.items[0].object.get("message").?;
    try std.testing.expectEqualStrings("Say \"hi\"\nnow", message.object.get("content").?.string);
}

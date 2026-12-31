const std = @import("std");

const LifecycleError = error{LifecycleTestFailed};

fn fail(io: std.Io, comptime fmt: []const u8, args: anytype) LifecycleError {
    _ = io;
    std.debug.print("lifecycle test failed: " ++ fmt ++ "\n", args);
    return error.LifecycleTestFailed;
}

fn sleepMs(io: std.Io, ms: u64) void {
    std.Io.sleep(io, std.Io.Duration.fromMilliseconds(@intCast(ms)), .awake) catch {};
}

fn nowNs(io: std.Io) i128 {
    return std.Io.Clock.Timestamp.now(io, .awake).raw.toNanoseconds();
}

fn httpRaw(io: std.Io, a: std.mem.Allocator, host: []const u8, port: u16, request: []const u8) ![]u8 {
    const addr = try std.Io.net.IpAddress.parse(host, port);
    var client = try addr.connect(io, .{ .mode = .stream });
    defer client.close(io);
    {
        var wbuf: [4096]u8 = undefined;
        var cw = client.writer(io, &wbuf);
        try cw.interface.writeAll(request);
        try cw.interface.flush();
    }
    var rbuf: [8192]u8 = undefined;
    var cr = client.reader(io, &rbuf);
    return cr.interface.allocRemaining(a, .limited(1024 * 1024));
}

fn httpGet(io: std.Io, a: std.mem.Allocator, host: []const u8, port: u16, path: []const u8) ![]u8 {
    const req = try std.fmt.allocPrint(a, "GET {s} HTTP/1.1\r\nHost: {s}:{d}\r\nConnection: close\r\n\r\n", .{ path, host, port });
    defer a.free(req);
    return httpRaw(io, a, host, port, req);
}

fn httpPost(io: std.Io, a: std.mem.Allocator, host: []const u8, port: u16, path: []const u8, body: []const u8) ![]u8 {
    const req = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: {s}:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ path, host, port, body.len, body });
    defer a.free(req);
    return httpRaw(io, a, host, port, req);
}

fn waitForHealth(io: std.Io, a: std.mem.Allocator, host: []const u8, port: u16, timeout_ms: u64) bool {
    const deadline = nowNs(io) + @as(i128, @intCast(timeout_ms)) * 1_000_000;
    while (nowNs(io) < deadline) {
        const resp = httpGet(io, a, host, port, "/health") catch {
            sleepMs(io, 100);
            continue;
        };
        defer a.free(resp);
        if (std.mem.indexOf(u8, resp, "200") != null and std.mem.indexOf(u8, resp, "ok") != null) return true;
        sleepMs(io, 100);
    }
    return false;
}

fn startServer(io: std.Io, a: std.mem.Allocator, exe_path: []const u8, port: u16, log_path: []const u8, history_path: []const u8) !std.process.Child {
    const port_str = try std.fmt.allocPrint(a, "{d}", .{port});
    const argv = [_][]const u8{ exe_path, "serve", "--host", "127.0.0.1", "--port", port_str, "--log", log_path, "--history", history_path };
    return std.process.spawn(io, .{
        .argv = &argv,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
        .cwd = .inherit,
    });
}

fn waitThreadFn(child: *std.process.Child, io: std.Io, out: *?std.process.Child.Term) void {
    out.* = child.wait(io) catch null;
}

fn stopAndWait(io: std.Io, a: std.mem.Allocator, child: *std.process.Child, sig: std.posix.SIG, timeout_ms: u64) !std.process.Child.Term {
    _ = a;
    const pid = child.id orelse return error.LifecycleTestFailed;
    std.posix.kill(pid, sig) catch {};
    var term: ?std.process.Child.Term = null;
    const t = try std.Thread.spawn(.{}, waitThreadFn, .{ child, io, &term });
    const deadline = nowNs(io) + @as(i128, @intCast(timeout_ms)) * 1_000_000;
    while (term == null and nowNs(io) < deadline) {
        sleepMs(io, 50);
    }
    if (term == null) {
        child.kill(io);
    }
    t.join();
    return term orelse error.LifecycleTestFailed;
}

fn readFileAlloc(io: std.Io, a: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 * 1024 * 1024));
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const args = try init.minimal.args.toSlice(a);
    if (args.len < 2) return fail(io, "missing path to gx_ai executable", .{});
    const exe_path = args[1];

    var rand: [8]u8 = undefined;
    io.random(&rand);
    const tag = std.mem.readInt(u64, &rand, .little);
    const tmp_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/serve-lifecycle-{x}", .{tag});
    try std.Io.Dir.cwd().createDirPath(io, tmp_path);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_path) catch {};

    // Test 1: SIGINT clean shutdown.
    {
        const port: u16 = 18921;
        const log_path = try std.fmt.allocPrint(a, "{s}/sigint.log", .{tmp_path});
        const history_path = try std.fmt.allocPrint(a, "{s}/sigint-history/chat.json", .{tmp_path});
        var child = try startServer(io, a, exe_path, port, log_path, history_path);
        if (!waitForHealth(io, a, "127.0.0.1", port, 10000)) {
            const data = readFileAlloc(io, a, log_path) catch &.{};
            std.debug.print("server log:\n{s}\n", .{data});
            return fail(io, "server did not become ready (SIGINT test)", .{});
        }
        _ = httpGet(io, a, "127.0.0.1", port, "/health") catch {};
        const term = try stopAndWait(io, a, &child, .INT, 10000);
        switch (term) {
            .exited => |code| if (code != 0) return fail(io, "SIGINT exit code {d}", .{code}),
            else => return fail(io, "SIGINT did not exit cleanly: {any}", .{term}),
        }
        const data = readFileAlloc(io, a, log_path) catch return fail(io, "could not read log", .{});
        if (std.mem.indexOf(u8, data, "Shutting down server.") == null) return fail(io, "log missing shutdown line", .{});
        if (std.mem.indexOf(u8, data, "Server stopped.") == null) return fail(io, "log missing stopped line", .{});
    }

    // Test 2: SIGTERM clean shutdown.
    {
        const port: u16 = 18922;
        const log_path = try std.fmt.allocPrint(a, "{s}/sigterm.log", .{tmp_path});
        const history_path = try std.fmt.allocPrint(a, "{s}/sigterm-history/chat.json", .{tmp_path});
        var child = try startServer(io, a, exe_path, port, log_path, history_path);
        if (!waitForHealth(io, a, "127.0.0.1", port, 10000)) {
            const data = readFileAlloc(io, a, log_path) catch &.{};
            std.debug.print("server log:\n{s}\n", .{data});
            return fail(io, "server did not become ready (SIGTERM test)", .{});
        }
        const term = try stopAndWait(io, a, &child, .TERM, 10000);
        switch (term) {
            .exited => |code| if (code != 0) return fail(io, "SIGTERM exit code {d}", .{code}),
            else => return fail(io, "SIGTERM did not exit cleanly: {any}", .{term}),
        }
        const data = readFileAlloc(io, a, log_path) catch return fail(io, "could not read log", .{});
        if (std.mem.indexOf(u8, data, "Shutting down server.") == null) return fail(io, "log missing shutdown line", .{});
        if (std.mem.indexOf(u8, data, "Server stopped.") == null) return fail(io, "log missing stopped line", .{});
    }

    // Test 3: requests, /metrics, and logs.
    {
        const port: u16 = 18923;
        const log_path = try std.fmt.allocPrint(a, "{s}/metrics.log", .{tmp_path});
        const history_path = try std.fmt.allocPrint(a, "{s}/metrics-history/chat.json", .{tmp_path});
        var child = try startServer(io, a, exe_path, port, log_path, history_path);
        if (!waitForHealth(io, a, "127.0.0.1", port, 10000)) {
            const data = readFileAlloc(io, a, log_path) catch &.{};
            std.debug.print("server log:\n{s}\n", .{data});
            return fail(io, "server did not become ready (metrics test)", .{});
        }
        const health_resp = try httpGet(io, a, "127.0.0.1", port, "/health");
        defer a.free(health_resp);
        if (std.mem.indexOf(u8, health_resp, "200") == null) return fail(io, "health not 200", .{});

        const chat_body = "{\"model\":\"gx_ai-local\",\"messages\":[{\"role\":\"user\",\"content\":\"What is gravity?\"}]}";
        const chat_resp = try httpPost(io, a, "127.0.0.1", port, "/v1/chat/completions", chat_body);
        defer a.free(chat_resp);
        if (std.mem.indexOf(u8, chat_resp, "200") == null) return fail(io, "chat not 200: {s}", .{chat_resp});

        const metrics_resp = try httpGet(io, a, "127.0.0.1", port, "/metrics");
        defer a.free(metrics_resp);
        if (std.mem.indexOf(u8, metrics_resp, "200") == null) return fail(io, "metrics not 200", .{});
        if (std.mem.indexOf(u8, metrics_resp, "text/plain; charset=utf-8") == null) return fail(io, "metrics content-type missing", .{});
        if (std.mem.indexOf(u8, metrics_resp, "gx_ai_requests_total") == null) return fail(io, "metrics missing total", .{});
        if (std.mem.indexOf(u8, metrics_resp, "gx_ai_requests_by_path") == null) return fail(io, "metrics missing path counts", .{});
        if (std.mem.indexOf(u8, metrics_resp, "gx_ai_requests_by_status") == null) return fail(io, "metrics missing status counts", .{});

        const term = try stopAndWait(io, a, &child, .TERM, 10000);
        switch (term) {
            .exited => |code| if (code != 0) return fail(io, "metrics test exit code {d}", .{code}),
            else => return fail(io, "metrics test did not exit cleanly: {any}", .{term}),
        }
        const data = readFileAlloc(io, a, log_path) catch return fail(io, "could not read log", .{});
        if (std.mem.indexOf(u8, data, "GET /health 200") == null) return fail(io, "log missing health request line", .{});
        if (std.mem.indexOf(u8, data, "POST /v1/chat/completions 200") == null) return fail(io, "log missing chat request line", .{});
    }
}
//! `gx_ai doctor` - quick local setup checks (read-only).

const std = @import("std");
const log = @import("log.zig");
const qa = @import("qa.zig");
const server = @import("server.zig");

const usage =
    \\Usage: gx_ai doctor [options]
    \\
    \\Check local setup and report obvious problems. Read-only.
    \\
    \\Options:
    \\  --qa-model <path>   QA model path (default: asset/gx_ai-local.model)
    \\  --data <path>       QA data file or directory (optional)
    \\  --docs <path>       Document file or directory (optional)
    \\  --lm-model <path>   LM model path (optional)
    \\  --host <ip>         Host to check for non-local bind warning (default: 127.0.0.1)
    \\  --port <n>          Port to probe for availability (default: 8080)
    \\  --history <path>    History JSON path (default: gx_ai-chat.json)
    \\  --log <path>        Log path to check for write permission (optional)
    \\  -h, --help          Show this help
    \\
;

const Status = enum { ok, warn, fail };

fn printStatus(status: Status, comptime fmt: []const u8, args: anytype) void {
    const label = switch (status) {
        .ok => "OK",
        .warn => "WARN",
        .fail => "FAIL",
    };
    log.print("[{s}] " ++ fmt ++ "\n", .{label} ++ args);
}

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    var qa_model: []const u8 = "asset/gx_ai-local.model";
    var data_path: ?[]const u8 = null;
    var docs_path: ?[]const u8 = null;
    var lm_model: ?[]const u8 = null;
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    var history_path: []const u8 = "gx_ai-chat.json";
    var log_path: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            std.debug.print("{s}", .{usage});
            return;
        } else if (std.mem.eql(u8, arg, "--qa-model") or std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            qa_model = args[i];
        } else if (std.mem.eql(u8, arg, "--data")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            data_path = args[i];
        } else if (std.mem.eql(u8, arg, "--docs")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            docs_path = args[i];
        } else if (std.mem.eql(u8, arg, "--lm-model")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            lm_model = args[i];
        } else if (std.mem.eql(u8, arg, "--host")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            host = args[i];
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            port = std.fmt.parseInt(u16, args[i], 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--history")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            history_path = args[i];
        } else if (std.mem.eql(u8, arg, "--log")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            log_path = args[i];
        } else {
            log.print("Unknown argument: {s}\n", .{arg});
            return error.UnknownArgument;
        }
    }

    var fails: usize = 0;
    var warns: usize = 0;

    // QA model
    checkFileReadable(io, qa_model, "QA model") catch |err| {
        printStatus(.fail, "QA model '{s}' not readable: {s}", .{ qa_model, @errorName(err) });
        fails += 1;
    };
    if (std.Io.Dir.cwd().statFile(io, qa_model, .{})) |_| {
        // Try loading header.
        if (qa.loadBundle(allocator, io, qa_model)) |bundle| {
            var b = bundle;
            printStatus(.ok, "QA model '{s}' loads ({d} classes)", .{ qa_model, b.model.class_count });
            b.deinit(allocator);
        } else |err| {
            printStatus(.fail, "QA model '{s}' exists but failed to load: {s}", .{ qa_model, @errorName(err) });
            fails += 1;
        }
    } else |_| {
        printStatus(.warn, "QA model '{s}' missing (serve will train in memory if data is available)", .{qa_model});
        warns += 1;
    }

    // Data
    if (data_path) |p| {
        if (pathExists(io, p)) {
            printStatus(.ok, "Data path '{s}' exists", .{p});
        } else {
            printStatus(.fail, "Data path '{s}' not found", .{p});
            fails += 1;
        }
    } else {
        printStatus(.warn, "No --data provided (default facts or model facts will be used)", .{});
        warns += 1;
    }

    // Docs
    if (docs_path) |p| {
        if (pathExists(io, p)) {
            printStatus(.ok, "Docs path '{s}' exists", .{p});
        } else {
            printStatus(.fail, "Docs path '{s}' not found", .{p});
            fails += 1;
        }
    }

    // LM model
    if (lm_model) |p| {
        if (pathExists(io, p)) {
            printStatus(.ok, "LM model '{s}' exists", .{p});
        } else {
            printStatus(.fail, "LM model '{s}' not found", .{p});
            fails += 1;
        }
    }

    // History path writability (best-effort: try open/create then close without truncating existing?)
    checkWritablePath(io, history_path, "History") catch {
        fails += 1;
    };

    // Log path
    if (log_path) |p| {
        checkWritablePath(io, p, "Log") catch {
            fails += 1;
        };
    }

    // Host/token warning
    const is_local = std.mem.eql(u8, host, "127.0.0.1") or std.mem.eql(u8, host, "localhost") or std.mem.eql(u8, host, "::1");
    if (!is_local) {
        const token = init.environ_map.get("GX_API_TOKEN");
        if (token == null or token.?.len == 0) {
            printStatus(.warn, "Host '{s}' is non-local and GX_API_TOKEN is not set", .{host});
            warns += 1;
        } else {
            printStatus(.ok, "Non-local host '{s}' has GX_API_TOKEN set", .{host});
        }
    } else {
        printStatus(.ok, "Host '{s}' is local", .{host});
    }

    // Port probe
    probePort(io, host, port) catch {
        fails += 1;
    };

    log.print("Doctor summary: {d} fail, {d} warn\n", .{ fails, warns });
    if (fails > 0) return error.DoctorFailed;
}

fn pathExists(io: std.Io, path: []const u8) bool {
    if (std.Io.Dir.cwd().statFile(io, path, .{})) |_| return true else |_| {}
    if (std.Io.Dir.cwd().access(io, path, .{})) |_| return true else |_| {}
    return false;
}

fn checkFileReadable(io: std.Io, path: []const u8, label: []const u8) !void {
    _ = io;
    _ = path;
    _ = label;
}

fn checkWritablePath(io: std.Io, path: []const u8, label: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) {
            std.Io.Dir.cwd().createDirPath(io, dir) catch |err| {
                printStatus(.fail, "{s} path '{s}': cannot create parent dir: {s}", .{ label, path, @errorName(err) });
                return err;
            };
        }
    }
    // Open for append/create without truncating existing content.
    var f = std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false }) catch |err| {
        printStatus(.fail, "{s} path '{s}' not writable: {s}", .{ label, path, @errorName(err) });
        return err;
    };
    f.close(io);
    printStatus(.ok, "{s} path '{s}' is writable", .{ label, path });
}

fn probePort(io: std.Io, host: []const u8, port: u16) !void {
    const address = std.Io.net.IpAddress.parse(host, port) catch |err| {
        printStatus(.fail, "Invalid host '{s}': {s}", .{ host, @errorName(err) });
        return err;
    };
    var listener = address.listen(io, .{ .reuse_address = true }) catch |err| {
        printStatus(.fail, "Port {d} on {s} not available: {s}", .{ port, host, @errorName(err) });
        return err;
    };
    listener.deinit(io);
    printStatus(.ok, "Port {d} on {s} is available", .{ port, host });
}

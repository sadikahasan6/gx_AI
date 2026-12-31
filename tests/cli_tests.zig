const std = @import("std");

const HelpCheck = struct {
    args: []const []const u8,
    required: []const []const u8,
};

const help_checks = [_]HelpCheck{
    .{
        .args = &.{"--help"},
        .required = &.{ "Usage:", "train-qa", "serve", "eval", "bench" },
    },
    .{
        .args = &.{ "init", "--help" },
        .required = &.{"Usage: gx_ai init"},
    },
    .{
        .args = &.{ "train-qa", "--help" },
        .required = &.{ "--data", "--out", "--log" },
    },
    .{
        .args = &.{ "serve", "--help" },
        .required = &.{ "--host", "--port", "--qa-model", "--data", "--docs", "--log" },
    },
    .{
        .args = &.{ "train-lm", "--help" },
        .required = &.{ "--corpus", "--log", "--export-ternary", "--budget-mb" },
    },
    .{
        .args = &.{ "rlm", "--help" },
        .required = &.{ "--corpus", "--save", "--log" },
    },
    .{
        .args = &.{ "merge", "--help" },
        .required = &.{ "--qa", "--out", "--log" },
    },
    .{
        .args = &.{ "qa-merge", "--help" },
        .required = &.{ "--out", "--in", "--log" },
    },
    .{
        .args = &.{ "eval", "--help" },
        .required = &.{ "--qa-model", "--set", "--min-fallback", "--log" },
    },
    .{
        .args = &.{ "bench", "--help" },
        .required = &.{ "--qa-model", "--set", "--lm-model", "--serve-requests", "--runs", "--baseline", "--save-baseline", "--log" },
    },
};

fn fail(io: std.Io, comptime fmt: []const u8, args: anytype) error{CliTestFailed} {
    _ = io;
    std.debug.print("cli test failed: " ++ fmt ++ "\n", args);
    return error.CliTestFailed;
}

fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn hasTimestampPrefix(line: []const u8) bool {
    if (line.len < 22) return false;
    const fixed = [_]u8{
        '[', 0, 0, 0, 0, '-', 0, 0, '-', 0, 0, ' ', 0, 0, ':', 0, 0, ':', 0, 0, ']', ' ',
    };
    for (fixed, 0..) |ch, idx| {
        if (ch == 0) {
            if (!isDigit(line[idx])) return false;
        } else if (line[idx] != ch) {
            return false;
        }
    }
    return true;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const args = try init.minimal.args.toSlice(a);
    if (args.len < 2) return fail(io, "missing path to gx_ai executable", .{});
    const exe_path = args[1];

    for (help_checks) |check| {
        var argv_buf: [4][]const u8 = undefined;
        argv_buf[0] = exe_path;
        for (check.args, 0..) |arg, idx| argv_buf[idx + 1] = arg;
        const argv = argv_buf[0 .. check.args.len + 1];

        const result = std.process.run(a, io, .{ .argv = argv }) catch |err| {
            return fail(io, "could not run {s} {s}: {s}", .{ exe_path, check.args[0], @errorName(err) });
        };
        switch (result.term) {
            .exited => |code| {
                if (code != 0) return fail(io, "{s} exited with code {d}\nstdout:\n{s}\nstderr:\n{s}", .{ check.args[0], code, result.stdout, result.stderr });
            },
            else => return fail(io, "{s} did not exit normally\nstderr:\n{s}", .{ check.args[0], result.stderr }),
        }
        if (result.stderr.len != 0) return fail(io, "{s} --help wrote to stderr:\n{s}", .{ check.args[0], result.stderr });
        if (std.mem.indexOf(u8, result.stdout, "Usage") == null) {
            return fail(io, "{s} --help has no usage text:\n{s}", .{ check.args[0], result.stdout });
        }
        if (std.mem.startsWith(u8, result.stdout, "[")) {
            return fail(io, "{s} --help has a log timestamp prefix:\n{s}", .{ check.args[0], result.stdout });
        }
        for (check.required) |needle| {
            if (std.mem.indexOf(u8, result.stdout, needle) == null) {
                return fail(io, "{s} --help is missing {s}\nstdout:\n{s}", .{ check.args[0], needle, result.stdout });
            }
        }
    }

    var rand: [8]u8 = undefined;
    io.random(&rand);
    const tag = std.mem.readInt(u64, &rand, .little);
    const tmp_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/cli-tests-{x}", .{tag});
    try std.Io.Dir.cwd().createDirPath(io, tmp_path);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_path) catch {};
    const model_path = try std.fmt.allocPrint(a, "{s}/sahar.model", .{tmp_path});
    const log_path = try std.fmt.allocPrint(a, "{s}/cli.log", .{tmp_path});

    const log_args = [_][]const u8{
        exe_path,
        "train-qa",
        "--data",
        "examples/sahar/sahar.json",
        "--out",
        model_path,
        "--log",
        log_path,
    };
    const result = std.process.run(a, io, .{ .argv = &log_args }) catch |err| {
        return fail(io, "could not run train-qa with --log: {s}", .{@errorName(err)});
    };
    switch (result.term) {
        .exited => |code| {
            if (code != 0) return fail(io, "train-qa --log exited with code {d}\nstdout:\n{s}\nstderr:\n{s}", .{ code, result.stdout, result.stderr });
        },
        else => return fail(io, "train-qa --log did not exit normally\nstderr:\n{s}", .{result.stderr}),
    }

    const data = std.Io.Dir.cwd().readFileAlloc(io, log_path, a, .limited(4 * 1024 * 1024)) catch |err| {
        return fail(io, "could not read --log file {s}: {s}", .{ log_path, @errorName(err) });
    };
    if (data.len == 0) return fail(io, "--log file is empty", .{});
    if (std.mem.indexOf(u8, data, "Training local model") == null) {
        return fail(io, "--log file does not contain server command output:\n{s}", .{data});
    }
    var line_it = std.mem.splitScalar(u8, data, '\n');
    var lines: usize = 0;
    while (line_it.next()) |line| {
        if (line.len == 0) continue;
        lines += 1;
        if (!hasTimestampPrefix(line)) return fail(io, "--log line has no UTC timestamp: {s}", .{line});
    }
    if (lines == 0) return fail(io, "--log file has no log lines", .{});
}

//! Shared terminal/file logger.
//! Terminal log lines start with a UTC date and time.

const std = @import("std");

var mutex: std.Io.Mutex = .init;
var active_io: ?std.Io = null;
var log_file: ?std.Io.File = null;

const CivilDate = struct { year: i64, month: u8, day: u8 };

fn civilFromDays(days: i64) CivilDate {
    const z = days + 719468;
    const era = @divFloor(z, 146097);
    const doe = z - era * 146097;
    const yoe = @divFloor(doe - @divFloor(doe, 1460) + @divFloor(doe, 36524) - @divFloor(doe, 146096), 365);
    const y = yoe + era * 400;
    const doy = doe - (365 * yoe + @divFloor(yoe, 4) - @divFloor(yoe, 100));
    const mp = @divFloor(5 * doy + 2, 153);
    const d = doy - @divFloor(153 * mp + 2, 5) + 1;
    const m = mp + (if (mp < 10) @as(i64, 3) else -9);
    return .{
        .year = y + (if (m <= 2) @as(i64, 1) else 0),
        .month = @intCast(m),
        .day = @intCast(d),
    };
}

/// Format the current UTC time as "YYYY-MM-DD HH:MM:SS".
pub fn formatTimestamp(buf: *[19]u8, io: std.Io) []const u8 {
    const ns = std.Io.Clock.Timestamp.now(io, .real).raw.toNanoseconds();
    const secs: i64 = @intCast(@divFloor(ns, 1_000_000_000));
    const days: i64 = @divFloor(secs, 86400);
    const day_secs: i64 = @mod(secs, 86400);
    const d = civilFromDays(days);
    const year: u32 = @intCast(d.year);
    const month: u32 = d.month;
    const day: u32 = d.day;
    const hh: u32 = @intCast(@divTrunc(day_secs, 3600));
    const mm: u32 = @intCast(@divTrunc(@mod(day_secs, 3600), 60));
    const ss: u32 = @intCast(@mod(day_secs, 60));
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2} {d:0>2}:{d:0>2}:{d:0>2}", .{ year, month, day, hh, mm, ss }) catch "";
}

/// Start logging. When `path` is set, also write log lines to that file.
pub fn init(io: std.Io, path: ?[]const u8) !void {
    if (log_file) |f| {
        if (active_io) |old_io| f.close(old_io);
        log_file = null;
    }
    active_io = io;
    if (path) |p| {
        if (std.fs.path.dirname(p)) |dir| {
            if (dir.len > 0) std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        }
        log_file = try std.Io.Dir.cwd().createFile(io, p, .{ .truncate = true });
    }
}

pub fn deinit() void {
    if (log_file) |f| {
        if (active_io) |io| f.close(io);
        log_file = null;
    }
    active_io = null;
}

/// Print one log line to stderr and to the log file, with a UTC date/time prefix.
pub fn print(comptime fmt: []const u8, args: anytype) void {
    const io_opt = active_io;
    if (io_opt == null) {
        std.debug.print(fmt, args);
        return;
    }
    const io = io_opt.?;
    mutex.lock(io) catch return;
    defer mutex.unlock(io);

    var ts_buf: [19]u8 = undefined;
    const ts = formatTimestamp(&ts_buf, io);
    const line = std.fmt.allocPrint(std.heap.page_allocator, "[{s}] " ++ fmt, .{ts} ++ args) catch return;
    defer std.heap.page_allocator.free(line);

    std.debug.print("{s}", .{line});
    if (log_file) |f| {
        f.writeStreamingAll(io, line) catch {};
    }
}

test "logger writes timestamped lines to a file" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir = path_buf[0..dir_len];
    const path = try std.fs.path.join(a, &.{ dir, "logs", "gx.log" });
    defer a.free(path);

    try init(io, path);
    defer deinit();
    print("hello {d}\n", .{7});

    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4096));
    defer a.free(data);
    try std.testing.expectEqual(@as(usize, 30), data.len);
    try std.testing.expectEqual(@as(u8, '['), data[0]);
    try std.testing.expectEqual(@as(u8, '-'), data[5]);
    try std.testing.expectEqual(@as(u8, '-'), data[8]);
    try std.testing.expectEqual(@as(u8, ' '), data[11]);
    try std.testing.expectEqual(@as(u8, ':'), data[14]);
    try std.testing.expectEqual(@as(u8, ':'), data[17]);
    try std.testing.expectEqual(@as(u8, ']'), data[20]);
    try std.testing.expect(std.mem.endsWith(u8, data, "] hello 7\n"));
}

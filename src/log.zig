//! Shared terminal/file logger.
//! Terminal log lines start with a UTC date and time.

const std = @import("std");

const default_rotate_limit_bytes: u64 = 10 * 1024 * 1024;

var mutex: std.Io.Mutex = .init;
var active_io: ?std.Io = null;
var active_path: ?[]u8 = null;
var log_file: ?std.Io.File = null;
var log_file_size: u64 = 0;
var rotate_limit_bytes: u64 = default_rotate_limit_bytes;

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

fn closeFile() void {
    if (log_file) |f| {
        if (active_io) |io| f.close(io);
        log_file = null;
    }
    log_file_size = 0;
}

fn closeState() void {
    closeFile();
    if (active_path) |p| {
        std.heap.page_allocator.free(p);
        active_path = null;
    }
    active_io = null;
}

fn openLogFile(io: std.Io, path: []const u8) !void {
    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false });
    errdefer file.close(io);
    const st = try file.stat(io);
    log_file = file;
    log_file_size = st.size;
}

fn rotateLog(io: std.Io) void {
    const path = active_path orelse return;
    closeFile();
    const backup = std.fmt.allocPrint(std.heap.page_allocator, "{s}.1", .{path}) catch {
        openLogFile(io, path) catch {};
        return;
    };
    defer std.heap.page_allocator.free(backup);
    const cwd = std.Io.Dir.cwd();
    // Windows does not replace an existing file on rename, so delete it first.
    cwd.deleteFile(io, backup) catch {};
    cwd.rename(path, cwd, backup, io) catch {};
    openLogFile(io, path) catch {};
}

/// Start logging. When `path` is set, append log lines to that file.
/// The file rotates at 10 MB and keeps one backup at `<path>.1`.
pub fn init(io: std.Io, path: ?[]const u8) !void {
    closeState();
    active_io = io;
    if (path) |p| {
        if (std.fs.path.dirname(p)) |dir| {
            if (dir.len > 0) std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        }
        const owned = std.heap.page_allocator.dupe(u8, p) catch |err| {
            active_io = null;
            return err;
        };
        active_path = owned;
        openLogFile(io, owned) catch |err| {
            closeState();
            return err;
        };
        if (log_file_size >= rotate_limit_bytes) rotateLog(io);
    }
}

pub fn deinit() void {
    if (active_io) |io| {
        mutex.lock(io) catch {
            closeState();
            return;
        };
        defer mutex.unlock(io);
        closeState();
    } else {
        closeState();
    }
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
    if (log_file_size >= rotate_limit_bytes) rotateLog(io);
    if (log_file) |f| {
        if (f.writePositionalAll(io, line, log_file_size)) |_| {
            log_file_size += line.len;
        } else |_| {}
        if (log_file_size >= rotate_limit_bytes) rotateLog(io);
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

test "logger appends across init cycles" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const path = try std.fs.path.join(a, &.{ path_buf[0..dir_len], "append.log" });
    defer a.free(path);

    try init(io, path);
    print("first line\n", .{});
    deinit();
    try init(io, path);
    defer deinit();
    print("second line\n", .{});

    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4096));
    defer a.free(data);
    const first = std.mem.indexOf(u8, data, "] first line\n") orelse return error.TestUnexpectedResult;
    const second = std.mem.indexOf(u8, data, "] second line\n") orelse return error.TestUnexpectedResult;
    try std.testing.expect(first < second);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, data, "\n"));
    try std.testing.expectEqual(@as(u8, '['), data[0]);
}

test "logger rotates at size limit and replaces backup" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const path = try std.fs.path.join(a, &.{ path_buf[0..dir_len], "rotate.log" });
    defer a.free(path);
    const backup = try std.fmt.allocPrint(a, "{s}.1", .{path});
    defer a.free(backup);

    const old_limit = rotate_limit_bytes;
    rotate_limit_bytes = 70;
    defer rotate_limit_bytes = old_limit;

    try init(io, path);
    defer deinit();
    print("line 1\n", .{});
    print("line 2\n", .{});
    print("line 3\n", .{});
    print("line 4\n", .{});
    print("line 5\n", .{});
    print("line 6\n", .{});

    const old_data = try std.Io.Dir.cwd().readFileAlloc(io, backup, a, .limited(4096));
    defer a.free(old_data);
    const current = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4096));
    defer a.free(current);
    try std.testing.expect(std.mem.indexOf(u8, old_data, "] line 4\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, old_data, "] line 6\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, old_data, "] line 3\n") == null);
    try std.testing.expectEqualStrings("", current);
}

test "logger rotates existing file on init" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const path = try std.fs.path.join(a, &.{ path_buf[0..dir_len], "init.log" });
    defer a.free(path);
    const backup = try std.fmt.allocPrint(a, "{s}.1", .{path});
    defer a.free(backup);

    const old_limit = rotate_limit_bytes;
    rotate_limit_bytes = 20;
    defer rotate_limit_bytes = old_limit;

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = "old content that is long enough" });
    try init(io, path);
    defer deinit();

    const old_data = try std.Io.Dir.cwd().readFileAlloc(io, backup, a, .limited(4096));
    defer a.free(old_data);
    try std.testing.expectEqualStrings("old content that is long enough", old_data);
    const current = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4096));
    defer a.free(current);
    try std.testing.expectEqualStrings("", current);
}

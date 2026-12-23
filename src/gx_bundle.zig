const std = @import("std");

const magic = "GXAI_BND1";

pub const Sections = struct {
    qa: []u8 = &.{},
    lm: []u8 = &.{},
    tok: []u8 = &.{},

    pub fn deinit(self: *Sections, allocator: std.mem.Allocator) void {
        if (self.qa.len > 0) allocator.free(self.qa);
        if (self.lm.len > 0) allocator.free(self.lm);
        if (self.tok.len > 0) allocator.free(self.tok);
    }
};

pub fn save(allocator: std.mem.Allocator, io: std.Io, path: []const u8, qa_path: ?[]const u8, lm_path: ?[]const u8, tok_path: ?[]const u8) !void {
    const qa_bytes: []u8 = if (qa_path) |p| try std.Io.Dir.cwd().readFileAlloc(io, p, allocator, .limited(64 * 1024 * 1024)) else &.{};
    defer if (qa_path != null) allocator.free(qa_bytes);
    const lm_bytes: []u8 = if (lm_path) |p| try std.Io.Dir.cwd().readFileAlloc(io, p, allocator, .limited(256 * 1024 * 1024)) else &.{};
    defer if (lm_path != null) allocator.free(lm_bytes);
    const tok_bytes: []u8 = if (tok_path) |p| try std.Io.Dir.cwd().readFileAlloc(io, p, allocator, .limited(32 * 1024 * 1024)) else &.{};
    defer if (tok_path != null) allocator.free(tok_bytes);

    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    var buffer: [8192]u8 = undefined;
    var fw = file.writer(io, &buffer);
    const w = &fw.interface;
    try w.writeAll(magic);
    var hdr: [12]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], @intCast(qa_bytes.len), .little);
    std.mem.writeInt(u32, hdr[4..8], @intCast(lm_bytes.len), .little);
    std.mem.writeInt(u32, hdr[8..12], @intCast(tok_bytes.len), .little);
    try w.writeAll(&hdr);
    if (qa_bytes.len > 0) try w.writeAll(qa_bytes);
    if (lm_bytes.len > 0) try w.writeAll(lm_bytes);
    if (tok_bytes.len > 0) try w.writeAll(tok_bytes);
    try w.flush();
}

pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Sections {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(300 * 1024 * 1024));
    defer allocator.free(data);
    if (data.len < magic.len + 12 or !std.mem.eql(u8, data[0..magic.len], magic)) return error.InvalidBundle;
    const qa_len: usize = std.mem.readInt(u32, data[magic.len..][0..4], .little);
    const lm_len: usize = std.mem.readInt(u32, data[magic.len + 4 ..][0..4], .little);
    const tok_len: usize = std.mem.readInt(u32, data[magic.len + 8 ..][0..4], .little);
    const off = magic.len + 12;
    if (off + qa_len + lm_len + tok_len != data.len) return error.InvalidBundle;

    var out: Sections = .{};
    errdefer out.deinit(allocator);
    if (qa_len > 0) out.qa = try allocator.dupe(u8, data[off .. off + qa_len]);
    if (lm_len > 0) out.lm = try allocator.dupe(u8, data[off + qa_len .. off + qa_len + lm_len]);
    if (tok_len > 0) out.tok = try allocator.dupe(u8, data[off + qa_len + lm_len .. off + qa_len + lm_len + tok_len]);
    return out;
}

pub fn writeTemp(allocator: std.mem.Allocator, io: std.Io, base_path: []const u8, suffix: []const u8, bytes: []const u8) ![]u8 {
    const tmp = try std.fmt.allocPrint(allocator, "{s}{s}", .{ base_path, suffix });
    errdefer allocator.free(tmp);
    var file = try std.Io.Dir.cwd().createFile(io, tmp, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
    return tmp;
}

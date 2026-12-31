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
    const qa_bytes: []u8 = if (qa_path) |p| try std.Io.Dir.cwd().readFileAlloc(io, p, allocator, .limited(1024 * 1024 * 1024)) else &.{};
    defer if (qa_path != null) allocator.free(qa_bytes);
    const lm_bytes: []u8 = if (lm_path) |p| try std.Io.Dir.cwd().readFileAlloc(io, p, allocator, .limited(256 * 1024 * 1024)) else &.{};
    defer if (lm_path != null) allocator.free(lm_bytes);
    const tok_bytes: []u8 = if (tok_path) |p| try std.Io.Dir.cwd().readFileAlloc(io, p, allocator, .limited(32 * 1024 * 1024)) else &.{};
    defer if (tok_path != null) allocator.free(tok_bytes);

    if (qa_bytes.len > std.math.maxInt(u32) or
        lm_bytes.len > std.math.maxInt(u32) or
        tok_bytes.len > std.math.maxInt(u32))
        return error.SectionTooLarge;

    var tmp_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const tmp_path = try std.fmt.bufPrint(&tmp_buf, "{s}.saving", .{path});
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    {
        var file = try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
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
    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
}

pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Sections {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(300 * 1024 * 1024));
    defer allocator.free(data);
    return loadFromBytes(allocator, data);
}

pub fn loadFromBytes(allocator: std.mem.Allocator, data: []const u8) !Sections {
    if (data.len < magic.len + 12 or !std.mem.eql(u8, data[0..magic.len], magic)) return error.InvalidBundle;
    const qa_len: usize = std.mem.readInt(u32, data[magic.len..][0..4], .little);
    const lm_len: usize = std.mem.readInt(u32, data[magic.len + 4 ..][0..4], .little);
    const tok_len: usize = std.mem.readInt(u32, data[magic.len + 8 ..][0..4], .little);
    const off = magic.len + 12;
    const qa_end = std.math.add(usize, off, qa_len) catch return error.InvalidBundle;
    const lm_end = std.math.add(usize, qa_end, lm_len) catch return error.InvalidBundle;
    const tok_end = std.math.add(usize, lm_end, tok_len) catch return error.InvalidBundle;
    if (tok_end != data.len) return error.InvalidBundle;

    var out: Sections = .{};
    errdefer out.deinit(allocator);
    if (qa_len > 0) out.qa = try allocator.dupe(u8, data[off..qa_end]);
    if (lm_len > 0) out.lm = try allocator.dupe(u8, data[qa_end..lm_end]);
    if (tok_len > 0) out.tok = try allocator.dupe(u8, data[lm_end..tok_end]);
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

test "gx_bundle rejects invalid headers and truncated sections" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.InvalidBundle, loadFromBytes(allocator, "short"));
    var bad: [magic.len + 12]u8 = @splat(0);
    @memcpy(bad[0..magic.len], magic);
    std.mem.writeInt(u32, bad[magic.len..][0..4], std.math.maxInt(u32), .little);
    std.mem.writeInt(u32, bad[magic.len + 4 ..][0..4], 10, .little);
    try std.testing.expectError(error.InvalidBundle, loadFromBytes(allocator, &bad));
}

test "gx_bundle save and load round trip keeps each section" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const dir = dir_buf[0..dir_len];

    const qa_p = try std.fs.path.join(a, &.{ dir, "qa.bin" });
    const lm_p = try std.fs.path.join(a, &.{ dir, "lm.bin" });
    const tok_p = try std.fs.path.join(a, &.{ dir, "tok.bin" });
    const out_p = try std.fs.path.join(a, &.{ dir, "combined.model" });
    const qa_data = "QA-section-bytes";
    const lm_data = "LM-section-bytes-0123456789";
    const tok_data = "TOK";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = qa_p, .data = qa_data });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = lm_p, .data = lm_data });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tok_p, .data = tok_data });

    // All three sections.
    try save(allocator, io, out_p, qa_p, lm_p, tok_p);
    var loaded = try load(allocator, io, out_p);
    defer loaded.deinit(allocator);
    try std.testing.expectEqualStrings(qa_data, loaded.qa);
    try std.testing.expectEqualStrings(lm_data, loaded.lm);
    try std.testing.expectEqualStrings(tok_data, loaded.tok);

    // No tokenizer section.
    try save(allocator, io, out_p, qa_p, lm_p, null);
    var no_tok = try load(allocator, io, out_p);
    defer no_tok.deinit(allocator);
    try std.testing.expectEqualStrings(qa_data, no_tok.qa);
    try std.testing.expectEqualStrings(lm_data, no_tok.lm);
    try std.testing.expectEqual(@as(usize, 0), no_tok.tok.len);

    // QA section only.
    try save(allocator, io, out_p, qa_p, null, null);
    var qa_only = try load(allocator, io, out_p);
    defer qa_only.deinit(allocator);
    try std.testing.expectEqualStrings(qa_data, qa_only.qa);
    try std.testing.expectEqual(@as(usize, 0), qa_only.lm.len);
    try std.testing.expectEqual(@as(usize, 0), qa_only.tok.len);
}

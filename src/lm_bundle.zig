const std = @import("std");
const BpeTokenizer = @import("bpe.zig").BpeTokenizer;
const LanguageModel = @import("lm.zig").LanguageModel;

const magic = "GXLM_BND1";

pub const Loaded = struct {
    model: LanguageModel,
    tok: ?BpeTokenizer = null,

    pub fn deinit(self: *Loaded) void {
        self.model.deinit();
        if (self.tok) |*t| t.deinit();
    }
};

pub fn save(allocator: std.mem.Allocator, io: std.Io, path: []const u8, model: *const LanguageModel, tok: ?*const BpeTokenizer) !void {
    // write parts to temp files then bundle
    const tok_tmp = try std.fmt.allocPrint(allocator, "{s}.tok.tmp", .{path});
    defer allocator.free(tok_tmp);
    const model_tmp = try std.fmt.allocPrint(allocator, "{s}.model.tmp", .{path});
    defer allocator.free(model_tmp);

    var tok_bytes: []u8 = &.{};
    if (tok) |t| {
        try t.save(io, tok_tmp);
        tok_bytes = try std.Io.Dir.cwd().readFileAlloc(io, tok_tmp, allocator, .limited(32 * 1024 * 1024));
        std.Io.Dir.cwd().deleteFile(io, tok_tmp) catch {};
    }
    defer if (tok_bytes.len > 0) allocator.free(tok_bytes);

    try model.save(io, model_tmp);
    const model_bytes = try std.Io.Dir.cwd().readFileAlloc(io, model_tmp, allocator, .limited(256 * 1024 * 1024));
    defer allocator.free(model_bytes);
    std.Io.Dir.cwd().deleteFile(io, model_tmp) catch {};

    var file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buffer: [8192]u8 = undefined;
    var fw = file.writer(io, &buffer);
    const w = &fw.interface;
    try w.writeAll(magic);
    var hdr: [8]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], @intCast(tok_bytes.len), .little);
    std.mem.writeInt(u32, hdr[4..8], @intCast(model_bytes.len), .little);
    try w.writeAll(&hdr);
    if (tok_bytes.len > 0) try w.writeAll(tok_bytes);
    try w.writeAll(model_bytes);
    try w.flush();
}

pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Loaded {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(256 * 1024 * 1024));
    defer allocator.free(data);
    if (data.len < magic.len + 8 or !std.mem.eql(u8, data[0..magic.len], magic)) return error.InvalidBundle;
    const tok_len: usize = std.mem.readInt(u32, data[magic.len..][0..4], .little);
    const model_len: usize = std.mem.readInt(u32, data[magic.len + 4 ..][0..4], .little);
    const off = magic.len + 8;
    if (off + tok_len + model_len != data.len) return error.InvalidBundle;

    // write parts to temp files to reuse existing loaders
    const tok_tmp = try std.fmt.allocPrint(allocator, "{s}.tok.tmp.load", .{path});
    defer allocator.free(tok_tmp);
    const model_tmp = try std.fmt.allocPrint(allocator, "{s}.model.tmp.load", .{path});
    defer allocator.free(model_tmp);

    var tok: ?BpeTokenizer = null;
    if (tok_len > 0) {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tok_tmp, .data = data[off .. off + tok_len] });
        tok = try BpeTokenizer.load(allocator, io, tok_tmp);
        std.Io.Dir.cwd().deleteFile(io, tok_tmp) catch {};
    }
    errdefer if (tok) |*t| t.deinit();

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = model_tmp, .data = data[off + tok_len .. off + tok_len + model_len] });
    const model = try LanguageModel.load(allocator, io, model_tmp);
    std.Io.Dir.cwd().deleteFile(io, model_tmp) catch {};
    return .{ .model = model, .tok = tok };
}

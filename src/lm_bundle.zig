const std = @import("std");
const builtin = @import("builtin");
const BpeTokenizer = @import("bpe.zig").BpeTokenizer;
const LanguageModel = @import("lm.zig").LanguageModel;

const magic = "GXLM_BND1";

pub const Loaded = struct {
    model: LanguageModel,
    tok: ?BpeTokenizer = null,
    // Read-only memory mapping of the source bundle file. Kept alive for the
    // lifetime of Loaded. Note: loadFromBytes copies weights into heap buffers,
    // so steady-state RAM is unchanged; only peak load RAM drops (no whole-file
    // heap buffer). Zero-copy of V1 weights is handled separately. Null when
    // the bundle was loaded from an in-memory slice.
    mmap_data: ?[]align(std.heap.page_size_min) const u8 = null,
    // Set true after ownership of model/tok/mmap_data has been moved out, so
    // deinit becomes a no-op (the new owners free the resources).
    moved: bool = false,

    pub fn deinit(self: *Loaded) void {
        if (self.moved) return;
        self.model.deinit();
        if (self.tok) |*t| t.deinit();
        if (self.mmap_data) |m| unmapFile(m);
        self.mmap_data = null;
    }
};

pub fn isBundleBytes(data: []const u8) bool {
    return data.len >= magic.len and std.mem.eql(u8, data[0..magic.len], magic);
}

pub fn save(allocator: std.mem.Allocator, io: std.Io, path: []const u8, model: *const LanguageModel, tok: ?*const BpeTokenizer) !void {
    return saveWithOptions(allocator, io, path, model, tok, false, false);
}

pub fn saveCheckpoint(allocator: std.mem.Allocator, io: std.Io, path: []const u8, model: *const LanguageModel, tok: ?*const BpeTokenizer) !void {
    return saveWithOptions(allocator, io, path, model, tok, true, false);
}

pub fn saveMixed(allocator: std.mem.Allocator, io: std.Io, path: []const u8, model: *const LanguageModel, tok: ?*const BpeTokenizer) !void {
    return saveWithOptions(allocator, io, path, model, tok, false, true);
}

fn saveWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    model: *const LanguageModel,
    tok: ?*const BpeTokenizer,
    include_adam: bool,
    use_mixed: bool,
) !void {
    var tok_out: std.Io.Writer.Allocating = .init(allocator);
    defer tok_out.deinit();
    if (tok) |t| try t.saveToWriter(&tok_out.writer);
    const tok_bytes = tok_out.written();

    var model_out: std.Io.Writer.Allocating = .init(allocator);
    defer model_out.deinit();
    if (use_mixed) {
        try model.saveMixedToWriter(&model_out.writer);
    } else {
        try model.saveToWriter(&model_out.writer, include_adam);
    }
    const model_bytes = model_out.written();

    if (tok_bytes.len > std.math.maxInt(u32) or model_bytes.len > std.math.maxInt(u32)) {
        return error.BundleTooLarge;
    }

    // Write atomically via sibling temp file then rename.
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.saving", .{path});
    defer allocator.free(tmp_path);
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};

    {
        var file = try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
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
    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
}

pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Loaded {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    if (stat.size == 0) return error.InvalidBundle;
    const mapped = try mapFileReadOnly(io, file, @intCast(stat.size));
    errdefer unmapFile(mapped);
    var loaded = try loadFromBytes(allocator, mapped);
    loaded.mmap_data = mapped;
    return loaded;
}

/// Map a file read-only. On Windows, fall back to a page-aligned heap read
/// because std.posix.mmap is not available there.
fn mapFileReadOnly(io: std.Io, file: std.Io.File, size: usize) ![]align(std.heap.page_size_min) const u8 {
    if (builtin.os.tag == .windows) {
        const buf = try std.heap.page_allocator.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(std.heap.page_size_min), size);
        errdefer std.heap.page_allocator.free(buf);
        const n = try file.readPositionalAll(io, buf, 0);
        if (n != size) return error.UnexpectedEndOfFile;
        return buf;
    }
    return try std.posix.mmap(
        null,
        size,
        .{ .READ = true },
        .{ .TYPE = .SHARED },
        file.handle,
        0,
    );
}

fn unmapFile(memory: []align(std.heap.page_size_min) const u8) void {
    if (builtin.os.tag == .windows) {
        std.heap.page_allocator.free(memory);
    } else {
        std.posix.munmap(memory);
    }
}

pub fn loadFromBytes(allocator: std.mem.Allocator, data: []const u8) !Loaded {
    if (data.len < magic.len + 8 or !std.mem.eql(u8, data[0..magic.len], magic)) return error.InvalidBundle;
    const tok_len: usize = std.mem.readInt(u32, data[magic.len..][0..4], .little);
    const model_len: usize = std.mem.readInt(u32, data[magic.len + 4 ..][0..4], .little);
    const off = magic.len + 8;
    const tok_end = std.math.add(usize, off, tok_len) catch return error.InvalidBundle;
    const model_end = std.math.add(usize, tok_end, model_len) catch return error.InvalidBundle;
    if (model_end != data.len) return error.InvalidBundle;

    var tok: ?BpeTokenizer = null;
    if (tok_len > 0) {
        tok = try BpeTokenizer.loadFromBytes(allocator, data[off..tok_end]);
    }
    errdefer if (tok) |*t| t.deinit();

    const model_bytes = data[tok_end..model_end];
    // Pass the (possibly mmap'd) slice as backing so V1 weights can be
    // zero-copied. Falls back to copying for other formats / unaligned data.
    const model = try LanguageModel.loadFromBytesBacked(allocator, model_bytes, model_bytes, true);
    return .{ .model = model, .tok = tok };
}

test "packed mixed bundle enables mixed inference with finite logits" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const lm = @import("lm.zig");
    var prng = std.Random.DefaultPrng.init(123);
    const cfg = lm.Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try lm.LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const path = try std.fmt.allocPrint(allocator, "{s}/mixed-bundle.model", .{dir_buf[0..dir_len]});
    defer allocator.free(path);

    try saveMixed(allocator, io, path, &model, null);
    var loaded = try load(allocator, io, path);
    defer loaded.deinit();

    // Packed (zero-copy) model already runs mixed inference from packed bytes;
    // decoded caches are not built for mmap-backed models.
    const tokens = [_]u16{ 1, 2, 3 };
    const logits = try loaded.model.nextLogits(allocator, &tokens);
    defer allocator.free(logits);
    try std.testing.expectEqual(cfg.vocab_size, logits.len);
    for (logits) |v| try std.testing.expect(std.math.isFinite(v));
}

test "lm_bundle in-memory save/load round trip without temp files" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var prng = std.Random.DefaultPrng.init(99);
    const cfg = @import("lm.zig").Config{
        .vocab_size = 258,
        .context_len = 4,
        .embed_dim = 4,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 8,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    var tok = try BpeTokenizer.init(allocator);
    defer tok.deinit();
    try tok.train("hello hello world", 258);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const path = try std.fmt.allocPrint(allocator, "{s}/bundle.model", .{dir_buf[0..dir_len]});
    defer allocator.free(path);

    try saveCheckpoint(allocator, io, path, &model, &tok);
    var loaded = try load(allocator, io, path);
    defer loaded.deinit();
    try std.testing.expectEqual(model.parameterCount(), loaded.model.parameterCount());
    try std.testing.expect(loaded.tok != null);
    try std.testing.expectEqual(tok.vocabSize(), loaded.tok.?.vocabSize());
    try std.testing.expectEqual(@import("lm.zig").PrecisionMode.float, loaded.model.precision_mode);
}

test "checkpoint bundle stores and restores the training precision mode" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const lm = @import("lm.zig");
    var prng = std.Random.DefaultPrng.init(321);
    const cfg = lm.Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try lm.LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const mixed_path = try std.fmt.allocPrint(allocator, "{s}/mixed-ckpt.model", .{dir_buf[0..dir_len]});
    defer allocator.free(mixed_path);
    const float_path = try std.fmt.allocPrint(allocator, "{s}/float-ckpt.model", .{dir_buf[0..dir_len]});
    defer allocator.free(float_path);

    model.setMixedTraining(true);
    model.setMixedTraining(false);
    try saveCheckpoint(allocator, io, mixed_path, &model, null);
    var loaded_mixed = try load(allocator, io, mixed_path);
    defer loaded_mixed.deinit();
    try std.testing.expectEqual(lm.PrecisionMode.mixed, loaded_mixed.model.precision_mode);

    model.setOctalTraining(true);
    model.setOctalTraining(false);
    try saveCheckpoint(allocator, io, float_path, &model, null);
    var loaded_octal = try load(allocator, io, float_path);
    defer loaded_octal.deinit();
    try std.testing.expectEqual(lm.PrecisionMode.octal, loaded_octal.model.precision_mode);
}

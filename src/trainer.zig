//! The training loop. A `Trainer` works with any dataset and any network.

const std = @import("std");
const Network = @import("neural.zig").Network;

const xor_inputs = [_][]const f64{
    &.{ 0.0, 0.0 },
    &.{ 0.0, 1.0 },
    &.{ 1.0, 0.0 },
    &.{ 1.0, 1.0 },
};
const xor_targets = [_][]const f64{
    &.{0.0},
    &.{1.0},
    &.{1.0},
    &.{0.0},
};

// Binary dataset layout: 8-byte tag, three little-endian u32 counts,
// then every input value and every target value as little-endian f64.
const data_header = "GXAIDAT1";
const data_header_len = data_header.len + 3 * @sizeOf(u32);
const max_data_file_bytes = 64 * 1024 * 1024;

/// A set of examples to learn from.
/// `inputs[k]` goes with `targets[k]`; each pair is one example.
pub const Dataset = struct {
    inputs: []const []const f64,
    targets: []const []const f64,

    /// Save the dataset to a binary file. Values are written as raw bytes,
    /// so loading needs no text parsing and no rounding.
    pub fn save(self: Dataset, io: std.Io, path: []const u8) !void {
        if (self.inputs.len != self.targets.len) return error.DatasetSizeMismatch;
        if (self.inputs.len == 0) return error.EmptyDataset;
        if (self.inputs.len > std.math.maxInt(u32)) return error.DatasetTooLarge;

        const input_width = self.inputs[0].len;
        const target_width = self.targets[0].len;
        if (input_width == 0 or target_width == 0) return error.InvalidDataset;
        if (input_width > std.math.maxInt(u32) or target_width > std.math.maxInt(u32)) return error.DatasetTooLarge;
        for (self.inputs, self.targets) |input, target| {
            if (input.len != input_width or target.len != target_width) return error.InvalidDataset;
        }

        var file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);

        var buffer: [4096]u8 = undefined;
        var file_writer = file.writer(io, &buffer);
        const writer = &file_writer.interface;

        var header: [data_header_len]u8 = undefined;
        @memcpy(header[0..8], data_header);
        std.mem.writeInt(u32, header[8..12], @intCast(self.inputs.len), .little);
        std.mem.writeInt(u32, header[12..16], @intCast(input_width), .little);
        std.mem.writeInt(u32, header[16..20], @intCast(target_width), .little);
        try writer.writeAll(&header);

        // Row-major: all inputs first, then all targets.
        for (self.inputs) |row| {
            for (row) |value| {
                const bytes = encodeF64(value);
                try writer.writeAll(&bytes);
            }
        }
        for (self.targets) |row| {
            for (row) |value| {
                const bytes = encodeF64(value);
                try writer.writeAll(&bytes);
            }
        }
        try writer.flush();
    }
};

/// A dataset loaded from a binary file. It owns its memory, so the caller
/// must call `deinit`. `view` borrows it for training.
pub const OwnedDataset = struct {
    allocator: std.mem.Allocator,
    input_data: []f64,
    target_data: []f64,
    input_rows: [][]const f64,
    target_rows: [][]const f64,

    pub fn deinit(self: *OwnedDataset) void {
        self.allocator.free(self.input_rows);
        self.allocator.free(self.target_rows);
        self.allocator.free(self.input_data);
        self.allocator.free(self.target_data);
    }

    /// Borrow the rows as a `Dataset`. Valid until `deinit`.
    pub fn view(self: *const OwnedDataset) Dataset {
        return .{ .inputs = self.input_rows, .targets = self.target_rows };
    }

    /// Load a dataset from a file written by `Dataset.save`.
    /// Every size is checked before memory is allocated, and the file length
    /// must match the header exactly. Bad files return `error.InvalidFile`.
    pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !OwnedDataset {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_data_file_bytes));
        defer allocator.free(data);

        if (data.len < data_header_len) return error.InvalidFile;
        if (!std.mem.eql(u8, data[0..8], data_header)) return error.InvalidFile;

        const rows = std.mem.readInt(u32, data[8..12], .little);
        const input_cols = std.mem.readInt(u32, data[12..16], .little);
        const target_cols = std.mem.readInt(u32, data[16..20], .little);
        if (rows == 0 or input_cols == 0 or target_cols == 0) return error.InvalidFile;

        const row_count: usize = rows;
        const input_width: usize = input_cols;
        const target_width: usize = target_cols;

        // Checked math: a corrupted header must not overflow or allocate huge memory.
        const input_count = std.math.mul(usize, row_count, input_width) catch return error.InvalidFile;
        const target_count = std.math.mul(usize, row_count, target_width) catch return error.InvalidFile;
        const value_count = std.math.add(usize, input_count, target_count) catch return error.InvalidFile;
        const value_bytes = std.math.mul(usize, value_count, @sizeOf(f64)) catch return error.InvalidFile;
        const expected_len = std.math.add(usize, data_header_len, value_bytes) catch return error.InvalidFile;
        if (data.len != expected_len) return error.InvalidFile;

        const input_data = try allocator.alloc(f64, input_count);
        errdefer allocator.free(input_data);
        const target_data = try allocator.alloc(f64, target_count);
        errdefer allocator.free(target_data);

        var offset: usize = data_header_len;
        for (input_data) |*value| {
            value.* = decodeF64(data, offset);
            offset += @sizeOf(f64);
        }
        for (target_data) |*value| {
            value.* = decodeF64(data, offset);
            offset += @sizeOf(f64);
        }

        const input_rows = try allocator.alloc([]const f64, row_count);
        errdefer allocator.free(input_rows);
        const target_rows = try allocator.alloc([]const f64, row_count);
        errdefer allocator.free(target_rows);
        for (0..row_count) |r| {
            input_rows[r] = input_data[r * input_width .. (r + 1) * input_width];
            target_rows[r] = target_data[r * target_width .. (r + 1) * target_width];
        }

        return .{
            .allocator = allocator,
            .input_data = input_data,
            .target_data = target_data,
            .input_rows = input_rows,
            .target_rows = target_rows,
        };
    }
};

fn encodeF64(value: f64) [@sizeOf(f64)]u8 {
    var bytes: [@sizeOf(f64)]u8 = undefined;
    std.mem.writeInt(u64, &bytes, @bitCast(value), .little);
    return bytes;
}

fn decodeF64(data: []const u8, offset: usize) f64 {
    const bits = std.mem.readInt(u64, data[offset..][0..@sizeOf(f64)], .little);
    return @bitCast(bits);
}

/// Runs epochs over a dataset and updates the network along the way.
pub const Trainer = struct {
    network: *Network,
    learning_rate: f64,
    epochs: usize,
    /// Number of examples per update. Use 1 for one update per example.
    batch_size: usize = 1,
    /// Print progress every this many epochs. Use 0 to print nothing.
    report_every: usize = 0,

    pub fn init(network: *Network, learning_rate: f64, epochs: usize) Trainer {
        return .{
            .network = network,
            .learning_rate = learning_rate,
            .epochs = epochs,
        };
    }

    /// Train on every example for `epochs` rounds.
    /// Returns the average loss (mistake) of the last epoch.
    pub fn train(self: *Trainer, dataset: Dataset) !f64 {
        if (dataset.inputs.len != dataset.targets.len) return error.DatasetSizeMismatch;
        if (dataset.inputs.len == 0) return error.EmptyDataset;
        if (self.batch_size == 0) return error.InvalidBatchSize;

        // Check every row fits the network before training starts.
        for (dataset.inputs, dataset.targets) |input, target| {
            if (input.len != self.network.inputSize()) return error.InputSizeMismatch;
            if (target.len != self.network.outputSize()) return error.TargetSizeMismatch;
        }

        var last_loss: f64 = 0.0;
        for (0..self.epochs) |epoch| {
            var total_loss: f64 = 0.0;

            // One epoch = one pass over all examples.
            if (self.batch_size == 1) {
                for (dataset.inputs, dataset.targets) |input, target| {
                    total_loss += try self.network.trainOne(input, target, self.learning_rate);
                }
            } else {
                var start: usize = 0;
                while (start < dataset.inputs.len) : (start += self.batch_size) {
                    const end = @min(start + self.batch_size, dataset.inputs.len);
                    const batch_loss = try self.network.trainBatch(
                        dataset.inputs[start..end],
                        dataset.targets[start..end],
                        self.learning_rate,
                    );
                    total_loss += batch_loss * @as(f64, @floatFromInt(end - start));
                }
            }

            last_loss = total_loss / @as(f64, @floatFromInt(dataset.inputs.len));

            if (self.report_every > 0 and (epoch == 0 or (epoch + 1) % self.report_every == 0)) {
                std.debug.print("epoch {d:>5}  loss {d:.6}\n", .{ epoch + 1, last_loss });
            }
        }

        return last_loss;
    }
};

test "save and load a trained network" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var prng = std.Random.DefaultPrng.init(42);
    var net = try Network.init(allocator, &.{ 2, 4, 1 }, prng.random());
    defer net.deinit();

    const dataset = Dataset{ .inputs = &xor_inputs, .targets = &xor_targets };
    var trainer = Trainer.init(&net, 0.5, 20_000);
    _ = try trainer.train(dataset);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buffer);
    const path = try std.fmt.allocPrint(allocator, "{s}/weights.txt", .{dir_buffer[0..dir_len]});
    defer allocator.free(path);

    try net.save(io, path);

    var loaded = try Network.load(allocator, io, path);
    defer loaded.deinit();

    try std.testing.expectEqual(net.layerCount(), loaded.layerCount());
    for (0..net.layerCount()) |i| {
        try std.testing.expectEqual(net.layerSize(i), loaded.layerSize(i));
    }

    // The loaded network must make the same guesses as the trained one.
    for (xor_inputs) |input| {
        const before = try net.forward(input);
        const after = try loaded.forward(input);
        try std.testing.expect(@abs(before[0] - after[0]) < 1e-12);
    }
}

test "save and load dataset as binary" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buffer);
    const path = try std.fmt.allocPrint(allocator, "{s}/xor.bin", .{dir_buffer[0..dir_len]});
    defer allocator.free(path);

    const dataset = Dataset{ .inputs = &xor_inputs, .targets = &xor_targets };
    try dataset.save(io, path);

    // 20-byte header, then 4 * (2 + 1) = 12 numbers of 8 bytes each.
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1024));
    defer allocator.free(bytes);
    try std.testing.expectEqual(@as(usize, 20 + 12 * 8), bytes.len);
    try std.testing.expectEqualStrings(data_header, bytes[0..8]);

    var loaded = try OwnedDataset.load(allocator, io, path);
    defer loaded.deinit();
    const view = loaded.view();
    try std.testing.expectEqual(dataset.inputs.len, view.inputs.len);
    for (dataset.inputs, view.inputs) |want, got| {
        try std.testing.expectEqualSlices(f64, want, got);
    }
    for (dataset.targets, view.targets) |want, got| {
        try std.testing.expectEqualSlices(f64, want, got);
    }

    // The loaded dataset can be used to train a new network.
    var prng = std.Random.DefaultPrng.init(42);
    var net = try Network.init(allocator, &.{ 2, 4, 1 }, prng.random());
    defer net.deinit();
    var trainer = Trainer.init(&net, 0.5, 20_000);
    _ = try trainer.train(view);
    for (xor_inputs, xor_targets) |input, target| {
        const output = try net.forward(input);
        try std.testing.expect(@abs(output[0] - target[0]) < 0.1);
    }
}

test "binary dataset load rejects bad files safely" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buffer);
    const dir = dir_buffer[0..dir_len];

    const missing_path = try std.fmt.allocPrint(allocator, "{s}/missing.bin", .{dir});
    defer allocator.free(missing_path);
    try std.testing.expectError(error.FileNotFound, OwnedDataset.load(allocator, io, missing_path));

    const empty_path = try std.fmt.allocPrint(allocator, "{s}/empty.bin", .{dir});
    defer allocator.free(empty_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = empty_path, .data = "" });
    try std.testing.expectError(error.InvalidFile, OwnedDataset.load(allocator, io, empty_path));

    // Right size, wrong tag.
    var bad_tag: [data_header_len]u8 = undefined;
    @memcpy(bad_tag[0..8], "NOPE1234");
    std.mem.writeInt(u32, bad_tag[8..12], 1, .little);
    std.mem.writeInt(u32, bad_tag[12..16], 1, .little);
    std.mem.writeInt(u32, bad_tag[16..20], 1, .little);
    const bad_tag_path = try std.fmt.allocPrint(allocator, "{s}/bad_tag.bin", .{dir});
    defer allocator.free(bad_tag_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = bad_tag_path, .data = &bad_tag });
    try std.testing.expectError(error.InvalidFile, OwnedDataset.load(allocator, io, bad_tag_path));

    // Valid header that claims one input and one target, but no values follow.
    var short_header: [data_header_len]u8 = undefined;
    @memcpy(short_header[0..8], data_header);
    std.mem.writeInt(u32, short_header[8..12], 1, .little);
    std.mem.writeInt(u32, short_header[12..16], 1, .little);
    std.mem.writeInt(u32, short_header[16..20], 1, .little);
    const short_path = try std.fmt.allocPrint(allocator, "{s}/short.bin", .{dir});
    defer allocator.free(short_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = short_path, .data = &short_header });
    try std.testing.expectError(error.InvalidFile, OwnedDataset.load(allocator, io, short_path));

    // Corrupted counts that would overflow or ask for huge memory.
    var huge: [data_header_len]u8 = undefined;
    @memcpy(huge[0..8], data_header);
    std.mem.writeInt(u32, huge[8..12], std.math.maxInt(u32), .little);
    std.mem.writeInt(u32, huge[12..16], std.math.maxInt(u32), .little);
    std.mem.writeInt(u32, huge[16..20], std.math.maxInt(u32), .little);
    const huge_path = try std.fmt.allocPrint(allocator, "{s}/huge.bin", .{dir});
    defer allocator.free(huge_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = huge_path, .data = &huge });
    try std.testing.expectError(error.InvalidFile, OwnedDataset.load(allocator, io, huge_path));

    // Valid file with one extra byte must also be rejected.
    const good_path = try std.fmt.allocPrint(allocator, "{s}/good.bin", .{dir});
    defer allocator.free(good_path);
    const dataset = Dataset{ .inputs = &xor_inputs, .targets = &xor_targets };
    try dataset.save(io, good_path);
    const good_bytes = try std.Io.Dir.cwd().readFileAlloc(io, good_path, allocator, .limited(1024));
    defer allocator.free(good_bytes);
    const extra = try allocator.alloc(u8, good_bytes.len + 1);
    defer allocator.free(extra);
    @memcpy(extra[0..good_bytes.len], good_bytes);
    extra[good_bytes.len] = 0;
    const extra_path = try std.fmt.allocPrint(allocator, "{s}/extra.bin", .{dir});
    defer allocator.free(extra_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = extra_path, .data = extra });
    try std.testing.expectError(error.InvalidFile, OwnedDataset.load(allocator, io, extra_path));

    // Truncated file must also be rejected.
    const cut_path = try std.fmt.allocPrint(allocator, "{s}/cut.bin", .{dir});
    defer allocator.free(cut_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cut_path, .data = good_bytes[0 .. good_bytes.len - 1] });
    try std.testing.expectError(error.InvalidFile, OwnedDataset.load(allocator, io, cut_path));
}

test "load rejects missing, empty, and wrong-header files" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buffer);
    const dir = dir_buffer[0..dir_len];

    const missing_path = try std.fmt.allocPrint(allocator, "{s}/missing.txt", .{dir});
    defer allocator.free(missing_path);
    try std.testing.expectError(error.FileNotFound, Network.load(allocator, io, missing_path));

    const empty_path = try std.fmt.allocPrint(allocator, "{s}/empty.txt", .{dir});
    defer allocator.free(empty_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = empty_path, .data = "" });
    try std.testing.expectError(error.InvalidFile, Network.load(allocator, io, empty_path));

    const wrong_path = try std.fmt.allocPrint(allocator, "{s}/wrong.txt", .{dir});
    defer allocator.free(wrong_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = wrong_path, .data = "not a gx_ai network\n" });
    try std.testing.expectError(error.InvalidFile, Network.load(allocator, io, wrong_path));
}

fn trainAndCheck(inputs: []const []const f64, targets: []const []const f64) !void {
    const allocator = std.testing.allocator;

    var prng = std.Random.DefaultPrng.init(42);
    var net = try Network.init(allocator, &.{ 2, 4, 1 }, prng.random());
    defer net.deinit();

    const dataset = Dataset{ .inputs = inputs, .targets = targets };
    var trainer = Trainer.init(&net, 0.5, 20_000);
    _ = try trainer.train(dataset);

    // Every guess should be within 0.1 of the right answer.
    for (inputs, targets) |input, target| {
        const output = try net.forward(input);
        try std.testing.expect(@abs(output[0] - target[0]) < 0.1);
    }
}

test "network learns XOR" {
    try trainAndCheck(&xor_inputs, &xor_targets);
}

test "network learns XOR with mini-batches" {
    const allocator = std.testing.allocator;

    var prng = std.Random.DefaultPrng.init(42);
    var net = try Network.init(allocator, &.{ 2, 4, 1 }, prng.random());
    defer net.deinit();

    const dataset = Dataset{ .inputs = &xor_inputs, .targets = &xor_targets };
    var trainer = Trainer.init(&net, 0.5, 20_000);
    trainer.batch_size = 2;
    _ = try trainer.train(dataset);

    for (xor_inputs, xor_targets) |input, target| {
        const output = try net.forward(input);
        try std.testing.expect(@abs(output[0] - target[0]) < 0.1);
    }
}

test "network learns AND" {
    // AND means "output 1 only if both inputs are 1".
    const inputs = [_][]const f64{
        &.{ 0.0, 0.0 },
        &.{ 0.0, 1.0 },
        &.{ 1.0, 0.0 },
        &.{ 1.0, 1.0 },
    };
    const targets = [_][]const f64{
        &.{0.0},
        &.{0.0},
        &.{0.0},
        &.{1.0},
    };
    try trainAndCheck(&inputs, &targets);
}

test "network supports more than one hidden layer" {
    const allocator = std.testing.allocator;

    var prng = std.Random.DefaultPrng.init(7);
    var net = try Network.init(allocator, &.{ 3, 5, 2, 1 }, prng.random());
    defer net.deinit();

    try std.testing.expectEqual(@as(usize, 4), net.layerCount());
    try std.testing.expectEqual(@as(usize, 1), net.outputSize());

    const input = [_]f64{ 0.2, 0.5, 0.8 };
    const target = [_]f64{0.7};
    const loss = try net.trainOne(&input, &target, 0.1);
    try std.testing.expect(loss > 0.0);
}

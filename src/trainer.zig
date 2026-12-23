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

/// A set of examples to learn from.
/// `inputs[k]` goes with `targets[k]`; each pair is one example.
pub const Dataset = struct {
    inputs: []const []const f64,
    targets: []const []const f64,
};

/// Runs epochs over a dataset and updates the network along the way.
pub const Trainer = struct {
    network: *Network,
    learning_rate: f64,
    epochs: usize,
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

        // Check every row fits the network before training starts.
        for (dataset.inputs, dataset.targets) |input, target| {
            if (input.len != self.network.inputSize()) return error.InputSizeMismatch;
            if (target.len != self.network.outputSize()) return error.TargetSizeMismatch;
        }

        var last_loss: f64 = 0.0;
        for (0..self.epochs) |epoch| {
            var total_loss: f64 = 0.0;

            // One epoch = one pass over all examples.
            for (dataset.inputs, dataset.targets) |input, target| {
                total_loss += try self.network.trainOne(input, target, self.learning_rate);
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

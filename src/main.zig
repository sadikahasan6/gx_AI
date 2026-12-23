const std = @import("std");
const gx_ai = @import("gx_ai");

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.page_allocator;
    const io = init.io;

    // The random number generator decides the starting knobs.
    // A fixed seed (42) means every run starts with the same knobs,
    // so the output is reproducible.
    var prng = std.Random.DefaultPrng.init(42);

    // Layer sizes are given at runtime: 2 inputs, 1 hidden layer of 4
    // neurons, and 1 output. The intermediate 4 neurons are what let it
    // solve a rule (XOR) that a single direct input-to-output connection could not.
    var net = try gx_ai.Network.init(allocator, &.{ 2, 4, 1 }, prng.random());
    defer net.deinit();

    // The four practice examples. XOR means "output 1 only if the
    // two inputs are different". inputs[k] goes with targets[k].
    const inputs = [_][]const f64{
        &.{ 0.0, 0.0 },
        &.{ 0.0, 1.0 },
        &.{ 1.0, 0.0 },
        &.{ 1.0, 1.0 },
    };
    const targets = [_][]const f64{
        &.{0.0},
        &.{1.0},
        &.{1.0},
        &.{0.0},
    };
    const dataset = gx_ai.Dataset{ .inputs = &inputs, .targets = &targets };

    // An epoch = one full pass over all four examples.
    // 20,000 epochs = 20,000 small rounds of practice.
    // learning_rate = how big each knob adjustment is.
    var trainer = gx_ai.Trainer.init(&net, 0.5, 20_000);
    trainer.report_every = 5_000;

    std.debug.print("Training a ", .{});
    for (0..net.layerCount()) |i| {
        if (i > 0) std.debug.print("-", .{});
        std.debug.print("{d}", .{net.layerSize(i)});
    }
    std.debug.print(" network on XOR...\n\n", .{});

    // ---------------- TRAINING ----------------
    _ = try trainer.train(dataset);

    // ---------------- TESTING ----------------
    // After training, ask the network for its answer on each example.
    // No learning happens here — forward only makes a guess.
    std.debug.print("\nPredictions (input -> output, target):\n", .{});
    for (dataset.inputs, dataset.targets) |input, target| {
        const prediction = try net.forward(input);
        std.debug.print("  {d:.0}, {d:.0} -> {d:.4}  (want {d:.0})\n", .{
            input[0],
            input[1],
            prediction[0],
            target[0],
        });
    }

    // Keep a copy of the trained weights in the project folder.
    const weights_path = "gx_ai-weights.txt";
    try net.save(io, weights_path);
    std.debug.print("\nSaved trained weights to {s}\n", .{weights_path});
}

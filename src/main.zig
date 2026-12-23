const std = @import("std");
const gx_ai = @import("gx_ai");
const ask = gx_ai.ask;
const lm_demo = gx_ai.lm_demo;
const chat = gx_ai.chat;
const server = gx_ai.server;

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);

    if (args.len < 2) {
        printUsage();
        return runXor(init);
    }

    const cmd = args[1];
    const rest = args[2..];
    if (std.mem.eql(u8, cmd, "xor") or std.mem.eql(u8, cmd, "run")) {
        return runXor(init);
    } else if (std.mem.eql(u8, cmd, "ask")) {
        return ask.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "lm")) {
        return lm_demo.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "chat")) {
        return chat.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "serve") or std.mem.eql(u8, cmd, "server")) {
        return server.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        printUsage();
        return;
    } else {
        // Backward-friendly: treat unknown first arg as an ask question.
        return ask.run(init, allocator, args[1..]);
    }
}

fn printUsage() void {
    std.debug.print(
        \\gx_ai - single-binary local AI toolbox
        \\
        \\Usage:
        \\  gx_ai xor                  Run the XOR neural-network demo
        \\  gx_ai ask "question"       Ask the local fact router (no API)
        \\  gx_ai lm [options]         Train/generate with the tiny local language model
        \\  gx_ai chat "question"     Ask a hosted model (needs ARK_API_KEY, ARK_MODEL)
        \\  gx_ai serve [--port 8080]  Run local llama.cpp-style web server
        \\
        \\Build steps:
        \\  zig build run -- xor
        \\  zig build ask -- "Why is the sky blue?"
        \\  zig build lm -- --steps 2000 --save model.bin
        \\  zig build chat -- "Explain gravity"
        \\
    , .{});
}

fn runXor(init: std.process.Init) !void {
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

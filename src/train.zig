//! Trainer for the local fact model.
//! It trains on `src/facts.zig` and saves the model to a file.
//! `gx_ai serve --model <path>` can then load that file and skip training.

const std = @import("std");
const qa = @import("qa.zig");
const default_facts = @import("facts.zig").facts;

pub const default_model_path = "asset/gx_ai-local.model";

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;

    var out_path: []const u8 = default_model_path;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "-o")) {
            i += 1;
            if (i >= args.len) {
                std.debug.print("Missing value for --out.\n", .{});
                return error.MissingValue;
            }
            out_path = args[i];
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            printUsage();
            return error.UnknownArgument;
        }
    }

    std.debug.print("Training local model on {d} facts...\n", .{default_facts.len});
    var model = try qa.Model.init(allocator, default_facts.len);
    defer {
        allocator.free(model.weights);
        allocator.free(model.bias);
    }
    try model.train(allocator, &default_facts);

    var correct: usize = 0;
    for (default_facts, 0..) |fact, class| {
        const result = try model.predict(allocator, fact.q);
        if (result.class == class and result.confidence >= qa.min_confidence) correct += 1;
    }

    model.save(io, out_path) catch |err| {
        std.debug.print("Could not save model to '{s}': {s}\n", .{ out_path, @errorName(err) });
        return err;
    };
    std.debug.print("Training accuracy: {d}/{d}. Saved model to {s}\n", .{ correct, default_facts.len, out_path });
}

fn printUsage() void {
    std.debug.print(
        \\Usage:
        \\  gx_ai_train [--out <path>]
        \\
        \\Trains the local fact model on src/facts.zig and saves it.
        \\The default output path is {s}.
        \\
        \\Then run:
        \\  gx_ai serve --model {s}
        \\
    , .{ default_model_path, default_model_path });
}

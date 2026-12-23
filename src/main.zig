const std = @import("std");
const gx_ai = @import("gx_ai");
const server = gx_ai.server;
const train = gx_ai.train;

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);

    if (args.len < 2) {
        printUsage();
        return;
    }

    const cmd = args[1];
    const rest = args[2..];
    if (std.mem.eql(u8, cmd, "serve") or std.mem.eql(u8, cmd, "server")) {
        return server.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "train")) {
        return train.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        printUsage();
        return;
    } else {
        std.debug.print("Unknown command: {s}\n\n", .{cmd});
        printUsage();
        return error.UnknownCommand;
    }
}

fn printUsage() void {
    std.debug.print(
        \\gx_ai - local AI server (CLI + web)
        \\
        \\Usage:
        \\  gx_ai serve [--host 127.0.0.1] [--port 8080] [--model asset/gx_ai-local.model]
        \\  gx_ai train [--out asset/gx_ai-local.model]
        \\
        \\Notes:
        \\  - The trained model is a separate .model file (binary).
        \\  - Train first, then serve. If no model file is given/found, serve trains in memory.
        \\
    , .{});
}

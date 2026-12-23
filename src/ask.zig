const std = @import("std");
const qa = @import("qa.zig");
const facts = @import("facts.zig").facts;

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    return run(init, allocator, args[1..]);
}

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    return qa.runArgs(init, allocator, args, &facts);
}

//! Trainer for the local QA model.
//! Reads training data from JSON files and saves a separate .model file.

const std = @import("std");
const qa = @import("qa.zig");
const default_facts = @import("facts.zig").facts;

pub const default_model_path = "asset/gx_ai-local.model";
pub const default_data_dir = "data";

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;

    var out_path: []const u8 = default_model_path;
    var data_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "-o")) {
            i += 1;
            if (i >= args.len) return argError("Missing value for --out");
            out_path = args[i];
        } else if (std.mem.eql(u8, arg, "--data") or std.mem.eql(u8, arg, "-d")) {
            i += 1;
            if (i >= args.len) return argError("Missing value for --data");
            data_path = args[i];
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            printUsage();
            return error.UnknownArgument;
        }
    }

    var facts = std.ArrayList(qa.Fact).empty;
    defer facts.deinit(allocator);

    var loaded_external = false;
    if (data_path) |p| {
        try loadPath(allocator, io, p, &facts);
        loaded_external = true;
    } else {
        // default: use ./data if present, else built-in facts
        std.Io.Dir.cwd().access(io, default_data_dir, .{}) catch {
            std.debug.print("No --data given and no ./{s} dir found; using built-in facts ({d}).\n", .{ default_data_dir, default_facts.len });
            for (default_facts) |f| try facts.append(allocator, f);
            loaded_external = false;
            try trainAndSave(allocator, io, facts.items, out_path);
            return;
        };
        try loadPath(allocator, io, default_data_dir, &facts);
        loaded_external = true;
    }

    if (facts.items.len == 0) {
        std.debug.print("No training facts found. Add JSON files to {s}/ or pass --data.\n", .{data_path orelse default_data_dir});
        return error.NoFacts;
    }

    std.debug.print("Loaded {d} facts from {s}.\n", .{ facts.items.len, data_path orelse default_data_dir });
    try trainAndSave(allocator, io, facts.items, out_path);
}

fn trainAndSave(allocator: std.mem.Allocator, io: std.Io, facts: []const qa.Fact, out_path: []const u8) !void {
    std.debug.print("Training local model on {d} facts...\n", .{facts.len});
    var model = try qa.Model.init(allocator, facts.len);
    defer {
        allocator.free(model.weights);
        allocator.free(model.bias);
    }
    try model.train(allocator, facts);

    var correct: usize = 0;
    for (facts, 0..) |fact, class| {
        const result = try model.predict(allocator, fact.q);
        if (result.class == class and result.confidence >= qa.min_confidence) correct += 1;
    }

    // ensure parent dir exists when possible
    if (std.fs.path.dirname(out_path)) |dir| {
        std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    }

    qa.saveBundle(&model, io, out_path, facts) catch |err| {
        std.debug.print("Could not save model to '{s}': {s}\n", .{ out_path, @errorName(err) });
        return err;
    };
    std.debug.print("Training accuracy: {d}/{d}. Saved model to {s}\n", .{ correct, facts.len, out_path });
}

pub fn loadPath(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact)) !void {
    // Try as directory first.
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch {
        // Not a dir: treat as file.
        try loadJsonFile(allocator, io, path, facts);
        return;
    };
    defer dir.close(io);

    var names = std.ArrayList([]u8).empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".json")) continue;
        try names.append(allocator, try allocator.dupe(u8, entry.name));
    }

    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    for (names.items) |name| {
        const full = try std.fs.path.join(allocator, &.{ path, name });
        defer allocator.free(full);
        try loadJsonFile(allocator, io, full, facts);
    }
}

fn loadJsonFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact)) !void {
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4 * 1024 * 1024)) catch |err| {
        std.debug.print("Could not read {s}: {s}\n", .{ path, @errorName(err) });
        return err;
    };
    defer allocator.free(data);

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch |err| {
        std.debug.print("Invalid JSON in {s}: {s}\n", .{ path, @errorName(err) });
        return err;
    };
    defer parsed.deinit();

    switch (parsed.value) {
        .array => |arr| {
            for (arr.items) |item| {
                try appendFactFromValue(allocator, item, facts);
            }
        },
        .object => {
            // allow {"facts":[...]}
            if (parsed.value.object.get("facts")) |v| {
                if (v == .array) {
                    for (v.array.items) |item| try appendFactFromValue(allocator, item, facts);
                }
            }
        },
        else => return error.InvalidFactsFormat,
    }
}

fn appendFactFromValue(allocator: std.mem.Allocator, item: std.json.Value, facts: *std.ArrayList(qa.Fact)) !void {
    if (item != .object) return;
    const obj = item.object;
    const q = getString(obj, "q") orelse getString(obj, "question") orelse return;
    const a = getString(obj, "a") orelse getString(obj, "answer") orelse return;
    try facts.append(allocator, .{
        .q = try allocator.dupe(u8, q),
        .a = try allocator.dupe(u8, a),
    });
}

fn getString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn argError(msg: []const u8) error{InvalidArgument} {
    std.debug.print("{s}\n", .{msg});
    return error.InvalidArgument;
}

fn printUsage() void {
    std.debug.print(
        \\Usage:
        \\  gx_ai train [--data <file-or-dir>] [--out <model.model>]
        \\
        \\Options:
        \\  --data <path>   JSON file or directory of .json files (default: ./data, fallback: built-in facts)
        \\  --out <path>    Output model file (default: {s})
        \\
        \\JSON format:
        \\  [
        \\    {{"q": "Question", "a": "Answer"}}
        \\  ]
        \\
    , .{default_model_path});
}

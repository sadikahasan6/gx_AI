const std = @import("std");

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;

    var name: []const u8 = "gx_ai";
    if (args.len > 0 and args[0].len > 0) {
        name = args[0];
    } else {
        std.debug.print("Model name (default: gx_ai): ", .{});
        if (try readLine(allocator, io)) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r\n");
            if (trimmed.len > 0) name = trimmed;
        }
    }

    // sanitize name for file paths
    var safe = try allocator.alloc(u8, name.len);
    for (name, 0..) |c, i| {
        safe[i] = if (std.ascii.isAlphanumeric(c) or c == '-' or c == '_') c else '-';
    }

    try std.Io.Dir.cwd().createDirPath(io, "data");
    try std.Io.Dir.cwd().createDirPath(io, "models");

    // .env
    const env_content = try std.fmt.allocPrint(allocator,
        \\GX_MODEL_NAME={s}
        \\GX_HOST=127.0.0.1
        \\GX_PORT=8080
        \\GX_DATA_DIR=data
        \\GX_MODEL_PATH=models/{s}.model
        \\
    , .{ name, safe });
    try writeFileIfMissing(io, ".env", env_content);

    // sample data file
    const sample =
        \\[
        \\  {"q": "Hello", "a": "Hi! I'm your local gx_ai model. How can I help you?"},
        \\  {"q": "What can you do?", "a": "I can answer questions from the data you trained me on."},
        \\  {"q": "What is gravity?", "a": "Gravity is a force that pulls objects with mass toward each other."}
        \\]
        \\
    ;
    const data_path = try std.fmt.allocPrint(allocator, "data/{s}.json", .{safe});
    try writeFileIfMissing(io, data_path, sample);

    // README with train/run commands
    const readme = try std.fmt.allocPrint(allocator,
        \\# {s}
        \\
        \\Local gx_ai project.
        \\
        \\## Train
        \\
        \\```sh
        \\gx_ai train --data data --out models/{s}.model
        \\```
        \\
        \\## Run
        \\
        \\```sh
        \\gx_ai serve --model models/{s}.model
        \\```
        \\
        \\The web UI is served at the host/port configured in `.env` (default http://127.0.0.1:8080).
        \\
        \\## Add your own data
        \\
        \\Put JSON files in `data/` (many files are allowed):
        \\
        \\```json
        \\[
        \\  {{"q": "Your question", "a": "Your answer"}}
        \\]
        \\```
        \\
        \\Then retrain with the command above.
        \\
    , .{ name, safe, safe });
    try writeFileIfMissing(io, "README.md", readme);

    std.debug.print("Initialized gx_ai project.\n", .{});
    std.debug.print("  .env\n", .{});
    std.debug.print("  {s}\n", .{data_path});
    std.debug.print("  README.md\n", .{});
    std.debug.print("  models/\n", .{});
    std.debug.print("\nNext:\n  gx_ai train --data data --out models/{s}.model\n  gx_ai serve --model models/{s}.model\n", .{ safe, safe });
}

fn writeFileIfMissing(io: std.Io, path: []const u8, content: []const u8) !void {
    std.Io.Dir.cwd().access(io, path, .{}) catch {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = content });
        return;
    };
    std.debug.print("  (skip existing {s})\n", .{path});
}

fn readLine(allocator: std.mem.Allocator, io: std.Io) !?[]u8 {
    const stdin = std.Io.File.stdin();
    var buf: [256]u8 = undefined;
    var r = stdin.reader(io, &buf);
    const line = r.interface.takeDelimiterExclusive('\n') catch |err| switch (err) {
        error.EndOfStream => return null,
        else => return err,
    };
    const copy = try allocator.dupe(u8, line);
    const trimmed = std.mem.trimEnd(u8, copy, "\r");
    return @constCast(trimmed);
}

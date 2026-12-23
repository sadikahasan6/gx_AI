const std = @import("std");
const builtin = @import("builtin");
const gx_ai = @import("gx_ai");
const server = gx_ai.server;
const train = gx_ai.train;
const init_cmd = gx_ai.init_cmd;
const lm_cmd = gx_ai.lm_cmd;

pub const version = "0.0.1";
const install_sh_url = "https://codeberg.org/sadikahasan6/gx_AI/raw/branch/main/install.sh";
const install_ps1_url = "https://codeberg.org/sadikahasan6/gx_AI/raw/branch/main/install.ps1";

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
    } else if (std.mem.eql(u8, cmd, "init")) {
        return init_cmd.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "lm")) {
        return lm_cmd.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "version") or std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-v")) {
        std.debug.print("gx_ai {s}\n", .{version});
        return;
    } else if (std.mem.eql(u8, cmd, "upgrade") or std.mem.eql(u8, cmd, "update")) {
        return runUpgrade(init, allocator);
    } else if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        printUsage();
        return;
    } else {
        std.debug.print("Unknown command: {s}\n\n", .{cmd});
        printUsage();
        return error.UnknownCommand;
    }
}

fn runUpgrade(init: std.process.Init, _: std.mem.Allocator) !void {
    if (builtin.os.tag == .windows) {
        std.debug.print("Run this in PowerShell to upgrade:\n  irm {s} | iex\n", .{install_ps1_url});
        return;
    }

    std.debug.print("Upgrading gx_ai...\n", .{});
    const err = std.process.replace(init.io, .{
        .argv = &.{ "sh", "-c", "curl -fsSL " ++ install_sh_url ++ " | sh" },
    });
    std.debug.print("Upgrade failed: {s}\nRun manually:\n  curl -fsSL {s} | sh\n", .{ @errorName(err), install_sh_url });
    return error.UpgradeFailed;
}

fn printUsage() void {
    std.debug.print(
        \\gx_ai - local AI server (CLI + web)
        \\
        \\Usage:
        \\  gx_ai init [name]                         Create .env + data/<name>.json + models/
        \\  gx_ai train [--data data] [--out models/name.model]
        \\  gx_ai serve [--host 127.0.0.1] [--port 8080] [--model models/name.model]
        \\  gx_ai lm [--corpus file] [--steps N]      Train/run tiny transformer LM (experimental)
        \\  gx_ai version
        \\  gx_ai upgrade
        \\
        \\Notes:
        \\  - The trained model is a separate .model file (binary).
        \\  - Train first, then serve. If no model file is given/found, serve trains in memory.
        \\
    , .{});
}

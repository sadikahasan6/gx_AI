const std = @import("std");
const builtin = @import("builtin");
const gx_ai = @import("gx_ai");
const server = gx_ai.server;
const train = gx_ai.train;
const init_cmd = gx_ai.init_cmd;
const lm_cmd = gx_ai.lm_cmd;

pub const version = "0.0.5";
const install_sh_url = "https://codeberg.org/sadikahasan6/gx_AI/raw/branch/main/install.sh";
const install_ps1_url = "https://codeberg.org/sadikahasan6/gx_AI/raw/branch/main/install.ps1";
const version_url = "https://sadikahasan6.codeberg.page/gx_ai/version";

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
    } else if (std.mem.eql(u8, cmd, "merge")) {
        return server.runMerge(init, allocator, rest);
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


fn runUpgrade(init: std.process.Init, allocator: std.mem.Allocator) !void {
    const latest_raw = fetchLatestVersion(init, allocator) catch {
        std.debug.print("Cannot check latest version.\nRun manually:\n  curl -fsSL {s} | sh\n", .{install_sh_url});
        return;
    };
    defer allocator.free(latest_raw);
    const latest = std.mem.trim(u8, latest_raw, " \t\r\n");

    if (latest.len > 0 and std.mem.eql(u8, latest, version)) {
        std.debug.print("gx_ai v{s} is already the latest version.\n", .{version});
        return;
    }
    if (latest.len > 0) {
        std.debug.print("Update available: v{s} -> v{s}\n", .{ version, latest });
    } else {
        std.debug.print("Upgrading gx_ai...\n", .{});
    }

    if (builtin.os.tag == .windows) {
        std.debug.print("Run this in PowerShell to upgrade:\n  irm {s} | iex\n", .{install_ps1_url});
        return;
    }

    const cmd = "curl -fsSL " ++ install_sh_url ++ " | sh";
    const err = std.process.replace(init.io, .{ .argv = &.{ "sh", "-c", cmd } });
    std.debug.print("Upgrade failed: {s}\nRun manually:\n  curl -fsSL {s} | sh\n", .{ @errorName(err), install_sh_url });
    return error.UpgradeFailed;
}

fn fetchLatestVersion(init: std.process.Init, allocator: std.mem.Allocator) ![]u8 {
    if (builtin.os.tag == .windows) {
        const script = try std.fmt.allocPrint(allocator,
            "$r = Invoke-WebRequest -UseBasicParsing -Uri '{s}'; $c = $r.Content; if ($c -is [byte[]]) {{ [System.Text.Encoding]::UTF8.GetString($c) }} else {{ $c }}",
            .{version_url});
        defer allocator.free(script);
        const result = try std.process.run(allocator, init.io, .{ .argv = &.{ "powershell", "-NoProfile", "-Command", script } });
        defer allocator.free(result.stderr);
        switch (result.term) {
            .exited => |code| if (code != 0) {
                allocator.free(result.stdout);
                return error.VersionFetchFailed;
            },
            else => {
                allocator.free(result.stdout);
                return error.VersionFetchFailed;
            },
        }
        return result.stdout;
    }

    const result = std.process.run(allocator, init.io, .{ .argv = &.{ "curl", "-fsSL", version_url } }) catch
        try std.process.run(allocator, init.io, .{ .argv = &.{ "wget", "-qO-", version_url } });
    defer allocator.free(result.stderr);
    switch (result.term) {
        .exited => |code| if (code != 0) {
            allocator.free(result.stdout);
            return error.VersionFetchFailed;
        },
        else => {
            allocator.free(result.stdout);
            return error.VersionFetchFailed;
        },
    }
    return result.stdout;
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

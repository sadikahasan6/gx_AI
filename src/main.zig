const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const gx_ai = @import("gx_ai");
const log = gx_ai.log;
const server = gx_ai.server;
const train = gx_ai.train;
const init_cmd = gx_ai.init_cmd;
const lm_cmd = gx_ai.lm_cmd;
const rlm_cmd = gx_ai.rlm_cmd;

pub const version = build_options.version;
const install_sh_url = "https://raw.githubusercontent.com/sadikahasan6/gx_AI/main/install.sh";
const install_ps1_url = "https://raw.githubusercontent.com/sadikahasan6/gx_AI/main/install.ps1";
const version_url = "https://github.com/sadikahasan6/gx_AI/releases/latest/download/version";

pub fn main(init: std.process.Init) !void {
    runMain(init) catch |err| switch (err) {
        // Argument/input errors: command already printed a message.
        error.UnknownCommand,
        error.UnknownArgument,
        error.InvalidArgument,
        error.InvalidValue,
        error.InvalidPort,
        error.MissingValue,
        error.TooManyArguments,
        error.NoFacts,
        error.CorpusTooSmall,
        => std.process.exit(2),
        // Eval thresholds not met: report already printed.
        error.EvalFailed => std.process.exit(1),
        else => return err,
    };
}

fn runMain(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);

    log.init(init.io, null) catch {};
    defer log.deinit();

    if (args.len < 2) {
        printUsage(init.io);
        return;
    }

    const cmd = args[1];
    const rest = args[2..];
    if (std.mem.eql(u8, cmd, "serve") or std.mem.eql(u8, cmd, "server")) {
        return server.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "train-qa")) {
        return train.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "init")) {
        return init_cmd.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "train-lm")) {
        return lm_cmd.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "rlm")) {
        return rlm_cmd.runMain(allocator, init.io, rest);
    } else if (std.mem.eql(u8, cmd, "merge")) {
        return server.runMerge(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "qa-merge")) {
        return gx_ai.qa.runMergeCmd(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "eval")) {
        return gx_ai.eval_cmd.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "bench")) {
        return gx_ai.bench_cmd.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "doctor")) {
        return gx_ai.doctor_cmd.run(init, allocator, rest);
    } else if (std.mem.eql(u8, cmd, "version") or std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-v")) {
        const line = try std.fmt.allocPrint(allocator, "gx_ai {s}\n", .{version});
        try std.Io.File.stdout().writeStreamingAll(init.io, line);
        return;
    } else if (std.mem.eql(u8, cmd, "upgrade") or std.mem.eql(u8, cmd, "update")) {
        return runUpgrade(init, allocator);
    } else if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        printUsage(init.io);
        return;
    } else {
        log.print("Unknown command: {s}\n\n", .{cmd});
        printUsageErr();
        return error.UnknownCommand;
    }
}


fn runUpgrade(init: std.process.Init, allocator: std.mem.Allocator) !void {
    const latest_raw = fetchLatestVersion(init, allocator) catch {
        log.print("Cannot check latest version.\nRun manually:\n  curl -fsSL {s} | sh\n", .{install_sh_url});
        return;
    };
    defer allocator.free(latest_raw);
    const latest = std.mem.trim(u8, latest_raw, " \t\r\n");

    if (latest.len > 0 and std.mem.eql(u8, latest, version)) {
        log.print("gx_ai v{s} is already the latest version.\n", .{version});
        return;
    }
    if (latest.len > 0) {
        log.print("Update available: v{s} -> v{s}\n", .{ version, latest });
    } else {
        log.print("Upgrading gx_ai...\n", .{});
    }

    if (builtin.os.tag == .windows) {
        log.print("Run this in PowerShell to upgrade:\n  irm {s} | iex\n", .{install_ps1_url});
        return;
    }

    const cmd = "curl -fsSL " ++ install_sh_url ++ " | sh";
    const err = std.process.replace(init.io, .{ .argv = &.{ "sh", "-c", cmd } });
    log.print("Upgrade failed: {s}\nRun manually:\n  curl -fsSL {s} | sh\n", .{ @errorName(err), install_sh_url });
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

const usage_text =
    \\gx_ai - local AI server (CLI + web)
    \\
    \\Usage:
    \\  gx_ai init [name]                         Create .env, data/<name>.json, and models/
    \\  gx_ai train-qa [--data path] [--out path] Train compact QA model (.json/.jsonl/.txt/.csv)
    \\  gx_ai serve [options]                     Start HTTP server and web chat UI
    \\  gx_ai train-lm [options]                  Train/run transformer LM (experimental)
    \\  gx_ai rlm [options]                       Train/run constant-state recurrent LM (experimental)
    \\  gx_ai merge [options] --out path          Bundle QA, LM, and optional BPE tokenizer
    \\  gx_ai qa-merge --out path <inputs...>     Merge trained QA model chunks into one model
    \\  gx_ai eval [options]                      Run the golden QA eval set (accuracy, safe fallback)
    \\  gx_ai bench [options]                     Run opt-in benchmark against a saved baseline
    \\  gx_ai doctor [options]                    Check local setup (models, data, ports, token)
    \\  gx_ai version                             Print version (also --version / -v)
    \\  gx_ai upgrade                             Upgrade to the latest release
    \\  gx_ai help                                Show this help (also --help / -h)
    \\
    \\Notes:
    \\  - Run `gx_ai <command> --help` for command-specific options.
    \\  - Flags accept both `--flag value` and `--flag=value`.
    \\  - If no model file is given/found, `serve` trains in memory.
    \\
;

fn printUsage(io: std.Io) void {
    std.Io.File.stdout().writeStreamingAll(io, usage_text) catch {};
}

fn printUsageErr() void {
    log.print("{s}", .{usage_text});
}

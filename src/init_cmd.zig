const std = @import("std");
const log = @import("log.zig");

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;

    var name: []const u8 = "gx_ai";
    if (args.len > 0) {
        const first = args[0];
        if (std.mem.eql(u8, first, "--help") or std.mem.eql(u8, first, "-h")) {
            std.Io.File.stdout().writeStreamingAll(io,
                \\Usage: gx_ai init [name]
                \\
                \\Creates .env, data/<name>.json, README.md, and models/.
                \\
            ) catch {};
            return;
        }
        if (std.mem.startsWith(u8, first, "-")) {
            log.print("Unknown argument: {s}\nUsage: gx_ai init [name]\n", .{first});
            return error.UnknownArgument;
        }
        if (args.len > 1) {
            log.print("Too many arguments.\nUsage: gx_ai init [name]\n", .{});
            return error.TooManyArguments;
        }
        if (first.len > 0) name = first;
    } else {
        log.print("Model name (default: gx_ai): ", .{});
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
    // Display name must be safe inside one .env line and in the README title.
    const display_name = try sanitizeDisplayName(allocator, name);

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
    , .{ display_name, safe });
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

    // README with the train, check, run, env, and optional LM steps
    const readme = try std.fmt.allocPrint(allocator,
        \\# {s}
        \\
        \\Local gx_ai project. The commands below use `gx_ai`. If it is not installed, use `./zig-out/bin/gx_ai` from the gx_ai source folder.
        \\
        \\## Train
        \\
        \\```sh
        \\gx_ai train-qa --data data --out models/{s}.model
        \\```
        \\
        \\`data` can be one file or a folder. Supported formats:
        \\
        \\- `.json`: `[{{"q": "...", "a": "..."}}]` or `{{"facts": [...]}}`
        \\- `.jsonl`: one `{{"q": "...", "a": "..."}}` per line
        \\- `.txt`: `Q: ...` / `A: ...` blocks, or `question => answer` lines
        \\- `.csv`: `question,answer` (header optional)
        \\
        \\Empty questions and answers are skipped. Repeated facts are removed.
        \\
        \\Check the output:
        \\
        \\- `Parsed N facts from M file(s) (K skipped)` shows how many facts were read.
        \\- `Training accuracy: X/Y` should be close to Y/Y.
        \\- `Saved model to models/{s}.model` means the model was written.
        \\- `No training facts found` (exit code 2) means `data` has no valid facts.
        \\
        \\After you change the data, run the train command again.
        \\
        \\## Run
        \\
        \\```sh
        \\gx_ai serve --qa-model models/{s}.model
        \\```
        \\
        \\You can also run `gx_ai serve` alone: `.env` sets `GX_MODEL_PATH`, `GX_DATA_DIR`, and `GX_MODEL_NAME`.
        \\
        \\Open http://127.0.0.1:8080 and ask a question from your data. Or test with curl:
        \\
        \\```sh
        \\curl http://127.0.0.1:8080/v1/chat/completions \
        \\  -H "Content-Type: application/json" \
        \\  -d '{{"messages":[{{"role":"user","content":"Hello"}}]}}'
        \\```
        \\
        \\## `.env`
        \\
        \\- `GX_HOST` — bind address (default `127.0.0.1`)
        \\- `GX_PORT` — port (default `8080`)
        \\- `GX_MODEL_PATH` — trained `.model` file
        \\- `GX_MODEL_NAME` — name shown in the UI and API
        \\- `GX_DATA_DIR` — data file or folder
        \\- `GX_LM_MODEL`, `GX_LM_TOK` — optional LM model and tokenizer for hybrid mode
        \\- `GX_LM_OCTAL`, `GX_LM_FLOAT`, `GX_LM_TRINARY`, `GX_LM_MIXED`, `GX_TRINARY_TEXT` — optional LM precision and Trit Text modes
        \\- `GX_DOCS_DIR` — doc memory folder with `.txt`/`.md` files for grounded answers (default `docs`)
        \\- `GX_HISTORY_PATH` — chat history file (default `history/chat.json`)
        \\- `GX_TOP_K` — facts used per answer (default `3`)
        \\- `GX_API_TOKEN` — optional Bearer token for `/v1/*` routes
        \\- `GX_CORS_ORIGIN` — optional CORS origin
        \\- `GX_QA_REPHRASE` — set to `0`/`false`/`off` to skip LM rephrasing and return the exact QA answer (default on)
        \\
        \\## Optional: language model (LM)
        \\
        \\```sh
        \\gx_ai train-lm --corpus notes.txt --bpe --steps 2000 --save models/lm.model
        \\gx_ai merge --qa models/{s}.model --lm models/lm.model --out models/{s}-hybrid.model
        \\gx_ai serve --qa-model models/{s}-hybrid.model
        \\```
        \\
        \\`--corpus` is a UTF-8 text file or a folder of `.txt`/`.md` files. `--bpe` trains a tokenizer on the corpus and stores it in the LM file. `merge` puts the QA model and LM in one file (add `--tok <file>` for a separate tokenizer). Without merge, run `gx_ai serve --lm-model models/lm.model` or set `GX_LM_MODEL`.
        \\
        \\## Hybrid mode
        \\
        \\The QA classifier always picks the fact. Without an LM, its exact stored answer is the reply (the fast path). With an LM loaded, the server sends the selected fact to the LM as grounded context and returns the LM reply. Set `GX_QA_REPHRASE=0` to turn rephrasing off and get the exact QA answer instead. If the LM fails or returns empty text, the exact QA answer is the reply. Rephrased LM replies are not cached.
        \\
        \\The experimental `gx_ai rlm` command trains and runs a constant-state recurrent LM: `gx_ai rlm --corpus notes.txt --steps 500 --save models/rlm.model --prompt "Hello"`. Run `gx_ai rlm --help` for all options.
        \\
        \\## Commands and flags
        \\
        \\- `gx_ai init [name]` — create `.env`, sample data, `README.md`, and `models/`
        \\- `gx_ai train-qa --data <file-or-dir> --out <model.model> [--log <path>]` — train QA model (`.json/.jsonl/.txt/.csv`)
        \\- `gx_ai serve [options]` — start local HTTP server + web UI
        \\  - `--host <ip>` `--port <n>`
        \\  - `--log <path>` append terminal log lines to a file (UTC date and time; rotates at 10 MB, keeps one `.1` backup)
        \\  - `--qa-model <path>` trained QA/combined model
        \\  - `--data <dir>` training data dir
        \\  - `--docs <dir>` doc memory dir
        \\  - `--lm-model <path>` optional LM model
        \\  - `--lm-tok <path>` optional BPE tokenizer
        \\  - `--lm-octal` / `--lm-float` / `--lm-trinary` / `--lm-mixed` / `--trinary-text`
        \\  - `--history <path>` chat history
        \\- `gx_ai train-lm [options]` — train/run transformer LM
        \\  - `--corpus <path>` training text (`.txt/.md` file or dir)
        \\  - `--val <path>` validation text
        \\  - `--vocab <n>` BPE vocab size
        \\  - `--context <n>` context window (max tokens)
        \\  - `--embed <n>` embedding/hidden size
        \\  - `--heads <n>` attention heads
        \\  - `--layers <n>` transformer layers
        \\  - `--mlp <n>` feed-forward hidden size
        \\  - `--steps <n>` training steps
        \\  - `--accum <n>` gradient accumulation
        \\  - `--lr <n>` learning rate
        \\  - `--threads <n>` CPU threads (`0` = auto)
        \\  - `--eval-every <n>` validation loss interval
        \\  - `--save-every <n>` checkpoint interval
        \\  - `--save <path>` / `--load <path>` / `--tok <path>` model and tokenizer save/load
        \\  - `--log <path>` append terminal log lines to a file (rotates at 10 MB, keeps one `.1` backup)
        \\  - `--prompt <text>` / `--gen <n>` / `--temp <x>` generation
        \\  - `--no-kv-cache` disable persistent KV cache during generation
        \\  - `--grad-clip <x>` gradient clipping norm
        \\  - `--compact` / `--mixed-compact` inference-only or packed mixed save
        \\  - `--bpe` / `--byte` tokenizer mode
        \\  - `--octal-train` / `--trinary-train` / `--binary-train` / `--mixed-train` / `--float`
        \\- `gx_ai merge --qa <qa.model> --lm <lm.model> [--tok <tok.bin>] --out <combined.model> [--log <path>]`
        \\- `gx_ai qa-merge --out <merged.model> [--log <path>] <chunk1.model> <chunk2.model> ...`
        \\- `gx_ai eval --qa-model <path> [--set PATH] [--verbose] [--json] [--min-qa PCT] [--min-fallback PCT] [--log <path>]`
        \\- `gx_ai version` / `gx_ai upgrade`
        \\
    , .{ display_name, safe, safe, safe, safe, safe, safe });
    try writeFileIfMissing(io, "README.md", readme);

    log.print("Initialized gx_ai project.\n", .{});
    log.print("  .env\n", .{});
    log.print("  {s}\n", .{data_path});
    log.print("  README.md\n", .{});
    log.print("  models/\n", .{});
    log.print("\nNext:\n  gx_ai train-qa --data data --out models/{s}.model\n  gx_ai serve --qa-model models/{s}.model\n", .{ safe, safe });
}

/// Make a name safe for one `.env` line and text files: control characters
/// and characters with special meaning in `.env` become `-`.
fn sanitizeDisplayName(allocator: std.mem.Allocator, name: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    for (name) |c| {
        const ok = c >= 0x20 and c < 0x7f and c != '#' and c != '=' and c != '"' and c != '\'';
        try out.append(allocator, if (ok) c else '-');
    }
    const trimmed = std.mem.trim(u8, out.items, " \t\r\n");
    const limited = if (trimmed.len > 64) trimmed[0..64] else trimmed;
    if (limited.len == 0) return try allocator.dupe(u8, "gx_ai");
    return try allocator.dupe(u8, limited);
}

fn writeFileIfMissing(io: std.Io, path: []const u8, content: []const u8) !void {
    std.Io.Dir.cwd().access(io, path, .{}) catch {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = content });
        return;
    };
    log.print("  (skip existing {s})\n", .{path});
}

test "display name is safe for .env lines" {
    const a = std.testing.allocator;
    const n = try sanitizeDisplayName(a, "My Bot\nGX_API_TOKEN=evil#1");
    defer a.free(n);
    try std.testing.expectEqualStrings("My Bot-GX_API_TOKEN-evil-1", n);
    const quoted = try sanitizeDisplayName(a, "a\"b'c");
    defer a.free(quoted);
    try std.testing.expectEqualStrings("a-b-c", quoted);
    const empty = try sanitizeDisplayName(a, "   ");
    defer a.free(empty);
    try std.testing.expectEqualStrings("gx_ai", empty);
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

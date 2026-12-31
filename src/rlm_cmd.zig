//! Train/run the constant-state recurrent LM (Rule 2 prototype).
//! Usage: gx_ai rlm --corpus text.txt --save rlm.model --steps 500 --prompt "Hello"

const std = @import("std");
const log = @import("log.zig");
const rlm = @import("rlm.zig");
const tokenizer = @import("tokenizer.zig");

const Options = struct {
    corpus_path: ?[]const u8 = null,
    save_path: ?[]const u8 = "rlm.model",
    load_path: ?[]const u8 = null,
    prompt: []const u8 = "Hello",
    steps: usize = 300,
    gen_len: usize = 80,
    temperature: f64 = 0.8,
    embed_dim: usize = 64,
    hidden_dim: usize = 128,
    layers: usize = 1,
    lr: f64 = 0.01,
    log_path: ?[]const u8 = null,
};

fn nextValue(args: []const []const u8, i: *usize, inline_value: ?[]const u8, flag: []const u8) ![]const u8 {
    if (inline_value) |v| return v;
    if (i.* + 1 >= args.len) {
        log.print("Missing value for {s}\n", .{flag});
        return error.MissingValue;
    }
    i.* += 1;
    return args[i.*];
}

fn parseArgs(args: []const []const u8) !Options {
    var opts = Options{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        const eq = std.mem.indexOfScalar(u8, raw, '=');
        const a = if (eq) |idx| raw[0..idx] else raw;
        const val: ?[]const u8 = if (eq) |idx| raw[idx + 1 ..] else null;
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            return error.Help;
        } else if (std.mem.eql(u8, a, "--corpus")) {
            opts.corpus_path = try nextValue(args, &i, val, a);
        } else if (std.mem.eql(u8, a, "--save") or std.mem.eql(u8, a, "--out")) {
            opts.save_path = try nextValue(args, &i, val, a);
        } else if (std.mem.eql(u8, a, "--load")) {
            opts.load_path = try nextValue(args, &i, val, a);
        } else if (std.mem.eql(u8, a, "--prompt")) {
            opts.prompt = try nextValue(args, &i, val, a);
        } else if (std.mem.eql(u8, a, "--steps")) {
            const v = try nextValue(args, &i, val, a);
            opts.steps = std.fmt.parseInt(usize, v, 10) catch opts.steps;
        } else if (std.mem.eql(u8, a, "--gen")) {
            const v = try nextValue(args, &i, val, a);
            opts.gen_len = std.fmt.parseInt(usize, v, 10) catch opts.gen_len;
        } else if (std.mem.eql(u8, a, "--temp")) {
            const v = try nextValue(args, &i, val, a);
            opts.temperature = std.fmt.parseFloat(f64, v) catch opts.temperature;
        } else if (std.mem.eql(u8, a, "--embed")) {
            const v = try nextValue(args, &i, val, a);
            opts.embed_dim = std.fmt.parseInt(usize, v, 10) catch opts.embed_dim;
        } else if (std.mem.eql(u8, a, "--hidden")) {
            const v = try nextValue(args, &i, val, a);
            opts.hidden_dim = std.fmt.parseInt(usize, v, 10) catch opts.hidden_dim;
        } else if (std.mem.eql(u8, a, "--layers")) {
            const v = try nextValue(args, &i, val, a);
            opts.layers = std.fmt.parseInt(usize, v, 10) catch opts.layers;
        } else if (std.mem.eql(u8, a, "--lr")) {
            const v = try nextValue(args, &i, val, a);
            opts.lr = std.fmt.parseFloat(f64, v) catch opts.lr;
        } else if (std.mem.eql(u8, a, "--log")) {
            opts.log_path = try nextValue(args, &i, val, a);
        }
    }
    return opts;
}

const help_text =
    \\Usage: gx_ai rlm [options]
    \\
    \\gx_ai rlm - constant-state recurrent LM (Rule 2 prototype)
    \\
    \\Options:
    \\  --corpus <path>   Text corpus to train on
    \\  --save <path>     Save model (default: rlm.model; --out alias)
    \\  --load <path>     Load existing model
    \\  --prompt <text>   Prompt for generation
    \\  --steps <n>       Training steps (default: 300)
    \\  --gen <n>         Tokens to generate (default: 80)
    \\  --temp <f>        Temperature (default: 0.8)
    \\  --embed <n>       Embedding dim (default: 64)
    \\  --hidden <n>      Hidden dim (default: 128)
    \\  --layers <n>      Layers (default: 1)
    \\  --lr <f>          Learning rate (default: 0.01)
    \\  --log <path>      Write terminal log lines to this file
    \\
;

fn printHelp(io: std.Io) void {
    std.Io.File.stdout().writeStreamingAll(io, help_text) catch {};
}

pub fn runMain(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    const opts = parseArgs(args) catch |err| switch (err) {
        error.Help => {
            printHelp(io);
            return;
        },
        else => return err,
    };
    try log.init(io, opts.log_path);
    defer log.deinit();
    const stdout_file = std.Io.File.stdout();
    var buf: [4096]u8 = undefined;
    var w = stdout_file.writer(io, &buf);
    try runWithOptions(allocator, io, opts, &w.interface);
    try w.interface.flush();
}

fn runWithOptions(allocator: std.mem.Allocator, io: std.Io, opts: Options, out_writer: *std.Io.Writer) !void {
    const corpus_owned: ?[]u8 = if (opts.corpus_path) |p|
        try std.Io.Dir.cwd().readFileAlloc(io, p, allocator, .limited(32 * 1024 * 1024))
    else
        null;
    defer if (corpus_owned) |c| allocator.free(c);
    const corpus: []const u8 = corpus_owned orelse
        "Hello world. This is a tiny recurrent model. It keeps constant memory state. ";

    const tokens = try tokenizer.ByteTokenizer.encode(allocator, corpus);
    defer allocator.free(tokens);

    var model = if (opts.load_path) |p| blk: {
        const m = try rlm.RecurrentModel.load(allocator, io, p);
        log.print("Loaded RLM from {s} ({d} params)\n", .{ p, m.parameterCount() });
        break :blk m;
    } else blk: {
        const cfg = rlm.Config{
            .vocab_size = tokenizer.ByteTokenizer.vocab_size,
            .embed_dim = opts.embed_dim,
            .hidden_dim = opts.hidden_dim,
            .n_layers = opts.layers,
            .learning_rate = opts.lr,
        };
        var prng = std.Random.DefaultPrng.init(0xBEEF);
        const m = try rlm.RecurrentModel.init(allocator, cfg, prng.random());
        log.print("Created RLM: {d} params (embed={d} hidden={d} layers={d})\n", .{ m.parameterCount(), opts.embed_dim, opts.hidden_dim, opts.layers });
        break :blk m;
    };
    defer model.deinit();

    if (opts.corpus_path != null or opts.load_path == null) {
        if (tokens.len < 2) return error.CorpusTooSmall;
        const block: usize = 64;
        log.print("Training {d} steps (constant-state RNN, no KV cache)...\n", .{opts.steps});
        var prng = std.Random.DefaultPrng.init(0xC0FFEE);
        const rng = prng.random();
        var loss_avg: f64 = 0.0;
        for (0..opts.steps) |step| {
            const start = rng.intRangeLessThan(usize, 0, tokens.len - 2);
            const end = @min(start + block, tokens.len);
            const loss = try model.trainStep(allocator, tokens[start..end]);
            loss_avg += loss;
            if ((step + 1) % 50 == 0 or step + 1 == opts.steps) {
                log.print("step {d}/{d} loss={d:.4}\n", .{ step + 1, opts.steps, loss_avg / @as(f64, @floatFromInt(@min(step + 1, @as(usize, 50)))) });
                if ((step + 1) % 50 == 0) loss_avg = 0.0;
            }
        }
        if (opts.save_path) |p| {
            try model.save(io, p);
            log.print("Saved RLM to {s}\n", .{p});
        }
    }

    const prompt_tokens = try tokenizer.ByteTokenizer.encode(allocator, opts.prompt);
    defer allocator.free(prompt_tokens);
    var prng2 = std.Random.DefaultPrng.init(42);
    const out = try model.generate(allocator, prompt_tokens, opts.gen_len, opts.temperature, prng2.random());
    defer allocator.free(out);

    // print as bytes
    try out_writer.writeAll("\nPrompt: ");
    try out_writer.writeAll(opts.prompt);
    try out_writer.writeAll("\n---\n");
    for (out) |t| {
        const b: u8 = @intCast(t % 256);
        try out_writer.writeByte(b);
    }
    try out_writer.writeAll("\n");
}

test "rlm CLI defaults and flag parsing" {
    const defaults = try parseArgs(&.{});
    try std.testing.expect(defaults.corpus_path == null);
    try std.testing.expectEqualStrings("rlm.model", defaults.save_path.?);
    try std.testing.expect(defaults.load_path == null);
    try std.testing.expectEqualStrings("Hello", defaults.prompt);
    try std.testing.expectEqual(@as(usize, 300), defaults.steps);
    try std.testing.expectEqual(@as(usize, 80), defaults.gen_len);
    try std.testing.expectApproxEqAbs(0.8, defaults.temperature, 1e-12);
    try std.testing.expectEqual(@as(usize, 64), defaults.embed_dim);
    try std.testing.expectEqual(@as(usize, 128), defaults.hidden_dim);
    try std.testing.expectEqual(@as(usize, 1), defaults.layers);
    try std.testing.expectApproxEqAbs(0.01, defaults.lr, 1e-12);

    const opts = try parseArgs(&.{
        "--corpus", "notes.txt", "--out", "tiny.model", "--load", "old.model",
        "--prompt", "Hi there", "--steps", "12", "--gen", "7", "--temp", "0.5",
        "--embed", "8", "--hidden", "16", "--layers", "2", "--lr", "0.02",
    });
    try std.testing.expectEqualStrings("notes.txt", opts.corpus_path.?);
    try std.testing.expectEqualStrings("tiny.model", opts.save_path.?);
    try std.testing.expectEqualStrings("old.model", opts.load_path.?);
    try std.testing.expectEqualStrings("Hi there", opts.prompt);
    try std.testing.expectEqual(@as(usize, 12), opts.steps);
    try std.testing.expectEqual(@as(usize, 7), opts.gen_len);
    try std.testing.expectApproxEqAbs(0.5, opts.temperature, 1e-12);
    try std.testing.expectEqual(@as(usize, 8), opts.embed_dim);
    try std.testing.expectEqual(@as(usize, 16), opts.hidden_dim);
    try std.testing.expectEqual(@as(usize, 2), opts.layers);
    try std.testing.expectApproxEqAbs(0.02, opts.lr, 1e-12);
}

test "rlm CLI accepts --flag=value and help" {
    const opts = try parseArgs(&.{
        "--corpus=notes.txt", "--save=saved.model", "--prompt=Test", "--steps=5",
        "--embed=4", "--hidden=6", "--layers=2", "--temp=0.25", "--lr=0.05", "--gen=3",
        "--log=rlm.log",
    });
    try std.testing.expectEqualStrings("notes.txt", opts.corpus_path.?);
    try std.testing.expectEqualStrings("saved.model", opts.save_path.?);
    try std.testing.expectEqualStrings("Test", opts.prompt);
    try std.testing.expectEqual(@as(usize, 5), opts.steps);
    try std.testing.expectEqual(@as(usize, 4), opts.embed_dim);
    try std.testing.expectEqual(@as(usize, 6), opts.hidden_dim);
    try std.testing.expectEqual(@as(usize, 2), opts.layers);
    try std.testing.expectApproxEqAbs(0.25, opts.temperature, 1e-12);
    try std.testing.expectApproxEqAbs(0.05, opts.lr, 1e-12);
    try std.testing.expectEqual(@as(usize, 3), opts.gen_len);
    try std.testing.expectEqualStrings("rlm.log", opts.log_path.?);

    try std.testing.expectError(error.Help, parseArgs(&.{"--help"}));
    try std.testing.expectError(error.Help, parseArgs(&.{"-h"}));
    try std.testing.expectError(error.MissingValue, parseArgs(&.{"--corpus"}));
}

test "rlm CLI keeps defaults on invalid numeric values" {
    const opts = try parseArgs(&.{
        "--steps", "nope", "--gen", "nope", "--embed", "nope", "--hidden", "nope",
        "--layers", "nope", "--temp", "nope", "--lr", "nope",
    });
    try std.testing.expectEqual(@as(usize, 300), opts.steps);
    try std.testing.expectEqual(@as(usize, 80), opts.gen_len);
    try std.testing.expectEqual(@as(usize, 64), opts.embed_dim);
    try std.testing.expectEqual(@as(usize, 128), opts.hidden_dim);
    try std.testing.expectEqual(@as(usize, 1), opts.layers);
    try std.testing.expectApproxEqAbs(0.8, opts.temperature, 1e-12);
    try std.testing.expectApproxEqAbs(0.01, opts.lr, 1e-12);
}

test "rlm command trains, saves, and reloads a tiny model" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];
    const corpus_path = try std.fs.path.join(a, &.{ dir, "corpus.txt" });
    defer a.free(corpus_path);
    const model_path = try std.fs.path.join(a, &.{ dir, "tiny.model" });
    defer a.free(model_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = corpus_path, .data = "abcabcabcabc" });

    var out1: std.Io.Writer.Allocating = .init(a);
    defer out1.deinit();
    const train_opts = Options{
        .corpus_path = corpus_path,
        .save_path = model_path,
        .prompt = "ab",
        .steps = 1,
        .gen_len = 2,
        .embed_dim = 4,
        .hidden_dim = 8,
        .layers = 1,
    };
    try runWithOptions(a, io, train_opts, &out1.writer);
    try std.testing.expect(std.mem.indexOf(u8, out1.written(), "Prompt: ab") != null);
    var loaded = try rlm.RecurrentModel.load(a, io, model_path);
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 1), loaded.step_count);

    var out2: std.Io.Writer.Allocating = .init(a);
    defer out2.deinit();
    const load_opts = Options{
        .load_path = model_path,
        .prompt = "ab",
        .gen_len = 1,
        .temperature = 0.0,
    };
    try runWithOptions(a, io, load_opts, &out2.writer);
    try std.testing.expect(std.mem.indexOf(u8, out2.written(), "Prompt: ab") != null);
}

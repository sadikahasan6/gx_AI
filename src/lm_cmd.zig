//! Tiny transformer language model demo / teaching tool.
//!
//! Train on the built-in English sample or your own text file, save the model,
//! then load it later to generate text.
//!
//! Examples:
//!   zig build lm -Doptimize=ReleaseFast
//!   zig build lm -Doptimize=ReleaseFast -- --corpus notes.txt --steps 2000 --save model.bin
//!   zig build lm -Doptimize=ReleaseFast -- --load model.bin --prompt "The law of motion" --gen 120

const std = @import("std");
const LanguageModel = @import("lm.zig").LanguageModel;
const LanguageModelConfig = @import("lm.zig").Config;
const ByteTokenizer = @import("tokenizer.zig").ByteTokenizer;
const BpeTokenizer = @import("bpe.zig").BpeTokenizer;
const lm_bundle = @import("lm_bundle.zig");

const builtin_corpus =
    \\English is a language used for everyday conversation and learning.
    \\Science studies nature by asking questions and testing ideas.
    \\A force can change the motion of an object.
    \\Energy is the ability to do work.
    \\Water freezes at zero degrees Celsius and boils at one hundred degrees Celsius.
    \\The Earth moves around the Sun once each year.
    \\Plants use light to make food in a process called photosynthesis.
    \\A good explanation is clear, simple, and based on evidence.
    \\Practice helps you learn new words and new ideas.
    \\Hello. How can I help you today?
    \\I can explain a topic step by step.
    \\The answer depends on the facts we know.
    \\
;

const Schedule = enum { cosine, linear, constant };

const Options = struct {
    corpus_path: ?[]const u8 = null,
    save_path: ?[]const u8 = null,
    load_path: ?[]const u8 = null,
    tok_path: ?[]const u8 = null,
    bundle_path: ?[]const u8 = null,
    prompt: []const u8 = "Hello",
    steps: usize = 600,
    gen: usize = 120,
    temperature: f64 = 0.8,
    context_len: usize = 32,
    embed_dim: usize = 48,
    n_heads: usize = 4,
    n_layers: usize = 2,
    mlp_dim: usize = 96,
    learning_rate: f64 = 0.01,
    lr_given: bool = false,
    vocab_size: usize = 512,
    use_bpe: bool = false,
    save_every: usize = 0,
    threads: usize = 0, // 0 = one per CPU
    accum: usize = 1,
    grad_clip: f64 = 1.0,
    schedule: Schedule = .cosine,
    warmup: usize = 0, // 0 = 5% of steps
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    return run(init, allocator, args[1..]);
}

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    const opts = parseArgs(args) catch |err| {
        if (err == error.Help) return;
        printUsage();
        return err;
    };

    const threads = if (opts.threads == 0) (std.Thread.getCpuCount() catch 1) else opts.threads;
    @import("lm.zig").setThreads(threads);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    const corpus = if (opts.corpus_path) |path|
        try loadCorpus(allocator, io, path)
    else
        try allocator.dupe(u8, builtin_corpus);

    var bpe: ?BpeTokenizer = null;
    defer if (bpe) |*t| t.deinit();
    var loaded_model: ?LanguageModel = null;

    // Load bundle if --load points to a bundle, or --bundle given for loading.
    const bundle_load_path = opts.load_path orelse opts.bundle_path;
    if (bundle_load_path) |bp| {
        if (lm_bundle.load(allocator, io, bp)) |bundle| {
            loaded_model = bundle.model;
            bpe = bundle.tok;
            std.debug.print("Loaded LM bundle from {s} ({d} parameters, vocab {d})\n", .{
                bp,
                loaded_model.?.parameterCount(),
                if (bpe) |*t| t.vocabSize() else ByteTokenizer.vocab_size,
            });
        } else |_| {
            // not a bundle; fall back below
        }
    }

    if (bpe == null) {
        if (opts.tok_path) |tp| {
            bpe = BpeTokenizer.load(allocator, io, tp) catch null;
            if (bpe) |*t| {
                std.debug.print("Loaded BPE tokenizer from {s} (vocab {d})\n", .{ tp, t.vocabSize() });
            }
        }
    }
    if (bpe == null and opts.use_bpe) {
        var t = try BpeTokenizer.init(allocator);
        try t.train(corpus, opts.vocab_size);
        std.debug.print("Trained BPE tokenizer (vocab {d})\n", .{t.vocabSize()});
        bpe = t;
        if (opts.tok_path) |tp| {
            try bpe.?.save(io, tp);
            std.debug.print("Saved tokenizer to {s}\n", .{tp});
        }
    }

    const vocab_size: usize = if (bpe) |*t| t.vocabSize() else ByteTokenizer.vocab_size;

    var model = if (loaded_model) |m| m else if (opts.load_path) |path| blk: {
        var loaded = try LanguageModel.load(allocator, io, path);
        std.debug.print("Loaded model from {s} ({d} parameters)\n", .{ path, loaded.parameterCount() });
        break :blk loaded;
    } else blk: {
        const cfg = LanguageModelConfig{
            .vocab_size = vocab_size,
            .context_len = opts.context_len,
            .embed_dim = opts.embed_dim,
            .n_heads = opts.n_heads,
            .n_layers = opts.n_layers,
            .mlp_dim = opts.mlp_dim,
            .learning_rate = opts.learning_rate,
        };
        var fresh = try LanguageModel.init(allocator, cfg, rng);
        std.debug.print("Created model: {d} parameters (vocab {d})\n", .{ fresh.parameterCount(), vocab_size });
        break :blk fresh;
    };
    defer model.deinit();
    if (loaded_model != null and opts.lr_given) model.config.learning_rate = opts.learning_rate;

    const should_train = opts.load_path == null or opts.corpus_path != null;

    const tokens = if (bpe) |*t|
        try t.encode(allocator, corpus)
    else
        try ByteTokenizer.encode(allocator, corpus);
    defer allocator.free(tokens);

    var final_step: usize = 0;
    if (should_train) {
        const block = model.config.context_len;
        if (tokens.len <= block) {
            std.debug.print("Corpus is too small: need more than {d} tokens.\n", .{block});
            return error.CorpusTooSmall;
        }

        var start_step: usize = 0;
        if (opts.load_path orelse opts.bundle_path) |resume_path| {
            if (readProgressStep(allocator, io, resume_path)) |st| {
                start_step = st;
                std.debug.print("Resuming from step {d} (target {d}).\n", .{ st, opts.steps });
            }
        }
        final_step = start_step;

        if (start_step >= opts.steps) {
            std.debug.print("Already at step {d} (target {d}); nothing to train.\n", .{ start_step, opts.steps });
        } else {
            const accum = @max(opts.accum, 1);
            const warmup = if (opts.warmup > 0) opts.warmup else @max(opts.steps / 20, 1);
            const base_lr = model.config.learning_rate;
            std.debug.print(
                "Training on {d} tokens from step {d} to {d} (context {d}, accum {d}, threads {d}, schedule {s})...\n",
                .{ tokens.len, start_step, opts.steps, block, accum, threads, @tagName(opts.schedule) },
            );
            var step = start_step;
            while (step < opts.steps) : (step += 1) {
                model.config.learning_rate = lrAt(base_lr, step, opts.steps, warmup, opts.schedule);
                model.beginBatch();
                var loss_sum: f64 = 0;
                for (0..accum) |_| {
                    const max_start = tokens.len - block - 1;
                    const start = rng.uintLessThan(usize, max_start + 1);
                    loss_sum += try model.accumulateStep(tokens[start .. start + block], tokens[start + 1 .. start + block + 1]);
                }
                model.finishBatch(opts.grad_clip);
                const loss = loss_sum / @as(f64, @floatFromInt(accum));
                final_step = step + 1;
                if (step == start_step or (step + 1) % 100 == 0 or step + 1 == opts.steps) {
                    std.debug.print("step {d:>5}  loss {d:.4}  lr {d:.5}\n", .{ step + 1, loss, model.config.learning_rate });
                }
                if (opts.save_every > 0 and (step + 1) % opts.save_every == 0) {
                    const cp = opts.bundle_path orelse opts.save_path;
                    if (cp) |p| {
                        try lm_bundle.save(allocator, io, p, &model, if (bpe) |*t| t else null);
                        writeProgressStep(allocator, io, p, step + 1);
                        std.debug.print("  checkpoint saved to {s} (step {d})\n", .{ p, step + 1 });
                    }
                }
            }
        }
    } else {
        std.debug.print("Skipping training (loaded model, no --corpus given).\n", .{});
    }

    // Save as a single .model bundle by default.
    const out_path = opts.bundle_path orelse opts.save_path;
    if (out_path) |path| {
        try lm_bundle.save(allocator, io, path, &model, if (bpe) |*t| t else null);
        if (should_train) writeProgressStep(allocator, io, path, final_step);
        std.debug.print("Saved model to {s} (step {d})\n", .{ path, final_step });
    }
    // Optional: also save separate tokenizer if explicitly requested.
    if (opts.tok_path) |tp| {
        if (bpe) |*t| {
            try t.save(io, tp);
            std.debug.print("Saved tokenizer to {s}\n", .{tp});
        }
    }

    const prompt_tokens = if (bpe) |*t|
        try t.encode(allocator, opts.prompt)
    else
        try ByteTokenizer.encode(allocator, opts.prompt);
    defer allocator.free(prompt_tokens);
    const out_tokens = try model.generate(allocator, prompt_tokens, opts.gen, opts.temperature, rng);
    defer allocator.free(out_tokens);
    const generated = if (bpe) |*t|
        try t.decode(allocator, out_tokens)
    else
        try ByteTokenizer.decode(allocator, out_tokens);
    defer allocator.free(generated);
    std.debug.print("\nPrompt: {s}\n---\n{s}\n", .{ opts.prompt, generated });
}

fn parseArgs(args: []const []const u8) !Options {
    var opts = Options{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return error.Help;
        } else if (std.mem.eql(u8, arg, "--corpus")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.corpus_path = args[i];
        } else if (std.mem.eql(u8, arg, "--save") or std.mem.eql(u8, arg, "--out")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.save_path = args[i];
        } else if (std.mem.eql(u8, arg, "--load")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.load_path = args[i];
        } else if (std.mem.eql(u8, arg, "--tok")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.tok_path = args[i];
        } else if (std.mem.eql(u8, arg, "--bpe")) {
            opts.use_bpe = true;
        } else if (std.mem.eql(u8, arg, "--vocab")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.vocab_size = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--save-every")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.save_every = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--bundle")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.bundle_path = args[i];
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.prompt = args[i];
        } else if (std.mem.eql(u8, arg, "--steps")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--gen")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.gen = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--temp")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.temperature = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, arg, "--context")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.context_len = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--embed")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.embed_dim = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--heads")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.n_heads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--layers")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.n_layers = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--mlp")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.mlp_dim = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.learning_rate = try std.fmt.parseFloat(f64, args[i]);
            opts.lr_given = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.threads = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--accum")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.accum = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--grad-clip")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.grad_clip = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, arg, "--schedule")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.schedule = if (std.mem.eql(u8, args[i], "constant"))
                .constant
            else if (std.mem.eql(u8, args[i], "linear"))
                .linear
            else if (std.mem.eql(u8, args[i], "cosine"))
                .cosine
            else
                return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            opts.warmup = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            return error.UnknownArgument;
        }
    }
    return opts;
}

fn progressPath(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}.progress", .{path});
}

fn readProgressStep(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ?usize {
    const pp = progressPath(allocator, path) catch return null;
    defer allocator.free(pp);
    const data = std.Io.Dir.cwd().readFileAlloc(io, pp, allocator, .limited(256)) catch return null;
    defer allocator.free(data);
    return std.fmt.parseInt(usize, std.mem.trim(u8, data, " \t\r\n"), 10) catch null;
}

fn writeProgressStep(allocator: std.mem.Allocator, io: std.Io, path: []const u8, step: usize) void {
    const pp = progressPath(allocator, path) catch return;
    defer allocator.free(pp);
    const content = std.fmt.allocPrint(allocator, "{d}\n", .{step}) catch return;
    defer allocator.free(content);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = pp, .data = content }) catch {};
}

/// Warmup then cosine/linear decay down to 10% of the base rate.
fn lrAt(base: f64, step: usize, total: usize, warmup: usize, schedule: Schedule) f64 {
    if (warmup > 0 and step < warmup) {
        const t = @as(f64, @floatFromInt(step + 1)) / @as(f64, @floatFromInt(warmup));
        return base * @min(t, 1.0);
    }
    if (schedule == .constant or total <= warmup + 1) return base;
    const progress = @as(f64, @floatFromInt(step - warmup)) / @as(f64, @floatFromInt(total - warmup));
    const p = @min(@max(progress, 0.0), 1.0);
    return switch (schedule) {
        .cosine => base * (0.1 + 0.9 * 0.5 * (1.0 + @cos(std.math.pi * p))),
        .linear => base * (1.0 - 0.9 * p),
        .constant => base,
    };
}

fn loadCorpus(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    if (std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true })) |d| {
        var dir = d;
        defer dir.close(io);
        var names = std.ArrayList([]u8).empty;
        defer { for (names.items) |n| allocator.free(n); names.deinit(allocator); }
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file) continue;
            const is_txt = std.mem.endsWith(u8, entry.name, ".txt") or std.mem.endsWith(u8, entry.name, ".md");
            if (!is_txt) continue;
            try names.append(allocator, try allocator.dupe(u8, entry.name));
        }
        std.mem.sort([]u8, names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool { return std.mem.order(u8, a, b) == .lt; }
        }.lt);
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        for (names.items) |name| {
            const full = try std.fs.path.join(allocator, &.{ path, name });
            defer allocator.free(full);
            const data = std.Io.Dir.cwd().readFileAlloc(io, full, allocator, .limited(8 * 1024 * 1024)) catch continue;
            defer allocator.free(data);
            try out.appendSlice(allocator, data);
            try out.append(allocator, '\n');
        }
        if (out.items.len == 0) return error.EmptyCorpus;
        std.debug.print("Loaded corpus from dir {s} ({d} files, {d} bytes)\n", .{ path, names.items.len, out.items.len });
        return out.toOwnedSlice(allocator);
    } else |_| {
        return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(16 * 1024 * 1024));
    }
}

fn printUsage() void {
    std.debug.print(
        \\Usage: zig build lm -Doptimize=ReleaseFast -- [options]
        \\
        \\Options:
        \\  --corpus <path>   Train on a UTF-8 text file (default: built-in sample)
        \\  --save <path>     Save trained model to a binary file
        \\  --load <path>     Load a saved model instead of creating a new one
        \\  --prompt <text>   Prompt to generate from (default: "Hello")
        \\  --steps <n>       Training steps (default: 600)
        \\  --gen <n>         Bytes/tokens to generate (default: 120)
        \\  --temp <x>        Sampling temperature, 0=greedy (default: 0.8)
        \\  --context <n>     Context length for a new model (default: 32)
        \\  --embed <n>       Embedding size for a new model (default: 48)
        \\  --heads <n>       Attention heads for a new model (default: 4)
        \\  --layers <n>      Transformer layers for a new model (default: 2)
        \\  --mlp <n>         MLP hidden size for a new model (default: 96)
        \\  --lr <x>          Learning rate for a new model (default: 0.01)
        \\  --threads <n>     Worker threads for training (default: one per CPU)
        \\  --accum <n>       Micro-batches per update (default: 1)
        \\  --grad-clip <x>   Gradient clipping norm, 0 disables (default: 1.0)
        \\  --schedule <s>    LR schedule: cosine, linear, constant (default: cosine)
        \\  --warmup <n>      Warmup steps (default: 5% of steps)
        \\  --save-every <n>  Save a checkpoint every n steps
        \\  --help            Show this help
        \\
        \\Examples:
        \\  zig build lm -Doptimize=ReleaseFast
        \\  zig build lm -Doptimize=ReleaseFast -- --corpus notes.txt --steps 3000 --save lm.bin
        \\  zig build lm -Doptimize=ReleaseFast -- --load lm.bin --prompt "Science is" --gen 160
        \\
    , .{});
}

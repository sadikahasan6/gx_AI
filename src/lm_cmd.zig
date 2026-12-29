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
    export_ternary_path: ?[]const u8 = null,
    budget_mb: ?f64 = null,
    prompt: []const u8 = "Hello",
    steps: usize = 600,
    gen: usize = 120,
    temperature: f64 = 0.8,
    context_len: usize = 32,
    embed_dim: usize = 48,
    n_heads: usize = 4,
    n_layers: usize = 2,
    mlp_dim: usize = 96,
    learning_rate: f64 = 0.003,
    lr_given: bool = false,
    vocab_size: usize = 512,
    use_bpe: bool = true,
    bpe_explicit: bool = false,
    save_every: usize = 0,
    threads: usize = 0, // 0 = one per CPU
    accum: usize = 8,
    grad_clip: f64 = 1.0,
    schedule: Schedule = .cosine,
    warmup: usize = 0, // 0 = 5% of steps (fresh runs); 0 on resume keeps continuity
    eval_path: ?[]const u8 = null,
    eval_every: usize = 100,
    eval_batches: usize = 8,
    compact: bool = false,
    mixed_compact: bool = false,
    trinary: bool = false,
    trinary_train: bool = false,
    octal: bool = false,
    octal_train: bool = false,
    binary: bool = false,
    binary_train: bool = false,
    mixed: bool = false,
    mixed_train: bool = false,
    float: bool = false,
    kv_cache: bool = true,
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    return run(init, allocator, args[1..]);
}

pub fn run(init: std.process.Init, _allocator: std.mem.Allocator, args: []const []const u8) !void {
    _ = _allocator;
    const allocator = std.heap.page_allocator;
    const io = init.io;
    const opts = parseArgs(args) catch |err| {
        if (err == error.Help) {
            std.Io.File.stdout().writeStreamingAll(io, usage_text) catch {};
            return;
        }
        // parseArgs already printed a specific message for arg/value errors.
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
    var corpus_freed = false;
    defer if (!corpus_freed) allocator.free(corpus);

    var bpe: ?BpeTokenizer = null;
    defer if (bpe) |*t| t.deinit();
    var loaded_model: ?LanguageModel = null;

    // Load bundle if --load points to a bundle, or --bundle given for loading.
    const bundle_load_path = opts.load_path orelse opts.bundle_path;
    if (bundle_load_path) |bp| {
        // Try mmap-backed bundle load first (keeps packed weights zero-copy).
        if (lm_bundle.load(allocator, io, bp)) |bundle| {
            var b = bundle;
            var m = b.model;
            m.mmap_data = b.mmap_data;
            b.mmap_data = null;
            b.moved = true;
            loaded_model = m;
            bpe = b.tok;
            b.tok = null;
            b.deinit();
            std.debug.print("Loaded LM bundle from {s} ({d} parameters, vocab {d}, step {d})\n", .{
                bp,
                loaded_model.?.parameterCount(),
                if (bpe) |*t| t.vocabSize() else ByteTokenizer.vocab_size,
                loaded_model.?.step_count,
            });
        } else |_| {
            if (std.Io.Dir.cwd().readFileAlloc(io, bp, allocator, .limited(1024 * 1024 * 1024))) |raw| {
                defer allocator.free(raw);
                if (lm_bundle.isBundleBytes(raw)) {
                    var bundle = try lm_bundle.loadFromBytes(allocator, raw);
                    const m = bundle.model;
                    loaded_model = m;
                    bpe = bundle.tok;
                    bundle.tok = null;
                    bundle.moved = true;
                    bundle.deinit();
                    std.debug.print("Loaded LM bundle from {s} ({d} parameters, vocab {d}, step {d})\n", .{
                        bp,
                        loaded_model.?.parameterCount(),
                        if (bpe) |*t| t.vocabSize() else ByteTokenizer.vocab_size,
                        loaded_model.?.step_count,
                    });
                }
            } else |_| {}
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
    const loaded_any = loaded_model != null or opts.load_path != null;
    if (bpe == null and opts.use_bpe and (!loaded_any or opts.bpe_explicit)) {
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
    if (opts.lr_given) model.config.learning_rate = opts.learning_rate;
    if (bpe) |*t| {
        if (t.vocabSize() != model.config.vocab_size) {
            std.debug.print("Tokenizer vocab {d} does not match model vocab {d}.\n", .{ t.vocabSize(), model.config.vocab_size });
            return error.InvalidValue;
        }
    } else if (model.config.vocab_size != ByteTokenizer.vocab_size) {
        std.debug.print("Model expects vocab {d}; load its BPE tokenizer with --tok or use its bundle.\n", .{model.config.vocab_size});
        return error.InvalidValue;
    }

    if (opts.export_ternary_path) |tp| {
        if (opts.budget_mb) |mb| {
            const budget_bytes: usize = @intFromFloat(@max(0.0, mb * 1024.0 * 1024.0));
            var plan = model.planQuantization(allocator, budget_bytes) catch |err| {
                std.debug.print("LP quant plan failed: {s} (budget {d} bytes)\n", .{@errorName(err), budget_bytes});
                if (err == error.BudgetTooSmall) {
                    std.debug.print("Even the smallest all-ternary plan exceeds the budget; try --budget-mb larger.\n", .{});
                }
                return error.InvalidValue;
            };
            defer plan.deinit(allocator);
            std.debug.print("LP quant plan: budget={d:.2} MB target_bytes={d} planned_bytes={d} objective={d:.6}\n", .{ mb, budget_bytes, plan.total_bytes, plan.objective });
            var kept: usize = 0;
            for (plan.keep_f32) |k| { if (k) kept += 1; }
            std.debug.print("  kept_f32_params={d}/{d}\n", .{ kept, plan.keep_f32.len });
            try model.saveTernaryPlanned(io, tp, &plan);
            std.debug.print("Exported planned ternary model to {s}\n", .{tp});
        } else {
            try model.saveTernary(io, tp);
            std.debug.print("Exported ternary model to {s} (1.58-bit weights)\n", .{tp});
        }
        return;
    }

    const should_train = opts.load_path == null or opts.corpus_path != null;
    if (should_train and model.w_out.data_freed) {
        try model.inflateForTraining();
        std.debug.print("Inflated packed model into trainable float weights.\n", .{});
    }
    const binary_train = should_train and opts.binary_train;
    const trinary_train = should_train and !binary_train and opts.trinary_train;
    const mixed_train = should_train and !binary_train and !opts.trinary_train and opts.mixed_train;
    const octal_train = should_train and !binary_train and !opts.trinary_train and !opts.mixed_train and
        (opts.octal_train or (!opts.float and !opts.trinary_train));
    const binary_infer = opts.binary;
    const mixed_infer = opts.mixed;
    const octal_infer = !binary_infer and !mixed_infer and (opts.octal or
        (!opts.float and !opts.trinary and !opts.trinary_train and !opts.binary_train and !opts.mixed_train));
    if (binary_train) {
        model.setBinaryTraining(true);
        std.debug.print("Binary-aware training enabled (2-level sign weights with straight-through gradients).\n", .{});
    }
    if (trinary_train) {
        model.setTrinaryTraining(true);
        std.debug.print("Trinary-aware training enabled (ternary weights with straight-through gradients).\n", .{});
    }
    if (mixed_train) {
        model.setMixedTraining(true);
        std.debug.print("Mixed training enabled (trinary MLP inside octal attention/output).\n", .{});
    }
    if (octal_train) {
        model.setOctalTraining(true);
        std.debug.print("Octal-aware training enabled (8-level weights with straight-through gradients).\n", .{});
    }

    const tokens = if (bpe) |*t|
        try t.encode(allocator, corpus)
    else
        try ByteTokenizer.encode(allocator, corpus);
    defer allocator.free(tokens);

    var eval_tokens: ?[]u16 = null;
    if (opts.eval_path) |ep| {
        const eval_corpus = try loadCorpus(allocator, io, ep);
        defer allocator.free(eval_corpus);
        eval_tokens = if (bpe) |*t|
            try t.encode(allocator, eval_corpus)
        else
            try ByteTokenizer.encode(allocator, eval_corpus);
        if (eval_tokens.?.len <= model.config.context_len) {
            std.debug.print("Validation corpus is too small: need more than {d} tokens.\n", .{model.config.context_len});
            return error.CorpusTooSmall;
        }
    }
    // Tokenization is complete; release the raw corpus (hundreds of MB on large runs)
    // before training starts so the low-RAM footprint stays small.
    allocator.free(corpus);
    corpus_freed = true;
    defer if (eval_tokens) |et| allocator.free(et);

    var final_step: usize = model.step_count;
    var resume_progress: ?Progress = null;
    if (opts.load_path orelse opts.bundle_path) |resume_path| {
        resume_progress = readProgress(allocator, io, resume_path);
    }
    if (should_train) {
        const block = model.config.context_len;
        if (tokens.len <= block) {
            std.debug.print("Corpus is too small: need more than {d} tokens.\n", .{block});
            return error.CorpusTooSmall;
        }

        var start_step: usize = model.step_count;
        if (start_step == 0) {
            if (resume_progress) |p| {
                start_step = p.step;
                std.debug.print("Resuming from step {d} (target {d}).\n", .{ p.step, opts.steps });
            }
        } else {
            std.debug.print("Resuming from step {d} (target {d}, optimizer state restored).\n", .{ start_step, opts.steps });
        }
        if (resume_progress) |p| {
            if (p.lr) |lr| {
                if (!opts.lr_given) model.config.learning_rate = lr;
            }
        }
        final_step = start_step;

        if (start_step >= opts.steps) {
            std.debug.print("Already at step {d} (target {d}); nothing to train.\n", .{ start_step, opts.steps });
            if (eval_tokens) |et| {
                const val = try evalLoss(&model, allocator, et, block, opts.eval_batches);
                std.debug.print("val loss {d:.4} (step {d})\n", .{ val, start_step });
            }
        } else {
            const accum = @max(opts.accum, 1);
            const plan = makeLrPlan(&opts, model.config.learning_rate, start_step);
            std.debug.print(
                "Training on {d} tokens from step {d} to {d} (context {d}, accum {d}, threads {d}, schedule {s})...\n",
                .{ tokens.len, start_step, opts.steps, block, accum, threads, @tagName(opts.schedule) },
            );
            if (eval_tokens) |et| {
                const val = try evalLoss(&model, allocator, et, block, opts.eval_batches);
                std.debug.print("val loss {d:.4} (step {d})\n", .{ val, start_step });
            }
            var step = start_step;
            while (step < opts.steps) : (step += 1) {
                model.config.learning_rate = plan.at(step);
                model.beginBatch();
                var loss_sum: f64 = 0;
                for (0..accum) |_| {
                    const max_start = tokens.len - block - 1;
                    const start = rng.uintLessThan(usize, max_start + 1);
                    loss_sum += try model.accumulateStep(tokens[start .. start + block], tokens[start + 1 .. start + block + 1]);
                }
                model.finishBatchScaled(opts.grad_clip, accum);
                const loss = loss_sum / @as(f64, @floatFromInt(accum));
                final_step = step + 1;
                if (step == start_step or (step + 1) % 100 == 0 or step + 1 == opts.steps) {
                    std.debug.print("step {d:>5}  loss {d:.4}  lr {d:.5}\n", .{ step + 1, loss, model.config.learning_rate });
                }
                if (eval_tokens) |et| {
                    if (opts.eval_every > 0 and ((step + 1) % opts.eval_every == 0 or step + 1 == opts.steps)) {
                        const val = try evalLoss(&model, allocator, et, block, opts.eval_batches);
                        std.debug.print("val loss {d:.4} (step {d})\n", .{ val, step + 1 });
                    }
                }
                if (opts.save_every > 0 and (step + 1) % opts.save_every == 0) {
                    const cp = opts.bundle_path orelse opts.save_path;
                    if (cp) |p| {
                        try lm_bundle.saveCheckpoint(allocator, io, p, &model, if (bpe) |*t| t else null);
                        writeProgress(allocator, io, p, step + 1, model.config.learning_rate);
                        std.debug.print("  checkpoint saved to {s} (step {d})\n", .{ p, step + 1 });
                    }
                }
            }
        }
    } else {
        std.debug.print("Skipping training (loaded model, no --corpus given).\n", .{});
        if (final_step == 0) {
            if (resume_progress) |p| final_step = p.step;
        }
        if (eval_tokens) |et| {
            const val = try evalLoss(&model, allocator, et, model.config.context_len, opts.eval_batches);
            std.debug.print("val loss {d:.4} (step {d})\n", .{ val, final_step });
        }
    }

    if (binary_train) model.setBinaryTraining(false);
    if (trinary_train) model.setTrinaryTraining(false);
    if (mixed_train) model.setMixedTraining(false);
    if (octal_train) model.setOctalTraining(false);

    // Save as a single .model bundle by default (compact inference format when --compact is set).
    const out_path = opts.bundle_path orelse opts.save_path;
    if (out_path) |path| {
        if (opts.mixed_compact) {
            try lm_bundle.saveMixed(allocator, io, path, &model, if (bpe) |*t| t else null);
            std.debug.print("Saved mixed packed model to {s} (step {d}, packed mixed)\n", .{ path, final_step });
        } else if (opts.compact or !should_train) {
            try lm_bundle.save(allocator, io, path, &model, if (bpe) |*t| t else null);
            std.debug.print("Saved model to {s} (step {d}, compact f32)\n", .{ path, final_step });
        } else {
            try lm_bundle.saveCheckpoint(allocator, io, path, &model, if (bpe) |*t| t else null);
            std.debug.print("Saved model to {s} (step {d}, checkpoint w/ Adam)\n", .{ path, final_step });
        }
        if (should_train and !opts.mixed_compact) writeProgress(allocator, io, path, final_step, model.config.learning_rate);
    }
    // Optional: also save separate tokenizer if explicitly requested.
    if (opts.tok_path) |tp| {
        if (bpe) |*t| {
            try t.save(io, tp);
            std.debug.print("Saved tokenizer to {s}\n", .{tp});
        }
    }

    if (binary_infer) {
        try model.enableBinaryInference();
        std.debug.print("Binary inference enabled for dense layers (2-level sign weights, int8 rows).\n", .{});
    }
    if (mixed_infer) {
        try model.enableMixedInference();
        std.debug.print("Mixed inference enabled (trinary MLP inside octal attention/output).\n", .{});
    }
    if (opts.trinary) {
        try model.enableTrinaryInference();
        std.debug.print("Trinary inference enabled for dense layers.\n", .{});
    }
    if (octal_infer) {
        try model.enableOctalInference();
        std.debug.print("Octal inference enabled for dense layers.\n", .{});
    }

    const prompt_tokens = if (bpe) |*t|
        try t.encode(allocator, opts.prompt)
    else
        try ByteTokenizer.encode(allocator, opts.prompt);
    defer allocator.free(prompt_tokens);
    if (opts.kv_cache and !model.w_out.data_freed) {
        try model.enableKvCache(.f16, model.config.context_len);
        std.debug.print("Persistent KV cache enabled (f16).\n", .{});
    }
    const out_tokens = try model.generate(allocator, prompt_tokens, opts.gen, opts.temperature, rng);
    defer allocator.free(out_tokens);
    const generated = if (bpe) |*t|
        try t.decode(allocator, out_tokens)
    else
        try ByteTokenizer.decode(allocator, out_tokens);
    defer allocator.free(generated);
    std.debug.print("\nPrompt: {s}\n---\n{s}\n", .{ opts.prompt, generated });
}

fn flagValue(args: []const []const u8, i: *usize, inline_val: ?[]const u8, name: []const u8) ![]const u8 {
    if (inline_val) |v| return v;
    i.* += 1;
    if (i.* >= args.len) {
        std.debug.print("Missing value for {s}.\n", .{name});
        return error.MissingValue;
    }
    return args[i.*];
}

fn parseUsizeFlag(args: []const []const u8, i: *usize, inline_val: ?[]const u8, name: []const u8) !usize {
    const raw = try flagValue(args, i, inline_val, name);
    return std.fmt.parseInt(usize, raw, 10) catch {
        std.debug.print("Invalid integer for {s}: {s}\n", .{ name, raw });
        return error.InvalidValue;
    };
}

fn parseFloatFlag(args: []const []const u8, i: *usize, inline_val: ?[]const u8, name: []const u8) !f64 {
    const raw = try flagValue(args, i, inline_val, name);
    return std.fmt.parseFloat(f64, raw) catch {
        std.debug.print("Invalid number for {s}: {s}\n", .{ name, raw });
        return error.InvalidValue;
    };
}

fn parseArgs(args: []const []const u8) !Options {
    var opts = Options{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        const eq = std.mem.indexOfScalar(u8, raw, '=');
        const arg = if (eq) |idx| raw[0..idx] else raw;
        const val: ?[]const u8 = if (eq) |idx| raw[idx + 1 ..] else null;
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return error.Help;
        } else if (std.mem.eql(u8, arg, "--corpus")) {
            opts.corpus_path = try flagValue(args, &i, val, "--corpus");
        } else if (std.mem.eql(u8, arg, "--save") or std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "-o")) {
            opts.save_path = try flagValue(args, &i, val, "--save");
        } else if (std.mem.eql(u8, arg, "--export-ternary")) {
            opts.export_ternary_path = try flagValue(args, &i, val, "--export-ternary");
        } else if (std.mem.eql(u8, arg, "--budget-mb")) {
            const v = try flagValue(args, &i, val, "--budget-mb");
            opts.budget_mb = std.fmt.parseFloat(f64, v) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--load")) {
            opts.load_path = try flagValue(args, &i, val, "--load");
        } else if (std.mem.eql(u8, arg, "--tok")) {
            opts.tok_path = try flagValue(args, &i, val, "--tok");
        } else if (std.mem.eql(u8, arg, "--bpe")) {
            opts.use_bpe = true;
            opts.bpe_explicit = true;
        } else if (std.mem.eql(u8, arg, "--byte")) {
            opts.use_bpe = false;
            opts.bpe_explicit = true;
        } else if (std.mem.eql(u8, arg, "--vocab")) {
            opts.vocab_size = try parseUsizeFlag(args, &i, val, "--vocab");
        } else if (std.mem.eql(u8, arg, "--save-every")) {
            opts.save_every = try parseUsizeFlag(args, &i, val, "--save-every");
        } else if (std.mem.eql(u8, arg, "--bundle")) {
            opts.bundle_path = try flagValue(args, &i, val, "--bundle");
        } else if (std.mem.eql(u8, arg, "--prompt")) {
            opts.prompt = try flagValue(args, &i, val, "--prompt");
        } else if (std.mem.eql(u8, arg, "--steps")) {
            opts.steps = try parseUsizeFlag(args, &i, val, "--steps");
        } else if (std.mem.eql(u8, arg, "--gen")) {
            opts.gen = try parseUsizeFlag(args, &i, val, "--gen");
        } else if (std.mem.eql(u8, arg, "--temp")) {
            opts.temperature = try parseFloatFlag(args, &i, val, "--temp");
        } else if (std.mem.eql(u8, arg, "--context")) {
            opts.context_len = try parseUsizeFlag(args, &i, val, "--context");
        } else if (std.mem.eql(u8, arg, "--embed")) {
            opts.embed_dim = try parseUsizeFlag(args, &i, val, "--embed");
        } else if (std.mem.eql(u8, arg, "--heads")) {
            opts.n_heads = try parseUsizeFlag(args, &i, val, "--heads");
        } else if (std.mem.eql(u8, arg, "--layers")) {
            opts.n_layers = try parseUsizeFlag(args, &i, val, "--layers");
        } else if (std.mem.eql(u8, arg, "--mlp")) {
            opts.mlp_dim = try parseUsizeFlag(args, &i, val, "--mlp");
        } else if (std.mem.eql(u8, arg, "--lr")) {
            opts.learning_rate = try parseFloatFlag(args, &i, val, "--lr");
            opts.lr_given = true;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            opts.threads = try parseUsizeFlag(args, &i, val, "--threads");
        } else if (std.mem.eql(u8, arg, "--accum")) {
            opts.accum = try parseUsizeFlag(args, &i, val, "--accum");
        } else if (std.mem.eql(u8, arg, "--grad-clip")) {
            opts.grad_clip = try parseFloatFlag(args, &i, val, "--grad-clip");
        } else if (std.mem.eql(u8, arg, "--schedule")) {
            const s = try flagValue(args, &i, val, "--schedule");
            opts.schedule = if (std.mem.eql(u8, s, "constant"))
                .constant
            else if (std.mem.eql(u8, s, "linear"))
                .linear
            else if (std.mem.eql(u8, s, "cosine"))
                .cosine
            else {
                std.debug.print("Invalid schedule: {s} (use cosine, linear, or constant)\n", .{s});
                return error.InvalidValue;
            };
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            opts.warmup = try parseUsizeFlag(args, &i, val, "--warmup");
        } else if (std.mem.eql(u8, arg, "--val") or std.mem.eql(u8, arg, "--eval")) {
            opts.eval_path = try flagValue(args, &i, val, "--val");
        } else if (std.mem.eql(u8, arg, "--eval-every")) {
            opts.eval_every = try parseUsizeFlag(args, &i, val, "--eval-every");
        } else if (std.mem.eql(u8, arg, "--eval-batches")) {
            opts.eval_batches = try parseUsizeFlag(args, &i, val, "--eval-batches");
        } else if (std.mem.eql(u8, arg, "--compact")) {
            opts.compact = true;
        } else if (std.mem.eql(u8, arg, "--trinary")) {
            opts.trinary = true;
        } else if (std.mem.eql(u8, arg, "--trinary-train")) {
            opts.trinary_train = true;
        } else if (std.mem.eql(u8, arg, "--octal")) {
            opts.octal = true;
        } else if (std.mem.eql(u8, arg, "--octal-train")) {
            opts.octal_train = true;
        } else if (std.mem.eql(u8, arg, "--binary")) {
            opts.binary = true;
        } else if (std.mem.eql(u8, arg, "--binary-train")) {
            opts.binary_train = true;
        } else if (std.mem.eql(u8, arg, "--mixed")) {
            opts.mixed = true;
        } else if (std.mem.eql(u8, arg, "--mixed-train")) {
            opts.mixed_train = true;
        } else if (std.mem.eql(u8, arg, "--mixed-compact")) {
            opts.mixed_compact = true;
        } else if (std.mem.eql(u8, arg, "--float")) {
            opts.float = true;
        } else if (std.mem.eql(u8, arg, "--no-kv-cache")) {
            opts.kv_cache = false;
        } else {
            std.debug.print("Unknown argument: {s}\n", .{raw});
            return error.UnknownArgument;
        }
    }
    return opts;
}

const Progress = struct {
    step: usize,
    lr: ?f64 = null,
};

fn progressPath(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}.progress", .{path});
}

fn parseProgress(data: []const u8) ?Progress {
    var lines = std.mem.splitScalar(u8, data, '\n');
    const first = std.mem.trim(u8, lines.next() orelse return null, " \t\r");
    const step = std.fmt.parseInt(usize, first, 10) catch return null;
    var lr: ?f64 = null;
    if (lines.next()) |raw_lr| {
        const trimmed = std.mem.trim(u8, raw_lr, " \t\r");
        if (trimmed.len > 0) lr = std.fmt.parseFloat(f64, trimmed) catch null;
    }
    return .{ .step = step, .lr = lr };
}

fn readProgress(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ?Progress {
    const pp = progressPath(allocator, path) catch return null;
    defer allocator.free(pp);
    const data = std.Io.Dir.cwd().readFileAlloc(io, pp, allocator, .limited(256)) catch return null;
    defer allocator.free(data);
    return parseProgress(data);
}

fn writeProgress(allocator: std.mem.Allocator, io: std.Io, path: []const u8, step: usize, lr: f64) void {
    const pp = progressPath(allocator, path) catch return;
    defer allocator.free(pp);
    const content = std.fmt.allocPrint(allocator, "{d}\n{e}\n", .{ step, lr }) catch return;
    defer allocator.free(content);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = pp, .data = content }) catch {};
}

/// Warmup then cosine/linear decay down to 10% of the base rate.
/// `step` is relative to the start of this schedule horizon (`total` steps).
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

const LrPlan = struct {
    base: f64,
    offset: usize,
    horizon: usize,
    warmup: usize,
    schedule: Schedule,

    fn at(self: LrPlan, step: usize) f64 {
        const local = if (step >= self.offset) step - self.offset else 0;
        return lrAt(self.base, local, self.horizon, self.warmup, self.schedule);
    }
};

/// Build the LR schedule for this run. Resuming without an explicit --lr
/// continues from the saved learning rate, skips warmup, and decays only over
/// the remaining steps. That keeps a resumed run continuous instead of
/// jumping back to the base rate when the target step count grows.
fn makeLrPlan(opts: *const Options, saved_lr: f64, start_step: usize) LrPlan {
    const resuming = start_step > 0;
    const remaining = if (start_step >= opts.steps) 0 else opts.steps - start_step;
    if (resuming and !opts.lr_given) {
        return .{
            .base = saved_lr,
            .offset = start_step,
            .horizon = remaining,
            .warmup = @min(opts.warmup, remaining),
            .schedule = opts.schedule,
        };
    }
    const base = if (opts.lr_given) opts.learning_rate else saved_lr;
    const default_warmup = @max(remaining / 20, 1);
    const warmup = @min(if (opts.warmup > 0) opts.warmup else default_warmup, remaining);
    return .{
        .base = base,
        .offset = start_step,
        .horizon = remaining,
        .warmup = warmup,
        .schedule = opts.schedule,
    };
}

/// Deterministic validation loss over evenly spaced fixed windows.
fn evalLoss(model: *LanguageModel, allocator: std.mem.Allocator, tokens: []const u16, block: usize, max_batches: usize) !f64 {
    if (block == 0 or tokens.len <= block) return error.CorpusTooSmall;
    const max_start = tokens.len - block - 1;
    const batches = @min(@max(max_batches, 1), max_start + 1);
    var sum: f64 = 0;
    for (0..batches) |b| {
        const start = if (batches == 1) 0 else (b * max_start) / (batches - 1);
        sum += try model.evaluate(allocator, tokens[start .. start + block], tokens[start + 1 .. start + block + 1]);
    }
    return sum / @as(f64, @floatFromInt(batches));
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

const usage_text =
    \\Usage: gx_ai lm [options]
    \\
    \\Options:
    \\  --corpus <path>   Train on a UTF-8 text file or dir (default: built-in sample)
    \\  --save <path>     Save trained model bundle (also --out / -o / --bundle)
    \\  --load <path>     Load a saved model bundle or raw LM file
    \\  --tok <path>      Load/save a separate BPE tokenizer file
    \\  --bpe             Train a BPE tokenizer on the corpus (default for new models)
    \\  --byte            Use byte-level tokens (256 vocab) instead of BPE
    \\  --vocab <n>       BPE vocabulary size (default: 512)
    \\  --compact         Save inference-only f32 weights (omit Adam state)
    \\  --mixed-compact   Save inference-only packed mixed weights (octal attention/output, trinary MLP)
    \\  --trinary         Run LM dense layers on the trinary bit-plane machine (inference)
    \\  --trinary-train   Train with ternary weights via straight-through gradients (QAT)
    \\  --octal           Run LM dense layers with 8-level octal weights (default base; inference)
    \\  --octal-train     Train with 8-level octal weights via straight-through gradients (default base; QAT)
    \\  --binary          Run LM dense layers with 2-level binary weights (inference)
    \\  --binary-train    Train with 2-level binary weights via straight-through gradients (QAT)
    \\  --mixed           Run LM with trinary MLP inside octal attention/output (inference)
    \\  --mixed-train     Train with trinary MLP inside octal attention/output (QAT)
    \\  --float           Use the float path instead of the default octal base
    \\  --no-kv-cache     Disable the persistent KV cache during generation
    \\  --prompt <text>   Prompt to generate from (default: "Hello")
    \\  --steps <n>       Training steps (default: 600)
    \\  --gen <n>         Bytes/tokens to generate (default: 120)
    \\  --temp <x>        Sampling temperature, 0=greedy (default: 0.8)
    \\  --context <n>     Context length for a new model (default: 32)
    \\  --embed <n>       Embedding size for a new model (default: 48)
    \\  --heads <n>       Attention heads for a new model (default: 4)
    \\  --layers <n>      Transformer layers for a new model (default: 2)
    \\  --mlp <n>         MLP hidden size for a new model (default: 96)
    \\  --lr <x>          Learning rate for a new model (default: 0.003)
    \\  --threads <n>     Worker threads for training (default: one per CPU)
    \\  --accum <n>       Micro-batches per update (default: 8)
    \\  --grad-clip <x>   Gradient clipping norm, 0 disables (default: 1.0)
    \\  --schedule <s>    LR schedule: cosine, linear, constant (default: cosine)
    \\  --warmup <n>      Warmup steps (default: 5% of fresh steps; 0 on resume)
    \\  --val <path>      Validation corpus for deterministic held-out loss (--eval alias)
    \\  --eval-every <n>  Print validation loss every n steps (default: 100)
    \\  --eval-batches <n> Validation windows to average (default: 8)
    \\  --save-every <n>  Save a checkpoint every n steps
    \\  --help, -h        Show this help
    \\
    \\Examples:
    \\  gx_ai lm
    \\  gx_ai lm --corpus notes.txt --steps 3000 --save lm.model
    \\  gx_ai lm --corpus train.txt --val val.txt --steps 3000 --save lm.model
    \\  gx_ai lm --load lm.model --prompt "Science is" --gen 160
    \\
;

test "lr schedule warms up then decays monotonically" {
    const base = 0.003;
    try std.testing.expect(lrAt(base, 0, 100, 10, .cosine) < base);
    try std.testing.expectApproxEqAbs(base, lrAt(base, 10, 100, 10, .cosine), 1e-12);
    try std.testing.expectApproxEqAbs(base * 0.1, lrAt(base, 99, 100, 10, .cosine), 1e-5);
    try std.testing.expectApproxEqAbs(base * 0.1, lrAt(base, 99, 100, 10, .linear), 1e-4);
    try std.testing.expectApproxEqAbs(base, lrAt(base, 99, 100, 0, .constant), 1e-12);

    var prev = lrAt(base, 9, 100, 10, .cosine);
    try std.testing.expectApproxEqAbs(base, prev, 1e-12);
    var s: usize = 10;
    while (s < 100) : (s += 1) {
        const cur = lrAt(base, s, 100, 10, .cosine);
        try std.testing.expect(cur <= prev + 1e-15);
        prev = cur;
    }
}

test "resumed LR continues from saved rate without jumping or re-warming" {
    const first_opts = Options{ .steps = 5000, .learning_rate = 0.01, .schedule = .cosine };
    const first_plan = makeLrPlan(&first_opts, 0.01, 0);
    const last_lr = first_plan.at(4999);
    try std.testing.expectApproxEqAbs(0.001, last_lr, 1e-4);
    try std.testing.expect(last_lr < 0.002);

    const next_opts = Options{ .steps = 15000, .schedule = .cosine };
    const next_plan = makeLrPlan(&next_opts, last_lr, 5000);
    try std.testing.expectApproxEqAbs(last_lr, next_plan.at(5000), 1e-12);
    try std.testing.expect(next_plan.at(5000) < 0.002);
    try std.testing.expectApproxEqAbs(last_lr * 0.1, next_plan.at(14999), 1e-5);
    try std.testing.expect(next_plan.at(14999) < next_plan.at(5000));

    const reset_opts = Options{ .steps = 15000, .learning_rate = 0.002, .lr_given = true, .warmup = 10, .schedule = .constant };
    const reset_plan = makeLrPlan(&reset_opts, last_lr, 5000);
    try std.testing.expectApproxEqAbs(0.002 * 0.1, reset_plan.at(5000), 1e-12);
    try std.testing.expectApproxEqAbs(0.002, reset_plan.at(5010), 1e-12);
}

test "progress sidecar keeps step and learning rate" {
    const p1 = parseProgress("6500\n") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 6500), p1.step);
    try std.testing.expect(p1.lr == null);

    const p2 = parseProgress("6500\n6.84e-3\n") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 6500), p2.step);
    try std.testing.expectApproxEqAbs(0.00684, p2.lr.?, 1e-12);
    try std.testing.expect(parseProgress("not a step") == null);
}

test "lm CLI defaults favor BPE, lower LR, and real accumulation" {
    const opts = try parseArgs(&.{});
    try std.testing.expect(opts.use_bpe);
    try std.testing.expect(!opts.bpe_explicit);
    try std.testing.expectApproxEqAbs(0.003, opts.learning_rate, 1e-12);
    try std.testing.expectEqual(@as(usize, 8), opts.accum);
    try std.testing.expectEqual(@as(usize, 100), opts.eval_every);
    try std.testing.expectEqual(@as(usize, 8), opts.eval_batches);
    try std.testing.expect(opts.eval_path == null);

    const custom = try parseArgs(&.{
        "--byte", "--vocab", "2048", "--lr", "0.001", "--accum", "16",
        "--val", "val.txt", "--eval-every", "50", "--eval-batches", "4", "--steps", "100",
    });
    try std.testing.expect(!custom.use_bpe);
    try std.testing.expect(custom.bpe_explicit);
    try std.testing.expectEqual(@as(usize, 2048), custom.vocab_size);
    try std.testing.expectApproxEqAbs(0.001, custom.learning_rate, 1e-12);
    try std.testing.expectEqual(@as(usize, 16), custom.accum);
    try std.testing.expectEqualStrings("val.txt", custom.eval_path.?);
    try std.testing.expectEqual(@as(usize, 50), custom.eval_every);
    try std.testing.expectEqual(@as(usize, 4), custom.eval_batches);
    try std.testing.expectEqual(@as(usize, 100), custom.steps);
}

test "evalLoss is deterministic and tracks training progress" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const cfg = LanguageModelConfig{
        .vocab_size = 5,
        .context_len = 8,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
        .learning_rate = 0.05,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const seq = [_]u16{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    const before_a = try evalLoss(&model, allocator, &seq, 8, 4);
    const before_b = try evalLoss(&model, allocator, &seq, 8, 4);
    try std.testing.expectApproxEqAbs(before_a, before_b, 1e-12);
    try std.testing.expect(std.math.isFinite(before_a));

    for (0..200) |step| {
        const start = step % 8;
        _ = try model.trainStep(seq[start .. start + 8], seq[start + 1 .. start + 9]);
    }
    const after = try evalLoss(&model, allocator, &seq, 8, 4);
    try std.testing.expect(std.math.isFinite(after));
    try std.testing.expect(after < before_a * 0.5);
}

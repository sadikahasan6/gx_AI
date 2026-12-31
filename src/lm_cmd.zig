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
const log = @import("log.zig");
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
    log_path: ?[]const u8 = null,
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
    schedule_given: bool = false,
    warmup: usize = 0, // 0 = 5% of steps (fresh runs); restored from progress on resume
    warmup_given: bool = false,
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
    var opts = parseArgs(args) catch |err| {
        if (err == error.Help) {
            std.Io.File.stdout().writeStreamingAll(io, usage_text) catch {};
            return;
        }
        // parseArgs already printed a specific message for arg/value errors.
        return err;
    };

    try log.init(io, opts.log_path);
    defer log.deinit();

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
            log.print("Loaded LM bundle from {s} ({d} parameters, vocab {d}, step {d})\n", .{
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
                    log.print("Loaded LM bundle from {s} ({d} parameters, vocab {d}, step {d})\n", .{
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
                log.print("Loaded BPE tokenizer from {s} (vocab {d})\n", .{ tp, t.vocabSize() });
            }
        }
    }
    const loaded_any = loaded_model != null or opts.load_path != null;
    if (bpe == null and opts.use_bpe and (!loaded_any or opts.bpe_explicit)) {
        var t = try BpeTokenizer.init(allocator);
        try t.train(corpus, opts.vocab_size);
        log.print("Trained BPE tokenizer (vocab {d})\n", .{t.vocabSize()});
        bpe = t;
        if (opts.tok_path) |tp| {
            try bpe.?.save(io, tp);
            log.print("Saved tokenizer to {s}\n", .{tp});
        }
    }

    const vocab_size: usize = if (bpe) |*t| t.vocabSize() else ByteTokenizer.vocab_size;

    var model = if (loaded_model) |m| m else if (opts.load_path) |path| blk: {
        var loaded = try LanguageModel.load(allocator, io, path);
        log.print("Loaded model from {s} ({d} parameters)\n", .{ path, loaded.parameterCount() });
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
        log.print("Created model: {d} parameters (vocab {d})\n", .{ fresh.parameterCount(), vocab_size });
        break :blk fresh;
    };
    defer model.deinit();
    if (opts.lr_given) model.config.learning_rate = opts.learning_rate;
    if (bpe) |*t| {
        if (t.vocabSize() != model.config.vocab_size) {
            log.print("Tokenizer vocab {d} does not match model vocab {d}.\n", .{ t.vocabSize(), model.config.vocab_size });
            return error.InvalidValue;
        }
    } else if (model.config.vocab_size != ByteTokenizer.vocab_size) {
        log.print("Model expects vocab {d}; load its BPE tokenizer with --tok or use its bundle.\n", .{model.config.vocab_size});
        return error.InvalidValue;
    }

    if (opts.export_ternary_path) |tp| {
        if (opts.budget_mb) |mb| {
            const budget_bytes: usize = @intFromFloat(@max(0.0, mb * 1024.0 * 1024.0));
            var plan = model.planQuantization(allocator, budget_bytes) catch |err| {
                log.print("LP quant plan failed: {s} (budget {d} bytes)\n", .{@errorName(err), budget_bytes});
                if (err == error.BudgetTooSmall) {
                    log.print("Even the smallest all-ternary plan exceeds the budget; try --budget-mb larger.\n", .{});
                }
                return error.InvalidValue;
            };
            defer plan.deinit(allocator);
            log.print("LP quant plan: budget={d:.2} MB target_bytes={d} planned_bytes={d} objective={d:.6}\n", .{ mb, budget_bytes, plan.total_bytes, plan.objective });
            var kept: usize = 0;
            for (plan.keep_f32) |k| { if (k) kept += 1; }
            log.print("  kept_f32_params={d}/{d}\n", .{ kept, plan.keep_f32.len });
            try model.saveTernaryPlanned(io, tp, &plan);
            log.print("Exported planned ternary model to {s}\n", .{tp});
        } else {
            try model.saveTernary(io, tp);
            log.print("Exported ternary model to {s} (1.58-bit weights)\n", .{tp});
        }
        return;
    }

    const should_train = opts.load_path == null or opts.corpus_path != null;
    if (should_train and (model.w_out.data_freed or !model.w_out.data_owned)) {
        try model.inflateForTraining();
        log.print("Expanded read-only/packed model into trainable float weights.\n", .{});
    }
    const explicit_train = opts.binary_train or opts.trinary_train or opts.mixed_train or opts.octal_train or opts.float;
    const saved_precision = model.precision_mode;
    const restore_train = should_train and loaded_any and saved_precision != .unknown and !explicit_train;
    var binary_train = should_train and opts.binary_train;
    var trinary_train = should_train and !binary_train and opts.trinary_train;
    var mixed_train = should_train and !binary_train and !opts.trinary_train and opts.mixed_train;
    var octal_train = should_train and !binary_train and !opts.trinary_train and !opts.mixed_train and
        (opts.octal_train or (!opts.float and !opts.trinary_train));
    if (restore_train) {
        binary_train = saved_precision == .binary;
        trinary_train = saved_precision == .trinary;
        mixed_train = saved_precision == .mixed;
        octal_train = saved_precision == .octal;
        log.print("Restored training precision mode: {s}\n", .{@tagName(saved_precision)});
    }
    const active_train_precision: @import("lm.zig").PrecisionMode = if (binary_train)
        .binary
    else if (trinary_train)
        .trinary
    else if (mixed_train)
        .mixed
    else if (octal_train)
        .octal
    else
        .float;
    var infer_precision: @import("lm.zig").PrecisionMode = .unknown;
    if (opts.binary) {
        infer_precision = .binary;
    } else if (opts.mixed) {
        infer_precision = .mixed;
    } else if (opts.trinary) {
        infer_precision = .trinary;
    } else if (opts.octal) {
        infer_precision = .octal;
    } else if (opts.float) {
        infer_precision = .float;
    } else if (should_train and explicit_train) {
        infer_precision = active_train_precision;
    } else if (saved_precision != .unknown) {
        infer_precision = saved_precision;
    }
    const binary_infer = infer_precision == .binary;
    const mixed_infer = infer_precision == .mixed;
    const trinary_infer = infer_precision == .trinary;
    const octal_infer = infer_precision == .octal or infer_precision == .unknown;
    if (binary_train) {
        model.setBinaryTraining(true);
        log.print("Binary-aware training enabled (2-level sign weights with straight-through gradients).\n", .{});
    }
    if (trinary_train) {
        model.setTrinaryTraining(true);
        log.print("Trinary-aware training enabled (ternary weights with straight-through gradients).\n", .{});
    }
    if (mixed_train) {
        model.setMixedTraining(true);
        log.print("Mixed training enabled (trinary MLP inside octal attention/output).\n", .{});
    }
    if (octal_train) {
        model.setOctalTraining(true);
        log.print("Octal-aware training enabled (8-level weights with straight-through gradients).\n", .{});
    }

    const tokens = if (bpe) |*t|
        try t.encode(allocator, corpus)
    else
        try ByteTokenizer.encode(allocator, corpus);
    defer allocator.free(tokens);
    const bpe_ptr: ?*const BpeTokenizer = if (bpe) |*t| t else null;
    const corpus_bytes_per_token = @as(f64, @floatFromInt(corpus.len)) / @as(f64, @floatFromInt(tokens.len));

    var eval_tokens: ?[]u16 = null;
    if (opts.eval_path) |ep| {
        const eval_corpus = try loadCorpus(allocator, io, ep);
        defer allocator.free(eval_corpus);
        eval_tokens = if (bpe) |*t|
            try t.encode(allocator, eval_corpus)
        else
            try ByteTokenizer.encode(allocator, eval_corpus);
        if (eval_tokens.?.len <= model.config.context_len) {
            log.print("Validation corpus is too small: need more than {d} tokens.\n", .{model.config.context_len});
            return error.CorpusTooSmall;
        }
    }
    // Tokenization is complete; release the raw corpus (hundreds of MB on large runs)
    // before training starts so the low-RAM footprint stays small.
    allocator.free(corpus);
    corpus_freed = true;
    defer if (eval_tokens) |et| allocator.free(et);

    var final_step: usize = model.step_count;
    var lr_base: f64 = model.config.learning_rate;
    var saved_schedule: Schedule = opts.schedule;
    var saved_warmup: usize = opts.warmup;
    var resume_progress: ?Progress = null;
    if (opts.load_path orelse opts.bundle_path) |resume_path| {
        resume_progress = readProgress(allocator, io, resume_path);
    }
    if (should_train) {
        const block = model.config.context_len;
        if (tokens.len <= block) {
            log.print("Corpus is too small: need more than {d} tokens.\n", .{block});
            return error.CorpusTooSmall;
        }

        var start_step: usize = model.step_count;
        if (start_step == 0) {
            if (resume_progress) |p| {
                start_step = p.step;
                log.print("Resuming from step {d} (target {d}).\n", .{ p.step, opts.steps });
            }
        } else {
            log.print("Resuming from step {d} (target {d}, optimizer state restored).\n", .{ start_step, opts.steps });
        }
        if (resume_progress) |p| {
            if (!opts.lr_given) {
                if (p.lr) |lr| model.config.learning_rate = lr;
                if (p.base) |b| lr_base = b;
            }
            if (!opts.schedule_given) {
                if (p.schedule) |s| opts.schedule = s;
            }
            if (!opts.warmup_given) {
                if (p.warmup) |w| opts.warmup = w;
            }
            saved_schedule = opts.schedule;
            saved_warmup = opts.warmup;
        }
        final_step = start_step;

        if (start_step >= opts.steps) {
            log.print("Already at step {d} (target {d}); nothing to train.\n", .{ start_step, opts.steps });
            if (eval_tokens) |et| {
                const val = try evalMetrics(&model, allocator, bpe_ptr, et, block, opts.eval_batches);
                printVal(val, start_step);
            }
        } else {
            const accum = @max(opts.accum, 1);
            const saved_base: ?f64 = if (resume_progress) |p| p.base else null;
            const plan = makeLrPlan(&opts, model.config.learning_rate, saved_base, start_step);
            lr_base = plan.base;
            saved_schedule = plan.schedule;
            saved_warmup = plan.warmup;
            log.print(
                "Training on {d} tokens from step {d} to {d} (context {d}, accum {d}, threads {d}, schedule {s})...\n",
                .{ tokens.len, start_step, opts.steps, block, accum, threads, @tagName(opts.schedule) },
            );
            if (eval_tokens) |et| {
                const val = try evalMetrics(&model, allocator, bpe_ptr, et, block, opts.eval_batches);
                printVal(val, start_step);
            }
            var last_train_loss: f64 = 0;
            var last_val: ?EvalMetrics = null;
            var step = start_step;
            while (step < opts.steps) : (step += 1) {
                model.config.learning_rate = plan.at(step);
                model.beginBatch();
                var loss_sum: f64 = 0;
                var step_bytes: usize = 0;
                for (0..accum) |_| {
                    const max_start = tokens.len - block - 1;
                    const start = rng.uintLessThan(usize, max_start + 1);
                    loss_sum += try model.accumulateStep(tokens[start .. start + block], tokens[start + 1 .. start + block + 1]);
                    step_bytes += tokensByteLen(bpe_ptr, tokens[start + 1 .. start + block + 1]);
                }
                model.finishBatchScaled(opts.grad_clip, accum);
                const loss = loss_sum / @as(f64, @floatFromInt(accum));
                const step_bpt = @as(f64, @floatFromInt(step_bytes)) / @as(f64, @floatFromInt(block * accum));
                last_train_loss = loss;
                final_step = step + 1;
                if (step == start_step or (step + 1) % 10 == 0 or step + 1 == opts.steps) {
                    log.print("step {d:>5}  loss {d:.4} nats/tok  {d:.3} bits/byte  lr {d:.5}\n", .{ step + 1, loss, bitsPerByte(loss, step_bpt), model.config.learning_rate });
                }
                if (eval_tokens) |et| {
                    if (opts.eval_every > 0 and ((step + 1) % opts.eval_every == 0 or step + 1 == opts.steps)) {
                        const val = try evalMetrics(&model, allocator, bpe_ptr, et, block, opts.eval_batches);
                        last_val = val;
                        printVal(val, step + 1);
                    }
                }
                if (opts.save_every > 0 and (step + 1) % opts.save_every == 0) {
                    const cp = opts.bundle_path orelse opts.save_path;
                    if (cp) |p| {
                        try lm_bundle.saveCheckpoint(allocator, io, p, &model, if (bpe) |*t| t else null);
                        writeProgress(allocator, io, p, step + 1, model.config.learning_rate, lr_base, saved_schedule, saved_warmup);
                        log.print("  checkpoint saved to {s} (step {d})\n", .{ p, step + 1 });
                    }
                }
            }
            if (last_val) |v| {
                log.print(
                    "metric: vocab {d}  bytes/tok {d:.3}  train {d:.4} nats/tok  {d:.3} bits/byte  val {d:.4} nats/tok  {d:.3} bits/byte  step {d}\n",
                    .{ vocab_size, corpus_bytes_per_token, last_train_loss, bitsPerByte(last_train_loss, corpus_bytes_per_token), v.loss, bitsPerByte(v.loss, v.bytes_per_token), final_step },
                );
            } else {
                log.print(
                    "metric: vocab {d}  bytes/tok {d:.3}  train {d:.4} nats/tok  {d:.3} bits/byte  step {d}\n",
                    .{ vocab_size, corpus_bytes_per_token, last_train_loss, bitsPerByte(last_train_loss, corpus_bytes_per_token), final_step },
                );
            }
        }
    } else {
        log.print("Skipping training (loaded model, no --corpus given).\n", .{});
        if (final_step == 0) {
            if (resume_progress) |p| final_step = p.step;
        }
        if (eval_tokens) |et| {
            const val = try evalMetrics(&model, allocator, bpe_ptr, et, model.config.context_len, opts.eval_batches);
            printVal(val, final_step);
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
            log.print("Saved mixed packed model to {s} (step {d}, packed mixed)\n", .{ path, final_step });
        } else if (opts.compact or !should_train) {
            try lm_bundle.save(allocator, io, path, &model, if (bpe) |*t| t else null);
            log.print("Saved model to {s} (step {d}, compact f32)\n", .{ path, final_step });
        } else {
            try lm_bundle.saveCheckpoint(allocator, io, path, &model, if (bpe) |*t| t else null);
            log.print("Saved model to {s} (step {d}, checkpoint w/ Adam)\n", .{ path, final_step });
        }
        if (should_train and !opts.mixed_compact) writeProgress(allocator, io, path, final_step, model.config.learning_rate, lr_base, saved_schedule, saved_warmup);
    }
    // Optional: also save separate tokenizer if explicitly requested.
    if (opts.tok_path) |tp| {
        if (bpe) |*t| {
            try t.save(io, tp);
            log.print("Saved tokenizer to {s}\n", .{tp});
        }
    }

    if (binary_infer) {
        try model.enableBinaryInference();
        log.print("Binary inference enabled for dense layers (2-level sign weights, int8 rows).\n", .{});
    }
    if (mixed_infer) {
        try model.enableMixedInference();
        log.print("Mixed inference enabled (trinary MLP inside octal attention/output).\n", .{});
    }
    if (trinary_infer) {
        try model.enableTrinaryInference();
        log.print("Trinary inference enabled for dense layers.\n", .{});
    }
    if (octal_infer) {
        try model.enableOctalInference();
        log.print("Octal inference enabled for dense layers.\n", .{});
    }

    const prompt_tokens = if (bpe) |*t|
        try t.encode(allocator, opts.prompt)
    else
        try ByteTokenizer.encode(allocator, opts.prompt);
    defer allocator.free(prompt_tokens);
    if (opts.kv_cache and !model.w_out.data_freed) {
        try model.enableKvCache(.f16, model.config.context_len);
        log.print("Persistent KV cache enabled (f16).\n", .{});
    }
    const gen_started = std.Io.Clock.Timestamp.now(io, .awake);
    const out_tokens = try model.generate(allocator, prompt_tokens, opts.gen, opts.temperature, rng);
    defer allocator.free(out_tokens);
    const gen_ns = @max(gen_started.raw.untilNow(io, .awake).toNanoseconds(), 1);
    const generated = if (bpe) |*t|
        try t.decode(allocator, out_tokens)
    else
        try ByteTokenizer.decode(allocator, out_tokens);
    defer allocator.free(generated);
    log.print("\nPrompt: {s}\n---\n{s}\n", .{ opts.prompt, generated });
    const kept_prompt = @min(prompt_tokens.len, model.config.context_len);
    const new_tokens = if (out_tokens.len > kept_prompt) out_tokens.len - kept_prompt else 0;
    const gen_s = @as(f64, @floatFromInt(gen_ns)) / 1_000_000_000.0;
    log.print("Debug: source=lm confidence=n/a latency_ms={d:.1} tok/s={d:.1}\n", .{
        gen_s * 1000.0,
        @as(f64, @floatFromInt(new_tokens)) / gen_s,
    });
}

fn flagValue(args: []const []const u8, i: *usize, inline_val: ?[]const u8, name: []const u8) ![]const u8 {
    if (inline_val) |v| return v;
    i.* += 1;
    if (i.* >= args.len) {
        log.print("Missing value for {s}.\n", .{name});
        return error.MissingValue;
    }
    return args[i.*];
}

fn parseUsizeFlag(args: []const []const u8, i: *usize, inline_val: ?[]const u8, name: []const u8) !usize {
    const raw = try flagValue(args, i, inline_val, name);
    return std.fmt.parseInt(usize, raw, 10) catch {
        log.print("Invalid integer for {s}: {s}\n", .{ name, raw });
        return error.InvalidValue;
    };
}

fn parseFloatFlag(args: []const []const u8, i: *usize, inline_val: ?[]const u8, name: []const u8) !f64 {
    const raw = try flagValue(args, i, inline_val, name);
    return std.fmt.parseFloat(f64, raw) catch {
        log.print("Invalid number for {s}: {s}\n", .{ name, raw });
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
        } else if (std.mem.eql(u8, arg, "--log")) {
            opts.log_path = try flagValue(args, &i, val, "--log");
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
                log.print("Invalid schedule: {s} (use cosine, linear, or constant)\n", .{s});
                return error.InvalidValue;
            };
            opts.schedule_given = true;
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            opts.warmup = try parseUsizeFlag(args, &i, val, "--warmup");
            opts.warmup_given = true;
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
            log.print("Unknown argument: {s}\n", .{raw});
            return error.UnknownArgument;
        }
    }
    return opts;
}

const Progress = struct {
    step: usize,
    lr: ?f64 = null,
    base: ?f64 = null,
    schedule: ?Schedule = null,
    warmup: ?usize = null,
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
    var base: ?f64 = null;
    if (lines.next()) |raw_base| {
        const trimmed = std.mem.trim(u8, raw_base, " \t\r");
        if (trimmed.len > 0) base = std.fmt.parseFloat(f64, trimmed) catch null;
    }
    var schedule: ?Schedule = null;
    if (lines.next()) |raw_schedule| {
        const trimmed = std.mem.trim(u8, raw_schedule, " \t\r");
        if (trimmed.len > 0) schedule = std.meta.stringToEnum(Schedule, trimmed);
    }
    var warmup: ?usize = null;
    if (lines.next()) |raw_warmup| {
        const trimmed = std.mem.trim(u8, raw_warmup, " \t\r");
        if (trimmed.len > 0) warmup = std.fmt.parseInt(usize, trimmed, 10) catch null;
    }
    return .{ .step = step, .lr = lr, .base = base, .schedule = schedule, .warmup = warmup };
}

fn readProgress(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ?Progress {
    const pp = progressPath(allocator, path) catch return null;
    defer allocator.free(pp);
    const data = std.Io.Dir.cwd().readFileAlloc(io, pp, allocator, .limited(256)) catch return null;
    defer allocator.free(data);
    return parseProgress(data);
}

fn writeProgress(allocator: std.mem.Allocator, io: std.Io, path: []const u8, step: usize, lr: f64, base: f64, schedule: Schedule, warmup: usize) void {
    const pp = progressPath(allocator, path) catch return;
    defer allocator.free(pp);
    const content = std.fmt.allocPrint(allocator, "{d}\n{e}\n{e}\n{s}\n{d}\n", .{ step, lr, base, @tagName(schedule), warmup }) catch return;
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
    start_lr: ?f64 = null,
    offset: usize,
    horizon: usize,
    warmup: usize,
    apply_warmup: bool = false,
    schedule: Schedule,

    fn at(self: LrPlan, step: usize) f64 {
        const local = if (step >= self.offset) step - self.offset else 0;
        if (self.start_lr) |start| {
            if (self.apply_warmup and self.warmup > 0 and local < self.warmup) {
                return lrAt(self.base, local, self.horizon, self.warmup, self.schedule);
            }
            if (self.schedule == .constant) return start;
            const floor = self.base * 0.1;
            if (self.horizon <= 1) return floor;
            const raw = @as(f64, @floatFromInt(local)) / @as(f64, @floatFromInt(self.horizon - 1));
            const p = @min(@max(raw, 0.0), 1.0);
            const shape = switch (self.schedule) {
                .cosine => 0.5 * (1.0 + @cos(std.math.pi * p)),
                .linear => 1.0 - p,
                .constant => 1.0,
            };
            return floor + (start - floor) * shape;
        }
        return lrAt(self.base, local, self.horizon, self.warmup, self.schedule);
    }
};

/// Build the LR schedule for this run. Resuming without an explicit --lr
/// keeps the saved peak (or original base) LR and continues from the saved
/// current rate, skips warmup, and decays to 10% of that peak over the
/// remaining steps. Legacy progress files without a stored peak use
/// saved_lr / 0.1 as the peak, which keeps the rate at the saved value
/// instead of shrinking it again on every resume.
fn makeLrPlan(opts: *const Options, saved_lr: f64, saved_base: ?f64, start_step: usize) LrPlan {
    const resuming = start_step > 0;
    const remaining = if (start_step >= opts.steps) 0 else opts.steps - start_step;
    if (resuming and !opts.lr_given) {
        const peak = saved_base orelse saved_lr / 0.1;
        return .{
            .base = peak,
            .start_lr = saved_lr,
            .offset = start_step,
            .horizon = remaining,
            .warmup = @min(opts.warmup, remaining),
            .apply_warmup = opts.warmup_given and opts.warmup > 0,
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

fn tokensByteLen(bpe: ?*const BpeTokenizer, tokens: []const u16) usize {
    if (bpe) |t| {
        var total: usize = 0;
        for (tokens) |tok| total += t.tokenByteLen(tok);
        return total;
    }
    return tokens.len;
}

fn bitsPerByte(loss_nats: f64, bytes_per_token: f64) f64 {
    if (bytes_per_token <= 0.0) return 0.0;
    return loss_nats / bytes_per_token / std.math.ln2;
}

const EvalMetrics = struct {
    loss: f64,
    bytes_per_token: f64,
};

fn printVal(metrics: EvalMetrics, step: usize) void {
    log.print("val loss {d:.4} nats/tok  {d:.3} bits/byte (step {d})\n", .{
        metrics.loss,
        bitsPerByte(metrics.loss, metrics.bytes_per_token),
        step,
    });
}

/// Deterministic validation loss over evenly spaced fixed windows.
fn evalMetrics(
    model: *LanguageModel,
    allocator: std.mem.Allocator,
    bpe: ?*const BpeTokenizer,
    tokens: []const u16,
    block: usize,
    max_batches: usize,
) !EvalMetrics {
    if (block == 0 or tokens.len <= block) return error.CorpusTooSmall;
    const max_start = tokens.len - block - 1;
    const batches = @min(@max(max_batches, 1), max_start + 1);
    var sum: f64 = 0;
    var bytes_sum: usize = 0;
    for (0..batches) |b| {
        const start = if (batches == 1) 0 else (b * max_start) / (batches - 1);
        sum += try model.evaluate(allocator, tokens[start .. start + block], tokens[start + 1 .. start + block + 1]);
        bytes_sum += tokensByteLen(bpe, tokens[start + 1 .. start + block + 1]);
    }
    const total_tokens = batches * block;
    return .{
        .loss = sum / @as(f64, @floatFromInt(batches)),
        .bytes_per_token = @as(f64, @floatFromInt(bytes_sum)) / @as(f64, @floatFromInt(total_tokens)),
    };
}

fn evalLoss(model: *LanguageModel, allocator: std.mem.Allocator, tokens: []const u16, block: usize, max_batches: usize) !f64 {
    const m = try evalMetrics(model, allocator, null, tokens, block, max_batches);
    return m.loss;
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
        log.print("Loaded corpus from dir {s} ({d} files, {d} bytes)\n", .{ path, names.items.len, out.items.len });
        return out.toOwnedSlice(allocator);
    } else |_| {
        return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(16 * 1024 * 1024));
    }
}

const usage_text =
    \\Usage: gx_ai train-lm [options]
    \\
    \\Options:
    \\  --corpus <path>   Train on a UTF-8 text file or dir (default: built-in sample)
    \\  --save <path>     Save trained model bundle (also --out / -o / --bundle)
    \\  --load <path>     Load a saved model bundle or raw LM file
    \\  --tok <path>      Load/save a separate BPE tokenizer file
    \\  --log <path>      Write terminal log lines to this file
    \\  --export-ternary <path> Export a ternary-quantized model
    \\  --budget-mb <n>   Memory budget for ternary export in MB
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
    \\  --schedule <s>    LR schedule: cosine, linear, constant (default: cosine; restored on resume)
    \\  --warmup <n>      Warmup steps (default: 5% of fresh steps; restored on resume)
    \\  --val <path>      Validation corpus for deterministic held-out loss (--eval alias)
    \\  --eval-every <n>  Print validation loss every n steps (default: 100)
    \\  --eval-batches <n> Validation windows to average (default: 8)
    \\  --save-every <n>  Save a checkpoint every n steps
    \\  --help, -h        Show this help
    \\
    \\Examples:
    \\  gx_ai train-lm
    \\  gx_ai train-lm --corpus notes.txt --steps 3000 --save lm.model
    \\  gx_ai train-lm --corpus train.txt --val val.txt --steps 3000 --save lm.model
    \\  gx_ai train-lm --load lm.model --prompt "Science is" --gen 160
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

test "resumed LR keeps the saved peak and does not shrink per block" {
    const first_opts = Options{ .steps = 5000, .learning_rate = 0.01, .schedule = .cosine };
    const first_plan = makeLrPlan(&first_opts, 0.01, null, 0);
    const mid_lr = first_plan.at(3000);
    try std.testing.expect(mid_lr > 0.002 and mid_lr < 0.01);

    const next_opts = Options{ .steps = 10000, .schedule = .cosine };
    const next_plan = makeLrPlan(&next_opts, mid_lr, 0.01, 3000);
    try std.testing.expectApproxEqAbs(0.01, next_plan.base, 1e-12);
    try std.testing.expectApproxEqAbs(mid_lr, next_plan.at(3000), 1e-12);
    try std.testing.expectApproxEqAbs(0.01 * 0.1, next_plan.at(9999), 1e-5);
    try std.testing.expect(next_plan.at(9999) < next_plan.at(3000));
    try std.testing.expect(next_plan.at(9999) > mid_lr * 0.1);

    const end_plan = makeLrPlan(&Options{ .steps = 10000, .schedule = .cosine }, 0.001, 0.01, 5000);
    try std.testing.expectApproxEqAbs(0.001, end_plan.at(5000), 1e-12);
    try std.testing.expectApproxEqAbs(0.001, end_plan.at(9999), 1e-12);

    const legacy_plan = makeLrPlan(&Options{ .steps = 10000, .schedule = .cosine }, 0.001, null, 5000);
    try std.testing.expectApproxEqAbs(0.001, legacy_plan.at(5000), 1e-12);
    try std.testing.expectApproxEqAbs(0.001, legacy_plan.at(9999), 1e-12);

    const reset_opts = Options{ .steps = 15000, .learning_rate = 0.002, .lr_given = true, .warmup = 10, .schedule = .constant };
    const reset_plan = makeLrPlan(&reset_opts, mid_lr, 0.01, 5000);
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
    try std.testing.expect(p2.base == null);

    const p3 = parseProgress("6500\n6.84e-3\n3.0e-3\n") orelse return error.TestUnexpectedResult;
    try std.testing.expectApproxEqAbs(0.00684, p3.lr.?, 1e-12);
    try std.testing.expectApproxEqAbs(0.003, p3.base.?, 1e-12);
    try std.testing.expect(p3.schedule == null);
    try std.testing.expect(p3.warmup == null);

    const p4 = parseProgress("6500\n6.84e-3\n3.0e-3\nlinear\n12\n") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(Schedule.linear, p4.schedule.?);
    try std.testing.expectEqual(@as(usize, 12), p4.warmup.?);
    try std.testing.expect(parseProgress("not a step") == null);
}

test "resumed schedule and warmup are restored without flags" {
    const p = parseProgress("50\n5.0e-3\n1.0e-2\nlinear\n10\n") orelse return error.TestUnexpectedResult;
    const restored = try parseArgs(&.{ "--load", "m.model", "--steps", "100" });
    try std.testing.expect(!restored.schedule_given);
    try std.testing.expect(!restored.warmup_given);

    var opts = restored;
    if (!opts.schedule_given) {
        if (p.schedule) |s| opts.schedule = s;
    }
    if (!opts.warmup_given) {
        if (p.warmup) |w| opts.warmup = w;
    }
    const plan = makeLrPlan(&opts, 5.0e-3, p.base, p.step);
    try std.testing.expectEqual(Schedule.linear, plan.schedule);
    try std.testing.expectEqual(@as(usize, 10), plan.warmup);
    try std.testing.expect(!plan.apply_warmup);
    try std.testing.expectApproxEqAbs(5.0e-3, plan.at(50), 1e-12);
    try std.testing.expectApproxEqAbs(1.0e-3, plan.at(99), 1e-5);

    const explicit = try parseArgs(&.{ "--schedule", "cosine", "--warmup", "3" });
    try std.testing.expect(explicit.schedule_given);
    try std.testing.expect(explicit.warmup_given);
    try std.testing.expectEqual(Schedule.cosine, explicit.schedule);
    try std.testing.expectEqual(@as(usize, 3), explicit.warmup);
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
    try std.testing.expect(opts.log_path == null);

    const custom = try parseArgs(&.{
        "--byte", "--vocab", "2048", "--lr", "0.001", "--accum", "16",
        "--val", "val.txt", "--eval-every", "50", "--eval-batches", "4", "--steps", "100",
        "--log", "run.log",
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
    try std.testing.expectEqualStrings("run.log", custom.log_path.?);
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

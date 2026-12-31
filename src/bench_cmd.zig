//! Opt-in benchmark: `gx_ai bench [options]`.
//!
//! Measures QA answer latency, LM generation speed (tokens per second), and
//! local serve request latency. Results can be saved to a JSON baseline and
//! compared with later runs. This command is not part of `zig build test`.

const std = @import("std");
const builtin = @import("builtin");
const log = @import("log.zig");
const qa = @import("qa.zig");
const gx_bundle = @import("gx_bundle.zig");
const lm_bundle = @import("lm_bundle.zig");
const lm = @import("lm.zig");
const LanguageModel = lm.LanguageModel;
const BpeTokenizer = @import("bpe.zig").BpeTokenizer;
const ByteTokenizer = @import("tokenizer.zig").ByteTokenizer;
const eval_cmd = @import("eval_cmd.zig");
const server = @import("server.zig");

const Metrics = struct {
    qa_latency_ms: f64,
    lm_tokens_per_second: f64,
    serve_latency_ms: f64,
};

const BenchmarkResult = struct {
    metrics: Metrics,
    runs: usize,
    qa_cases: usize,
    lm_tokens: usize,
    serve_requests: usize,
};

const Baseline = struct {
    qa_latency_ms: f64,
    lm_tokens_per_second: f64,
    serve_latency_ms: f64,
};

const bench_usage =
    \\Usage: gx_ai bench [options]
    \\
    \\Run the opt-in benchmark and compare it with a saved baseline.
    \\This command is separate from `zig build test`.
    \\
    \\Measures:
    \\  QA answer latency      Average time per question from the golden set
    \\  LM tokens per second   Generation speed on a fixed prompt
    \\  Serve request latency  Average localhost POST /v1/chat/completions time
    \\
    \\Options:
    \\  --qa-model <path>       QA model (default: asset/gx_ai-local.model)
    \\  --set <path>            Golden questions JSON (default: eval/golden.json)
    \\  --lm-model <path>       Optional LM bundle/model (default: small built-in LM)
    \\  --lm-tokens <n>         New tokens to generate (default: 32)
    \\  --serve-requests <n>    Measured serve requests (default: 8)
    \\  --runs <n>              Measurement runs per metric; median is reported (default: 5)
    \\  --baseline <path>       Saved baseline JSON (default: bench/baseline.json)
    \\  --save-baseline         Save current results to the baseline file
    \\  --max-regression <pct>  Allowed slowdown or speed drop in percent (default: 25)
    \\  --json                  Print machine-readable JSON result
    \\  --log <path>            Append terminal log lines to this file
    \\  --help, -h              Show this help
    \\
;

fn nextValue(args: []const []const u8, i: *usize, inline_val: ?[]const u8, flag: []const u8) ![]const u8 {
    if (inline_val) |v| return v;
    i.* += 1;
    if (i.* >= args.len) {
        log.print("Missing value for {s}\n", .{flag});
        return error.MissingValue;
    }
    return args[i.*];
}

fn parsePositiveUsize(raw: []const u8, flag: []const u8) !usize {
    const n = std.fmt.parseInt(usize, raw, 10) catch {
        log.print("Invalid integer for {s}: {s}\n", .{ flag, raw });
        return error.InvalidValue;
    };
    if (n == 0) {
        log.print("{s} must be greater than zero.\n", .{flag});
        return error.InvalidValue;
    }
    return n;
}

fn parseNonNegativeFloat(raw: []const u8, flag: []const u8) !f64 {
    const v = std.fmt.parseFloat(f64, raw) catch {
        log.print("Invalid number for {s}: {s}\n", .{ flag, raw });
        return error.InvalidValue;
    };
    if (!std.math.isFinite(v) or v < 0) {
        log.print("{s} must be zero or greater: {s}\n", .{ flag, raw });
        return error.InvalidValue;
    }
    return v;
}

fn loadQaBundle(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !qa.ModelBundle {
    if (gx_bundle.load(allocator, io, path)) |loaded| {
        var sections = loaded;
        defer sections.deinit(allocator);
        if (sections.qa.len == 0) return error.NoQaSection;
        return qa.loadBundleFromBytes(allocator, sections.qa);
    } else |_| {}
    return qa.loadBundle(allocator, io, path);
}

fn benchmarkQa(
    allocator: std.mem.Allocator,
    io: std.Io,
    qa_model_path: []const u8,
    cases: []const eval_cmd.Case,
) !struct { latency_ms: f64, cases: usize } {
    if (cases.len == 0) return error.NoCases;
    var bundle = try loadQaBundle(allocator, io, qa_model_path);
    defer bundle.deinit(allocator);
    if (bundle.facts.len == 0) return error.NoFacts;
    const answerer = server.Answerer.fromModel(bundle.model, bundle.facts);

    var work = std.heap.ArenaAllocator.init(allocator);
    defer work.deinit();

    // Warm up once so first-call allocation does not dominate the measurement.
    _ = work.reset(.retain_capacity);
    _ = try answerer.tryAnswer(work.allocator(), cases[0].question);

    var total_ns: u64 = 0;
    for (cases) |c| {
        _ = work.reset(.retain_capacity);
        const started = std.Io.Clock.Timestamp.now(io, .awake);
        _ = try answerer.tryAnswer(work.allocator(), c.question);
        const elapsed = @max(started.raw.untilNow(io, .awake).toNanoseconds(), 1);
        total_ns +|= @intCast(@min(elapsed, @as(i96, std.math.maxInt(u64))));
    }
    const average_ms = (@as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(cases.len))) / 1_000_000.0;
    return .{ .latency_ms = average_ms, .cases = cases.len };
}

const LmBench = struct {
    tokens_per_second: f64,
    tokens: usize,
};

fn benchmarkLm(
    allocator: std.mem.Allocator,
    io: std.Io,
    lm_model_path: ?[]const u8,
    max_new: usize,
) !LmBench {
    var model: LanguageModel = undefined;
    var bpe: ?BpeTokenizer = null;
    defer {
        model.deinit();
        if (bpe) |*t| t.deinit();
    }

    if (lm_model_path) |path| {
        if (lm_bundle.load(allocator, io, path)) |bundle| {
            var b = bundle;
            model = b.model;
            model.mmap_data = b.mmap_data;
            b.mmap_data = null;
            bpe = b.tok;
            b.tok = null;
            b.moved = true;
            b.deinit();
        } else |_| {
            model = LanguageModel.load(allocator, io, path) catch |err| {
                log.print("Could not load LM model {s}: {s}\n", .{ path, @errorName(err) });
                return error.InvalidLmModel;
            };
            if (model.config.vocab_size != ByteTokenizer.vocab_size) {
                model.deinit();
                return error.MissingLmTokenizer;
            }
        }
    } else {
        // Small deterministic model so the benchmark works without a saved LM file.
        var prng = std.Random.DefaultPrng.init(12345);
        const cfg = lm.Config{
            .vocab_size = ByteTokenizer.vocab_size,
            .context_len = 32,
            .embed_dim = 32,
            .n_heads = 4,
            .n_layers = 1,
            .mlp_dim = 64,
        };
        model = try LanguageModel.init(allocator, cfg, prng.random());
    }

    const prompt = "The sky is blue because air scatters light.";
    const prompt_tokens = if (bpe) |*t|
        try t.encode(allocator, prompt)
    else
        try ByteTokenizer.encode(allocator, prompt);
    defer allocator.free(prompt_tokens);

    var warmup_prng = std.Random.DefaultPrng.init(7);
    const warmup_tokens = try model.generate(allocator, prompt_tokens, @min(max_new, 4), 0.0, warmup_prng.random());
    defer allocator.free(warmup_tokens);

    var prng = std.Random.DefaultPrng.init(42);
    const started = std.Io.Clock.Timestamp.now(io, .awake);
    const out_tokens = try model.generate(allocator, prompt_tokens, max_new, 0.0, prng.random());
    defer allocator.free(out_tokens);
    const elapsed = @max(started.raw.untilNow(io, .awake).toNanoseconds(), 1);
    const kept_prompt = @min(prompt_tokens.len, model.config.context_len);
    const new_tokens = if (out_tokens.len > kept_prompt) out_tokens.len - kept_prompt else 0;
    const elapsed_s = @as(f64, @floatFromInt(elapsed)) / 1_000_000_000.0;
    return .{
        .tokens_per_second = @as(f64, @floatFromInt(new_tokens)) / elapsed_s,
        .tokens = new_tokens,
    };
}

fn loadBaseline(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !?Baseline {
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer allocator.free(data);
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch return error.InvalidBaseline;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidBaseline;
    const obj = parsed.value.object;
    return .{
        .qa_latency_ms = try jsonNumber(obj.get("qa_latency_ms")),
        .lm_tokens_per_second = try jsonNumber(obj.get("lm_tokens_per_second")),
        .serve_latency_ms = try jsonNumber(obj.get("serve_latency_ms")),
    };
}

fn jsonNumber(value: ?std.json.Value) !f64 {
    const v = value orelse return error.InvalidBaseline;
    const n: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return error.InvalidBaseline,
    };
    if (!std.math.isFinite(n) or n < 0) return error.InvalidBaseline;
    return n;
}

fn saveBaseline(allocator: std.mem.Allocator, io: std.Io, path: []const u8, m: Metrics) !void {
    if (std.fs.path.dirname(path)) |dir| {
        std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    }
    const commit = gitCommit(allocator, io);
    defer if (commit) |c| allocator.free(c);
    const platform = platformString(allocator) catch null;
    defer if (platform) |p| allocator.free(p);
    const commit_str = commit orelse "unknown";
    const platform_str = platform orelse "unknown";

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\n");
    try w.print("  \"qa_latency_ms\": {d:.6},\n", .{m.qa_latency_ms});
    try w.print("  \"lm_tokens_per_second\": {d:.3},\n", .{m.lm_tokens_per_second});
    try w.print("  \"serve_latency_ms\": {d:.6},\n", .{m.serve_latency_ms});
    try w.print("  \"commit\": \"{s}\",\n", .{commit_str});
    try w.print("  \"platform\": \"{s}\"\n", .{platform_str});
    try w.writeAll("}\n");
    var tmp_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const tmp_path = try std.fmt.bufPrint(&tmp_buf, "{s}.saving", .{path});
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    {
        var file = try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
        defer file.close(io);
        try file.writeStreamingAll(io, out.written());
    }
    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
}

const MetricCheck = struct {
    label: []const u8,
    unit: []const u8,
    current: f64,
    baseline: f64,
    delta_pct: f64,
    regressed: bool,
};

fn checkMetric(label: []const u8, unit: []const u8, current: f64, baseline: f64, lower_is_better: bool, max_regression_pct: f64) MetricCheck {
    const delta_pct = if (baseline > 0)
        (current - baseline) / baseline * 100.0
    else
        0.0;
    const factor = 1.0 + max_regression_pct / 100.0;
    const drop_factor = if (max_regression_pct >= 100.0) 0.0 else 1.0 - max_regression_pct / 100.0;
    const regressed = if (lower_is_better)
        baseline > 0 and current > baseline * factor
    else
        baseline > 0 and current < baseline * drop_factor;
    return .{
        .label = label,
        .unit = unit,
        .current = current,
        .baseline = baseline,
        .delta_pct = delta_pct,
        .regressed = regressed,
    };
}

fn printJsonResult(allocator: std.mem.Allocator, io: std.Io, result: *const BenchmarkResult, checks: ?[3]MetricCheck) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;
    const commit = gitCommit(allocator, io);
    defer if (commit) |c| allocator.free(c);
    const platform = platformString(allocator) catch null;
    defer if (platform) |p| allocator.free(p);
    try w.writeAll("{\n");
    try w.print("  \"qa_latency_ms\": {d:.6},\n", .{result.metrics.qa_latency_ms});
    try w.print("  \"lm_tokens_per_second\": {d:.3},\n", .{result.metrics.lm_tokens_per_second});
    try w.print("  \"serve_latency_ms\": {d:.6},\n", .{result.metrics.serve_latency_ms});
    try w.print("  \"runs\": {d},\n", .{result.runs});
    try w.print("  \"qa_cases\": {d},\n", .{result.qa_cases});
    try w.print("  \"lm_tokens\": {d},\n", .{result.lm_tokens});
    try w.print("  \"serve_requests\": {d},\n", .{result.serve_requests});
    try w.print("  \"commit\": \"{s}\",\n", .{commit orelse "unknown"});
    try w.print("  \"platform\": \"{s}\"\n", .{platform orelse "unknown"});
    if (checks) |c| {
        try w.writeAll(",\n  \"regressions\": [\n");
        for (c, 0..) |m, idx| {
            try w.print("    {{\"label\":\"{s}\",\"delta_pct\":{d:.3},\"regressed\":{s}}}{s}\n", .{
                m.label, m.delta_pct, if (m.regressed) "true" else "false", if (idx + 1 < c.len) "," else "",
            });
        }
        try w.writeAll("  ]\n");
    } else {
        try w.writeAll("\n");
    }
    try w.writeAll("}\n");
    try std.Io.File.stdout().writeStreamingAll(io, out.written());
}

fn printReport(allocator: std.mem.Allocator, io: std.Io, result: *const BenchmarkResult, checks: ?[3]MetricCheck) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("gx_ai benchmark\n");
    try w.print("Runs: {d} (median)   QA cases: {d}   LM tokens: {d}   Serve requests: {d}\n\n", .{
        result.runs, result.qa_cases, result.lm_tokens, result.serve_requests,
    });
    if (checks) |c| {
        for (c) |m| {
            const status = if (m.regressed) "REGRESSION" else "ok";
            const sign: []const u8 = if (m.delta_pct >= 0) "+" else "";
            try w.print("{s}: {d:.3} {s}   baseline {d:.3} {s}   {s}{d:.1}%   {s}\n", .{
                m.label, m.current, m.unit, m.baseline, m.unit, sign, m.delta_pct, status,
            });
        }
    } else {
        try w.print("QA answer latency: {d:.3} ms\n", .{result.metrics.qa_latency_ms});
        try w.print("LM tokens per second: {d:.3} tok/s\n", .{result.metrics.lm_tokens_per_second});
        try w.print("Serve request latency: {d:.3} ms\n", .{result.metrics.serve_latency_ms});
    }
    try std.Io.File.stdout().writeStreamingAll(io, out.written());
}

fn median(values: []f64) f64 {
    if (values.len == 0) return 0.0;
    std.mem.sortUnstable(f64, values, {}, struct {
        fn less(_: void, a: f64, b: f64) bool {
            return a < b;
        }
    }.less);
    const mid = values.len / 2;
    if (values.len % 2 == 1) return values[mid];
    return (values[mid - 1] + values[mid]) / 2.0;
}

fn gitCommit(allocator: std.mem.Allocator, io: std.Io) ?[]u8 {
    const result = std.process.run(allocator, io, .{ .argv = &.{ "git", "rev-parse", "HEAD" } }) catch return null;
    defer allocator.free(result.stderr);
    switch (result.term) {
        .exited => |code| if (code != 0) {
            allocator.free(result.stdout);
            return null;
        },
        else => {
            allocator.free(result.stdout);
            return null;
        },
    }
    const trimmed = std.mem.trim(u8, result.stdout, " \t\r\n");
    const out = allocator.dupe(u8, trimmed) catch {
        allocator.free(result.stdout);
        return null;
    };
    allocator.free(result.stdout);
    return out;
}

fn platformString(allocator: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}-{s}", .{ @tagName(builtin.os.tag), @tagName(builtin.cpu.arch) });
}

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    var qa_model_path: []const u8 = server.default_model_path;
    var set_path: []const u8 = "eval/golden.json";
    var lm_model_path: ?[]const u8 = null;
    var lm_tokens: usize = 32;
    var serve_requests: usize = 8;
    var runs: usize = 5;
    var baseline_path: []const u8 = "bench/baseline.json";
    var save_baseline = false;
    var max_regression: f64 = 25.0;
    var json_output = false;
    var log_path: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        const eq = std.mem.indexOfScalar(u8, raw, '=');
        const flag = if (eq) |idx| raw[0..idx] else raw;
        const inline_val: ?[]const u8 = if (eq) |idx| raw[idx + 1 ..] else null;
        if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
            try std.Io.File.stdout().writeStreamingAll(io, bench_usage);
            return;
        } else if (std.mem.eql(u8, flag, "--qa-model")) {
            qa_model_path = try nextValue(args, &i, inline_val, flag);
        } else if (std.mem.eql(u8, flag, "--set")) {
            set_path = try nextValue(args, &i, inline_val, flag);
        } else if (std.mem.eql(u8, flag, "--lm-model")) {
            lm_model_path = try nextValue(args, &i, inline_val, flag);
        } else if (std.mem.eql(u8, flag, "--lm-tokens")) {
            lm_tokens = try parsePositiveUsize(try nextValue(args, &i, inline_val, flag), flag);
        } else if (std.mem.eql(u8, flag, "--serve-requests")) {
            serve_requests = try parsePositiveUsize(try nextValue(args, &i, inline_val, flag), flag);
        } else if (std.mem.eql(u8, flag, "--runs")) {
            runs = try parsePositiveUsize(try nextValue(args, &i, inline_val, flag), flag);
        } else if (std.mem.eql(u8, flag, "--baseline")) {
            baseline_path = try nextValue(args, &i, inline_val, flag);
        } else if (std.mem.eql(u8, flag, "--save-baseline")) {
            save_baseline = true;
        } else if (std.mem.eql(u8, flag, "--max-regression")) {
            max_regression = try parseNonNegativeFloat(try nextValue(args, &i, inline_val, flag), flag);
        } else if (std.mem.eql(u8, flag, "--json")) {
            json_output = true;
        } else if (std.mem.eql(u8, flag, "--log")) {
            log_path = try nextValue(args, &i, inline_val, flag);
        } else {
            log.print("Unknown argument: {s}\n{s}", .{ raw, bench_usage });
            return error.UnknownArgument;
        }
    }

    try log.init(io, log_path);
    defer log.deinit();

    const set_bytes = std.Io.Dir.cwd().readFileAlloc(io, set_path, allocator, .limited(4 * 1024 * 1024)) catch |err| {
        log.print("Could not read set {s}: {s}\n", .{ set_path, @errorName(err) });
        return error.InvalidArgument;
    };
    defer allocator.free(set_bytes);
    const cases = eval_cmd.parseCases(allocator, set_bytes) catch |err| {
        log.print("Could not parse set {s}: {s}\n", .{ set_path, @errorName(err) });
        return error.InvalidArgument;
    };
    if (cases.len == 0) {
        log.print("Set {s} has no cases.\n", .{set_path});
        return error.InvalidArgument;
    }

    const questions = try allocator.alloc([]const u8, cases.len);
    defer allocator.free(questions);
    for (cases, 0..) |c, idx| questions[idx] = c.question;

    const qa_samples = try allocator.alloc(f64, runs);
    defer allocator.free(qa_samples);
    const lm_samples = try allocator.alloc(f64, runs);
    defer allocator.free(lm_samples);
    const serve_samples = try allocator.alloc(f64, runs);
    defer allocator.free(serve_samples);

    var qa_cases: usize = cases.len;
    var lm_tokens_measured: usize = 0;
    var serve_requests_measured: usize = serve_requests;

    var r: usize = 0;
    while (r < runs) : (r += 1) {
        const qa_bench = try benchmarkQa(allocator, io, qa_model_path, cases);
        qa_samples[r] = qa_bench.latency_ms;
        qa_cases = qa_bench.cases;

        const lm_bench = try benchmarkLm(allocator, io, lm_model_path, lm_tokens);
        lm_samples[r] = lm_bench.tokens_per_second;
        lm_tokens_measured = lm_bench.tokens;

        // One warm-up request, then the measured requests. The questions rotate
        // so repeated runs do not just hit the server answer cache.
        const serve_bench = try server.benchmarkServeLatency(
            allocator,
            io,
            qa_model_path,
            null,
            questions,
            1,
            serve_requests,
        );
        serve_samples[r] = (@as(f64, @floatFromInt(serve_bench.latency_ns_total)) / @as(f64, @floatFromInt(serve_bench.requests))) / 1_000_000.0;
        serve_requests_measured = serve_bench.requests;
    }

    const qa_median = median(qa_samples);
    const lm_median = median(lm_samples);
    const serve_median = median(serve_samples);

    const result = BenchmarkResult{
        .metrics = .{
            .qa_latency_ms = qa_median,
            .lm_tokens_per_second = lm_median,
            .serve_latency_ms = serve_median,
        },
        .runs = runs,
        .qa_cases = qa_cases,
        .lm_tokens = lm_tokens_measured,
        .serve_requests = serve_requests_measured,
    };

    const old_baseline = loadBaseline(allocator, io, baseline_path) catch |err| {
        log.print("Could not read baseline {s}: {s}\n", .{ baseline_path, @errorName(err) });
        return error.InvalidBaseline;
    };

    var checks: ?[3]MetricCheck = null;
    if (old_baseline) |b| {
        checks = .{
            checkMetric("QA answer latency", "ms", result.metrics.qa_latency_ms, b.qa_latency_ms, true, max_regression),
            checkMetric("LM tokens per second", "tok/s", result.metrics.lm_tokens_per_second, b.lm_tokens_per_second, false, max_regression),
            checkMetric("Serve request latency", "ms", result.metrics.serve_latency_ms, b.serve_latency_ms, true, max_regression),
        };
    }

    if (json_output) {
        try printJsonResult(allocator, io, &result, checks);
    } else {
        try printReport(allocator, io, &result, checks);
    }
    if (save_baseline) {
        try saveBaseline(allocator, io, baseline_path, result.metrics);
        try std.Io.File.stdout().writeStreamingAll(io, "Saved baseline.\n");
        return;
    }
    if (old_baseline == null) {
        try std.Io.File.stdout().writeStreamingAll(io, "No saved baseline. Run again with --save-baseline to create one.\n");
        return;
    }
    if (checks) |c| {
        var regressions: usize = 0;
        for (c) |m| {
            if (m.regressed) regressions += 1;
        }
        if (regressions > 0) {
            log.print("Benchmark regression: {d} metric(s) outside {d:.1}% tolerance.\n", .{ regressions, max_regression });
            return error.BenchmarkRegression;
        }
    }
}

test "baseline JSON round trip and regression checks" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const path = try std.fmt.allocPrint(allocator, "{s}/baseline.json", .{dir_buf[0..dir_len]});
    defer allocator.free(path);

    try saveBaseline(allocator, io, path, .{ .qa_latency_ms = 1.25, .lm_tokens_per_second = 100.0, .serve_latency_ms = 2.5 });
    const loaded = (try loadBaseline(allocator, io, path)) orelse return error.TestUnexpectedResult;
    try std.testing.expectApproxEqAbs(@as(f64, 1.25), loaded.qa_latency_ms, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), loaded.lm_tokens_per_second, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), loaded.serve_latency_ms, 1e-6);

    const ok_qa = checkMetric("qa", "ms", 1.30, 1.25, true, 25.0);
    try std.testing.expect(!ok_qa.regressed);
    const bad_qa = checkMetric("qa", "ms", 2.0, 1.25, true, 25.0);
    try std.testing.expect(bad_qa.regressed);
    const ok_lm = checkMetric("lm", "tok/s", 80.0, 100.0, false, 25.0);
    try std.testing.expect(!ok_lm.regressed);
    const bad_lm = checkMetric("lm", "tok/s", 50.0, 100.0, false, 25.0);
    try std.testing.expect(bad_lm.regressed);
}

test "benchmark measures QA and LM latency" {
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const test_facts = [_]qa.Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light." },
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass toward each other." },
    };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const model_path = try std.fmt.allocPrint(a, "{s}/qa.model", .{dir_buf[0..dir_len]});
    var model = try qa.Model.init(std.testing.allocator, test_facts.len);
    defer std.testing.allocator.free(model.weights);
    defer std.testing.allocator.free(model.bias);
    try model.train(std.testing.allocator, &test_facts);
    try qa.saveBundle(&model, io, model_path, &test_facts);

    const cases = [_]eval_cmd.Case{
        .{ .id = "sky", .category = .science, .question = "Why is the sky blue?", .keywords = &.{ "scatter", "blue" }, .expect = .answer },
        .{ .id = "gravity", .category = .science, .question = "What is gravity?", .keywords = &.{ "mass", "pull" }, .expect = .answer },
    };
    const qa_result = try benchmarkQa(a, io, model_path, &cases);
    try std.testing.expectEqual(@as(usize, 2), qa_result.cases);
    try std.testing.expect(qa_result.latency_ms >= 0.0);

    const lm_result = try benchmarkLm(a, io, null, 8);
    try std.testing.expectEqual(@as(usize, 8), lm_result.tokens);
    try std.testing.expect(lm_result.tokens_per_second > 0.0);
}

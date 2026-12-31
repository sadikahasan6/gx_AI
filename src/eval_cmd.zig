//! Golden eval for the QA model: `gx_ai eval [--qa-model path] [--set path]`.
//!
//! The golden set is a JSON array of cases:
//!   {"id": "...", "category": "science|general|unknown|trick",
//!    "question": "...", "expected": "...", "keywords": ["word|alt", ...]}
//!   {"id": "...", "category": "unknown", "question": "..."}
//!
//! A case with `keywords` expects the stored QA answer to contain at least one
//! alternative from every keyword group (`a|b` means "a or b"). A case without
//! `keywords` expects the safe fallback (no confident answer). An explicit
//! `"expect": "answer"` or `"expect": "fallback"` overrides that rule.

const std = @import("std");
const log = @import("log.zig");
const qa = @import("qa.zig");
const gx_bundle = @import("gx_bundle.zig");
const server = @import("server.zig");

pub const Category = enum {
    science,
    general,
    unknown,
    trick,

    pub fn label(self: Category) []const u8 {
        return @tagName(self);
    }
};

pub const Expect = enum { answer, fallback };

pub const Case = struct {
    id: []const u8,
    category: Category,
    question: []const u8,
    expected: []const u8 = "",
    keywords: []const []const u8 = &.{},
    expect: Expect,
};

pub const Outcome = enum {
    correct,
    safe_fallback,
    unexpected_fallback,
    wrong_answer,

    pub fn label(self: Outcome) []const u8 {
        return switch (self) {
            .correct => "correct",
            .safe_fallback => "safe_fallback",
            .unexpected_fallback => "missed_answer",
            .wrong_answer => "wrong_answer",
        };
    }
};

pub const Totals = struct {
    cases: usize = 0,
    correct: usize = 0,
    safe_fallback: usize = 0,
    unexpected_fallback: usize = 0,
    wrong_answer: usize = 0,
};

pub const Summary = struct {
    totals: Totals = .{},
    by_category: [4]Totals = @splat(.{}),
    answer_cases: usize = 0,
    answer_correct: usize = 0,
    fallback_cases: usize = 0,
    fallback_safe: usize = 0,

    pub fn add(self: *Summary, category: Category, expect: Expect, outcome: Outcome) void {
        const ci: usize = @intFromEnum(category);
        for ([_]*Totals{ &self.totals, &self.by_category[ci] }) |t| {
            t.cases += 1;
            switch (outcome) {
                .correct => t.correct += 1,
                .safe_fallback => t.safe_fallback += 1,
                .unexpected_fallback => t.unexpected_fallback += 1,
                .wrong_answer => t.wrong_answer += 1,
            }
        }
        if (expect == .answer) {
            self.answer_cases += 1;
            if (outcome == .correct) self.answer_correct += 1;
        } else {
            self.fallback_cases += 1;
            if (outcome == .safe_fallback) self.fallback_safe += 1;
        }
    }

    /// QA accuracy over answer cases, as a percent (0 when there are none).
    pub fn qaAccuracy(self: *const Summary) f64 {
        if (self.answer_cases == 0) return 0;
        return 100.0 * @as(f64, @floatFromInt(self.answer_correct)) / @as(f64, @floatFromInt(self.answer_cases));
    }

    /// Safe-fallback rate over fallback cases, as a percent (0 when there are none).
    pub fn fallbackRate(self: *const Summary) f64 {
        if (self.fallback_cases == 0) return 0;
        return 100.0 * @as(f64, @floatFromInt(self.fallback_safe)) / @as(f64, @floatFromInt(self.fallback_cases));
    }

    /// Cases that did not meet their expectation (missed answers and wrong answers).
    pub fn regressions(self: *const Summary) usize {
        return self.totals.unexpected_fallback + self.totals.wrong_answer;
    }
};

fn parseCategory(text: []const u8) ?Category {
    return std.meta.stringToEnum(Category, text);
}

fn stringField(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// Parse golden eval cases. Strings are copied into `allocator`.
pub fn parseCases(allocator: std.mem.Allocator, data: []const u8) ![]Case {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch return error.InvalidEvalSet;
    defer parsed.deinit();
    if (parsed.value != .array) return error.InvalidEvalSet;

    var cases: std.ArrayList(Case) = .empty;
    errdefer {
        for (cases.items) |c| freeCaseFields(allocator, c);
        cases.deinit(allocator);
    }
    for (parsed.value.array.items, 0..) |item, idx| {
        if (item != .object) return error.InvalidEvalSet;
        const obj = item.object;
        const question_raw = stringField(obj, "question") orelse return error.InvalidEvalSet;
        const category_raw = stringField(obj, "category") orelse return error.InvalidEvalSet;
        const category = parseCategory(category_raw) orelse return error.InvalidEvalSet;

        var keywords: std.ArrayList([]const u8) = .empty;
        errdefer {
            for (keywords.items) |k| allocator.free(k);
            keywords.deinit(allocator);
        }
        if (obj.get("keywords")) |kw| {
            if (kw != .array) return error.InvalidEvalSet;
            for (kw.array.items) |k| {
                if (k != .string or k.string.len == 0) return error.InvalidEvalSet;
                const kdup = try allocator.dupe(u8, k.string);
                errdefer allocator.free(kdup);
                try keywords.append(allocator, kdup);
            }
        }

        const expect: Expect = if (stringField(obj, "expect")) |e| blk: {
            if (std.mem.eql(u8, e, "answer")) break :blk .answer;
            if (std.mem.eql(u8, e, "fallback")) break :blk .fallback;
            return error.InvalidEvalSet;
        } else if (keywords.items.len > 0) .answer else .fallback;

        const id = if (stringField(obj, "id")) |s| try allocator.dupe(u8, s) else try std.fmt.allocPrint(allocator, "case-{d}", .{idx + 1});
        errdefer allocator.free(id);
        const question = try allocator.dupe(u8, question_raw);
        errdefer allocator.free(question);
        const expected = try allocator.dupe(u8, stringField(obj, "expected") orelse "");
        errdefer allocator.free(expected);
        const keyword_slice = try keywords.toOwnedSlice(allocator);
        errdefer {
            for (keyword_slice) |k| allocator.free(k);
            allocator.free(keyword_slice);
        }
        try cases.append(allocator, .{
            .id = id,
            .category = category,
            .question = question,
            .expected = expected,
            .keywords = keyword_slice,
            .expect = expect,
        });
    }
    return cases.toOwnedSlice(allocator);
}

fn freeCaseFields(allocator: std.mem.Allocator, c: Case) void {
    allocator.free(c.id);
    allocator.free(c.question);
    allocator.free(c.expected);
    for (c.keywords) |k| allocator.free(k);
    allocator.free(c.keywords);
}

fn freeCases(allocator: std.mem.Allocator, cases: []Case) void {
    for (cases) |c| freeCaseFields(allocator, c);
    allocator.free(cases);
}

/// True when the answer matches every keyword group. A group like "pull|attract"
/// matches when any alternative appears in the answer (case-insensitive).
pub fn matchesKeywords(answer: []const u8, keywords: []const []const u8) bool {
    if (keywords.len == 0) return false;
    for (keywords) |group| {
        var matched = false;
        var it = std.mem.splitScalar(u8, group, '|');
        while (it.next()) |alt| {
            const needle = std.mem.trim(u8, alt, " ");
            if (needle.len == 0) continue;
            if (containsIgnoreCase(answer, needle)) {
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    return true;
}

/// True when `needle` appears in `haystack` (ASCII case-insensitive).
pub fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Grade one case. `answer` is null when the model gave the safe fallback.
pub fn grade(c: Case, answer: ?[]const u8) Outcome {
    switch (c.expect) {
        .answer => {
            const a = answer orelse return .unexpected_fallback;
            return if (matchesKeywords(a, c.keywords)) .correct else .wrong_answer;
        },
        .fallback => {
            if (answer == null) return .safe_fallback;
            return .wrong_answer;
        },
    }
}

pub const CaseResult = struct {
    case: Case,
    answer: ?[]const u8,
    outcome: Outcome,
    source: []const u8,
    confidence: f64,
    latency_ms: f64,
    tokens_per_second: f64,
};

/// Same token estimate as the server uses when no LM tokenizer is loaded.
fn countApproxTokens(text: []const u8) usize {
    var n: usize = 0;
    var in_word = false;
    for (text) |c| {
        const ws = c == ' ' or c == '\n' or c == '\t' or c == '\r';
        if (!ws and !in_word) {
            in_word = true;
            n += 1;
        } else if (ws) {
            in_word = false;
        }
    }
    return if (n == 0) @min(text.len, 1) else n;
}

/// Run all cases against one QA model. Answers stay valid until `allocator` is freed.
pub fn evaluate(allocator: std.mem.Allocator, io: std.Io, answerer: *const server.Answerer, cases: []const Case) ![]CaseResult {
    const results = try allocator.alloc(CaseResult, cases.len);
    errdefer allocator.free(results);
    var work = std.heap.ArenaAllocator.init(allocator);
    defer work.deinit();
    for (cases, 0..) |c, i| {
        _ = work.reset(.retain_capacity);
        const started = std.Io.Clock.Timestamp.now(io, .awake);
        const match = try answerer.tryFactMatch(work.allocator(), c.question);
        const elapsed_ns = @max(started.raw.untilNow(io, .awake).toNanoseconds(), 1);
        const elapsed_s = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000_000.0;
        const answer: ?[]const u8 = if (match) |m| m.fact.a else null;
        const tokens = if (answer) |a| countApproxTokens(a) else 0;
        results[i] = .{
            .case = c,
            .answer = answer,
            .outcome = grade(c, answer),
            .source = if (match != null) "qa" else "fallback",
            .confidence = if (match) |m| m.confidence else 0,
            .latency_ms = elapsed_s * 1000.0,
            .tokens_per_second = @as(f64, @floatFromInt(tokens)) / elapsed_s,
        };
    }
    return results;
}

pub fn summarize(cases: []const Case, results: []const CaseResult) Summary {
    var s: Summary = .{};
    for (cases, results) |c, r| s.add(c.category, c.expect, r.outcome);
    return s;
}

fn loadBundleAny(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !qa.ModelBundle {
    if (gx_bundle.load(allocator, io, path)) |loaded| {
        var sections = loaded;
        defer sections.deinit(allocator);
        if (sections.qa.len == 0) return error.NoQaSection;
        return qa.loadBundleFromBytes(allocator, sections.qa);
    } else |_| {}
    return qa.loadBundle(allocator, io, path);
}

const eval_usage =
    \\Usage: gx_ai eval [options]
    \\
    \\Run the golden QA eval set and report QA accuracy, safe-fallback rate,
    \\and regressions.
    \\
    \\Options:
    \\  --qa-model <path>     QA model (.model) to test (default: asset/gx_ai-local.model)
    \\  --set <path>          Golden eval set JSON (default: eval/golden.json)
    \\  --verbose, -v         Print each case with its answer and outcome
    \\  --json                Print the summary as JSON
    \\  --min-qa <percent>    Exit with code 1 when QA accuracy is below this
    \\  --min-fallback <pct>  Exit with code 1 when safe-fallback rate is below this
    \\  --log <path>          Write terminal log lines to this file
    \\  --help, -h            Show this help
    \\
;

fn printReport(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_path: []const u8,
    set_path: []const u8,
    cases: []const Case,
    results: []const CaseResult,
    summary: *const Summary,
    verbose: bool,
    as_json: bool,
) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    if (verbose) {
        for (results) |r| {
            try w.print("[{s}] {s} ({s}) -> {s}\n", .{ r.outcome.label(), r.case.id, r.case.category.label(), r.case.question });
            if (r.answer) |a| {
                try w.print("    answer: {s}\n", .{a});
            } else {
                try w.print("    answer: (safe fallback)\n", .{});
            }
            if (r.case.expected.len > 0) try w.print("    expected: {s}\n", .{r.case.expected});
            try w.print("    debug: source={s} confidence={d:.3} latency_ms={d:.3} tok/s={d:.1}\n", .{
                r.source, r.confidence, r.latency_ms, r.tokens_per_second,
            });
        }
        try w.writeAll("\n");
    }

    if (as_json) {
        try w.writeAll("{\"model\":");
        try writeJsonString(w, model_path);
        try w.writeAll(",\"set\":");
        try writeJsonString(w, set_path);
        try w.print(",\"cases\":{d},\"qa_accuracy\":{d:.1},\"answer_cases\":{d},\"answer_correct\":{d}", .{
            cases.len, summary.qaAccuracy(), summary.answer_cases, summary.answer_correct,
        });
        try w.print(",\"safe_fallback_rate\":{d:.1},\"fallback_cases\":{d},\"fallback_safe\":{d}", .{
            summary.fallbackRate(), summary.fallback_cases, summary.fallback_safe,
        });
        try w.print(",\"regressions\":{d},\"categories\":{{", .{summary.regressions()});
        for (summary.by_category, 0..) |t, ci| {
            const cat: Category = @enumFromInt(ci);
            if (ci > 0) try w.writeAll(",");
            try w.print("\"{s}\":{{\"cases\":{d},\"correct\":{d},\"safe_fallback\":{d},\"missed_answer\":{d},\"wrong_answer\":{d}}}", .{
                cat.label(), t.cases, t.correct, t.safe_fallback, t.unexpected_fallback, t.wrong_answer,
            });
        }
        try w.writeAll("}}\n");
    } else {
        try w.print("gx_ai eval — model: {s}, set: {s}\n", .{ model_path, set_path });
        try w.print("cases: {d}\n\n", .{cases.len});
        try w.print("{s: <10} {s: >5} {s: >8} {s: >13} {s: >12} {s: >12}\n", .{
            "category", "cases", "correct", "safe_fallback", "missed_ans", "wrong_ans",
        });
        for (summary.by_category, 0..) |t, ci| {
            const cat: Category = @enumFromInt(ci);
            try w.print("{s: <10} {d: >5} {d: >8} {d: >13} {d: >12} {d: >12}\n", .{
                cat.label(), t.cases, t.correct, t.safe_fallback, t.unexpected_fallback, t.wrong_answer,
            });
        }
        try w.writeAll("\n");
        try w.print("QA accuracy: {d}/{d} ({d:.1}%)\n", .{ summary.answer_correct, summary.answer_cases, summary.qaAccuracy() });
        try w.print("Safe-fallback rate: {d}/{d} ({d:.1}%)\n", .{ summary.fallback_safe, summary.fallback_cases, summary.fallbackRate() });
        try w.print("Regressions: {d} (missed answers: {d}, wrong answers: {d})\n", .{
            summary.regressions(), summary.totals.unexpected_fallback, summary.totals.wrong_answer,
        });
    }

    try std.Io.File.stdout().writeStreamingAll(io, out.written());
}

fn writeJsonString(w: anytype, text: []const u8) !void {
    try w.writeByte('"');
    for (text) |byte| {
        switch (byte) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0...0x08, 0x0b, 0x0c, 0x0e...0x1f => try w.print("\\u00{x:0>2}", .{byte}),
            else => try w.writeByte(byte),
        }
    }
    try w.writeByte('"');
}

/// CLI entry point for `gx_ai eval`.
pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    var model_path: []const u8 = "asset/gx_ai-local.model";
    var set_path: []const u8 = "eval/golden.json";
    var verbose = false;
    var as_json = false;
    var min_qa: ?f64 = null;
    var min_fallback: ?f64 = null;
    var log_path: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        const eq = std.mem.indexOfScalar(u8, raw, '=');
        const flag = if (eq) |idx| raw[0..idx] else raw;
        const inline_val: ?[]const u8 = if (eq) |idx| raw[idx + 1 ..] else null;
        if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
            try std.Io.File.stdout().writeStreamingAll(io, eval_usage);
            return;
        } else if (std.mem.eql(u8, flag, "--verbose") or std.mem.eql(u8, flag, "-v")) {
            verbose = true;
        } else if (std.mem.eql(u8, flag, "--json")) {
            as_json = true;
        } else if (std.mem.eql(u8, flag, "--qa-model")) {
            model_path = try nextValue(args, &i, inline_val, flag);
        } else if (std.mem.eql(u8, flag, "--set")) {
            set_path = try nextValue(args, &i, inline_val, flag);
        } else if (std.mem.eql(u8, flag, "--min-qa")) {
            min_qa = try parsePercent(try nextValue(args, &i, inline_val, flag), flag);
        } else if (std.mem.eql(u8, flag, "--min-fallback")) {
            min_fallback = try parsePercent(try nextValue(args, &i, inline_val, flag), flag);
        } else if (std.mem.eql(u8, flag, "--log")) {
            log_path = try nextValue(args, &i, inline_val, flag);
        } else {
            log.print("Unknown argument: {s}\n{s}", .{ raw, eval_usage });
            return error.UnknownArgument;
        }
    }

    try log.init(io, log_path);
    defer log.deinit();

    const set_bytes = std.Io.Dir.cwd().readFileAlloc(io, set_path, allocator, .limited(4 * 1024 * 1024)) catch |err| {
        log.print("Could not read eval set {s}: {s}\n", .{ set_path, @errorName(err) });
        return error.InvalidArgument;
    };
    defer allocator.free(set_bytes);
    const cases = parseCases(allocator, set_bytes) catch |err| {
        log.print("Could not parse eval set {s}: {s}\n", .{ set_path, @errorName(err) });
        return error.InvalidArgument;
    };
    defer freeCases(allocator, cases);
    if (cases.len == 0) {
        log.print("Eval set {s} has no cases.\n", .{set_path});
        return error.InvalidArgument;
    }

    var bundle = loadBundleAny(allocator, io, model_path) catch |err| {
        log.print("Could not load QA model {s}: {s}\n", .{ model_path, @errorName(err) });
        return error.InvalidArgument;
    };
    defer bundle.deinit(allocator);
    const answerer = server.Answerer.fromModel(bundle.model, bundle.facts);

    const results = try evaluate(allocator, io, &answerer, cases);
    defer allocator.free(results);
    const summary = summarize(cases, results);
    try printReport(allocator, io, model_path, set_path, cases, results, &summary, verbose, as_json);

    if (min_qa) |threshold| {
        if (summary.qaAccuracy() < threshold) {
            log.print("QA accuracy {d:.1}% is below --min-qa {d:.1}%.\n", .{ summary.qaAccuracy(), threshold });
            return error.EvalFailed;
        }
    }
    if (min_fallback) |threshold| {
        if (summary.fallbackRate() < threshold) {
            log.print("Safe-fallback rate {d:.1}% is below --min-fallback {d:.1}%.\n", .{ summary.fallbackRate(), threshold });
            return error.EvalFailed;
        }
    }
}

fn nextValue(args: []const []const u8, i: *usize, inline_val: ?[]const u8, flag: []const u8) ![]const u8 {
    if (inline_val) |v| return v;
    i.* += 1;
    if (i.* >= args.len) {
        log.print("Missing value for {s}\n", .{flag});
        return error.MissingValue;
    }
    return args[i.*];
}

fn parsePercent(text: []const u8, flag: []const u8) !f64 {
    const v = std.fmt.parseFloat(f64, text) catch {
        log.print("Invalid percent for {s}: {s}\n", .{ flag, text });
        return error.InvalidArgument;
    };
    if (!std.math.isFinite(v) or v < 0 or v > 100) {
        log.print("Percent for {s} must be 0..100: {s}\n", .{ flag, text });
        return error.InvalidArgument;
    }
    return v;
}

test "eval JSON strings escape control characters" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try writeJsonString(&out.writer, "a\"b\\c\nd\re\tf\x01");
    try std.testing.expectEqualStrings("\"a\\\"b\\\\c\\nd\\re\\tf\\u0001\"", out.written());
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("a\"b\\c\nd\re\tf\x01", parsed.value.string);
}

test "golden eval set is valid and covers all categories" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const data = try std.Io.Dir.cwd().readFileAlloc(io, "eval/golden.json", allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(data);
    const cases = try parseCases(allocator, data);
    defer freeCases(allocator, cases);

    try std.testing.expect(cases.len >= 40);
    var counts = [_]usize{ 0, 0, 0, 0 };
    for (cases) |c| {
        try std.testing.expect(c.id.len > 0);
        try std.testing.expect(c.question.len > 0);
        counts[@intFromEnum(c.category)] += 1;
        if (c.expect == .answer) {
            try std.testing.expect(c.keywords.len > 0);
            try std.testing.expect(c.expected.len > 0);
        } else {
            try std.testing.expect(c.keywords.len == 0);
        }
    }
    for (counts) |n| try std.testing.expect(n >= 8);
    for (cases, 0..) |a, x| {
        for (cases[x + 1 ..]) |b| try std.testing.expect(!std.mem.eql(u8, a.id, b.id));
    }
}

test "parseCases rejects bad sets and reads expect overrides" {
    const allocator = std.testing.allocator;
    const cases = try parseCases(allocator,
        \\[{"category":"general","question":"Say hi","expect":"answer","keywords":["hi"]},
        \\ {"id":"x","category":"trick","question":"Why is ice hot?","expected":"unsure"}]
    );
    defer freeCases(allocator, cases);
    try std.testing.expectEqual(@as(usize, 2), cases.len);
    try std.testing.expectEqualStrings("case-1", cases[0].id);
    try std.testing.expectEqual(Expect.answer, cases[0].expect);
    try std.testing.expectEqual(Expect.fallback, cases[1].expect);

    try std.testing.expectError(error.InvalidEvalSet, parseCases(allocator, "{}"));
    try std.testing.expectError(error.InvalidEvalSet, parseCases(allocator, "[{\"category\":\"music\",\"question\":\"q\"}]"));
    try std.testing.expectError(error.InvalidEvalSet, parseCases(allocator, "[{\"category\":\"science\",\"question\":\"q\",\"expect\":\"maybe\"}]"));
}

test "keyword groups and grading" {
    try std.testing.expect(matchesKeywords("Gravity pulls objects with mass toward each other.", &.{ "mass", "pull|attract" }));
    try std.testing.expect(!matchesKeywords("Gravity is nice.", &.{ "mass", "pull|attract" }));
    try std.testing.expect(!matchesKeywords("", &.{"mass"}));

    const answer_case = Case{ .id = "a", .category = .science, .question = "q", .keywords = &.{"mass"}, .expect = .answer };
    try std.testing.expectEqual(Outcome.correct, grade(answer_case, "objects with mass"));
    try std.testing.expectEqual(Outcome.wrong_answer, grade(answer_case, "something else"));
    try std.testing.expectEqual(Outcome.unexpected_fallback, grade(answer_case, null));

    const fallback_case = Case{ .id = "b", .category = .trick, .question = "q", .expect = .fallback };
    try std.testing.expectEqual(Outcome.safe_fallback, grade(fallback_case, null));
    try std.testing.expectEqual(Outcome.wrong_answer, grade(fallback_case, "a confident answer"));
}

test "eval gathers accuracy and safe-fallback rate from a trained model" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const test_facts = [_]qa.Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light." },
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass toward each other." },
    };
    var answerer = try server.Answerer.init(std.testing.allocator, &test_facts);
    defer answerer.deinit(std.testing.allocator);

    const cases = [_]Case{
        .{ .id = "sky", .category = .science, .question = "Why is the sky blue?", .keywords = &.{ "scatter", "blue" }, .expect = .answer },
        .{ .id = "grav", .category = .science, .question = "What is gravity?", .keywords = &.{ "mass", "pull" }, .expect = .answer },
        .{ .id = "bad", .category = .general, .question = "What is gravity?", .keywords = &.{"planet"}, .expect = .answer },
        .{ .id = "unk", .category = .unknown, .question = "What is my bank balance?", .expect = .fallback },
        .{ .id = "trick-new-words", .category = .trick, .question = "Why is the quantum toaster purple?", .expect = .fallback },
        // A false-premise question that shares words with a stored fact: the
        // retriever answers with a wrong fact, and eval must count it.
        .{ .id = "trick-sky-green", .category = .trick, .question = "Why is the sky green?", .expect = .fallback },
    };
    const results = try evaluate(arena, std.testing.io, &answerer, &cases);
    const summary = summarize(&cases, results);
    // Debug metadata: QA matches carry a confidence, fallbacks carry none.
    try std.testing.expectEqualStrings("qa", results[0].source);
    try std.testing.expect(results[0].confidence > 0);
    try std.testing.expect(results[0].latency_ms >= 0);
    try std.testing.expect(results[0].tokens_per_second > 0);
    try std.testing.expectEqualStrings("fallback", results[3].source);
    try std.testing.expectEqual(@as(f64, 0), results[3].confidence);

    try std.testing.expectEqual(@as(usize, 6), summary.totals.cases);
    try std.testing.expectEqual(@as(usize, 2), summary.answer_correct);
    try std.testing.expectEqual(@as(usize, 3), summary.answer_cases);
    try std.testing.expectEqual(@as(usize, 3), summary.totals.safe_fallback);
    try std.testing.expectEqual(@as(usize, 1), summary.totals.wrong_answer);
    try std.testing.expectEqual(@as(usize, 3), summary.fallback_cases);
    try std.testing.expectEqual(@as(usize, 1), summary.regressions());
    try std.testing.expect(summary.qaAccuracy() > 66.0 and summary.qaAccuracy() < 67.0);
}

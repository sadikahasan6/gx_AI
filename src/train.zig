//! Trainer for the local QA model.
//! Reads training data from JSON, JSONL, TXT or CSV files and saves a separate .model file.

const std = @import("std");
const log = @import("log.zig");
const qa = @import("qa.zig");
const default_facts = @import("facts.zig").facts;

pub const default_model_path = "asset/gx_ai-local.model";
pub const default_data_dir = "data";

var g_min_accuracy: ?f64 = null;

pub fn run(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;

    var out_path: []const u8 = default_model_path;
    var data_path: ?[]const u8 = null;
    var base_path: ?[]const u8 = null;
    var log_path: ?[]const u8 = null;
    g_min_accuracy = null;
    var min_accuracy: ?f64 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        const eq = std.mem.indexOfScalar(u8, raw, '=');
        const arg = if (eq) |idx| raw[0..idx] else raw;
        const inline_val: ?[]const u8 = if (eq) |idx| raw[idx + 1 ..] else null;
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsageStdout(io);
            return;
        } else if (std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "-o")) {
            out_path = inline_val orelse blk: {
                i += 1;
                if (i >= args.len) return argError("Missing value for --out");
                break :blk args[i];
            };
        } else if (std.mem.eql(u8, arg, "--data") or std.mem.eql(u8, arg, "-d")) {
            data_path = inline_val orelse blk: {
                i += 1;
                if (i >= args.len) return argError("Missing value for --data");
                break :blk args[i];
            };
        } else if (std.mem.eql(u8, arg, "--base")) {
            base_path = inline_val orelse blk: {
                i += 1;
                if (i >= args.len) return argError("Missing value for --base");
                break :blk args[i];
            };
        } else if (std.mem.eql(u8, arg, "--min-accuracy")) {
            const v = inline_val orelse blk: {
                i += 1;
                if (i >= args.len) return argError("Missing value for --min-accuracy");
                break :blk args[i];
            };
            min_accuracy = std.fmt.parseFloat(f64, v) catch return argError("Invalid --min-accuracy value");
            g_min_accuracy = min_accuracy;
        } else if (std.mem.eql(u8, arg, "--log")) {
            log_path = inline_val orelse blk: {
                i += 1;
                if (i >= args.len) return argError("Missing value for --log");
                break :blk args[i];
            };
        } else {
            log.print("Unknown argument: {s}\n", .{raw});
            printUsage();
            return error.UnknownArgument;
        }
    }

    try log.init(io, log_path);
    defer log.deinit();

    var facts = std.ArrayList(qa.Fact).empty;
    defer {
        for (facts.items) |f| freeFact(allocator, f);
        facts.deinit(allocator);
    }

    if (base_path) |bp| {
        try loadBaseFacts(allocator, io, bp, &facts);
    }

    if (data_path) |p| {
        try loadPath(allocator, io, p, &facts);
    } else {
        // default: use ./data if present, else built-in facts (only when no base)
        std.Io.Dir.cwd().access(io, default_data_dir, .{}) catch {
            if (facts.items.len > 0) {
                log.print("No --data given and no ./{s} dir found; using {d} base fact(s).\n", .{ default_data_dir, facts.items.len });
            } else {
                log.print("No --data given and no ./{s} dir found; using built-in facts ({d}).\n", .{ default_data_dir, default_facts.len });
                for (default_facts) |f| _ = try addFactWithMeta(allocator, &facts, f.q, f.a, f.title, f.context);
            }
            try dedupeFacts(allocator, &facts);
            try trainAndSave(allocator, io, facts.items, out_path, base_path, data_path);
            return;
        };
        try loadPath(allocator, io, default_data_dir, &facts);
    }

    if (facts.items.len == 0) {
        log.print("No training facts found. Add data files to {s}/ or pass --data.\n", .{data_path orelse default_data_dir});
        return error.NoFacts;
    }

    try dedupeFacts(allocator, &facts);
    if (facts.items.len == 0) {
        log.print("No training facts left after deduplication.\n", .{});
        return error.NoFacts;
    }

    log.print("Loaded {d} facts total (source: {s}{s}{s}).\n", .{
        facts.items.len,
        if (base_path) |bp| bp else "",
        if (base_path != null and data_path != null) " + " else "",
        data_path orelse if (base_path == null) default_data_dir else "",
    });
    try trainAndSave(allocator, io, facts.items, out_path, base_path, data_path);
}

fn trainAndSave(allocator: std.mem.Allocator, io: std.Io, facts: []const qa.Fact, out_path: []const u8, base_path: ?[]const u8, data_path: ?[]const u8) !void {
    log.print("Training local model on {d} facts...\n", .{facts.len});
    var model = try qa.Model.init(allocator, facts.len);
    defer {
        allocator.free(model.weights);
        allocator.free(model.bias);
    }
    try model.train(allocator, facts);

    var correct: usize = 0;
    for (facts, 0..) |fact, class| {
        const result = try model.predict(allocator, fact.q);
        if (result.class == class and result.confidence >= qa.min_confidence) correct += 1;
    }

    // ensure parent dir exists when possible
    if (std.fs.path.dirname(out_path)) |dir| {
        std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    }

    const accuracy_pct = @as(f64, @floatFromInt(correct)) * 100.0 / @as(f64, @floatFromInt(@max(facts.len, 1)));
    if (g_min_accuracy) |min_pct| {
        if (accuracy_pct < min_pct) {
            log.print("Training accuracy: {d}/{d} ({d:.1}%). Below --min-accuracy {d:.1}%; not saving model.\n", .{ correct, facts.len, accuracy_pct, min_pct });
            return error.EvalFailed;
        }
    }

    qa.saveBundle(&model, io, out_path, facts) catch |err| {
        log.print("Could not save model to '{s}': {s}\n", .{ out_path, @errorName(err) });
        return err;
    };
    log.print("Training accuracy: {d}/{d} ({d:.1}%). Saved model to {s}\n", .{ correct, facts.len, accuracy_pct, out_path });
    writeManifest(io, allocator, out_path, facts.len, base_path, data_path) catch |err| {
        log.print("Warning: could not write manifest for '{s}': {s}\n", .{ out_path, @errorName(err) });
    };
}

fn hashPath(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    try hashPathInto(io, allocator, path, &hasher);
    const digest = hasher.finalResult();
    const hex = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = hex[b >> 4];
        out[i * 2 + 1] = hex[b & 0x0f];
    }
    return out;
}

fn hashPathInto(io: std.Io, allocator: std.mem.Allocator, path: []const u8, hasher: *std.crypto.hash.sha2.Sha256) !void {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch {
        const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(32 * 1024 * 1024)) catch {
            hasher.update(path);
            return;
        };
        defer allocator.free(data);
        hasher.update(path);
        hasher.update("\x00");
        hasher.update(data);
        hasher.update("\x00");
        return;
    };
    defer dir.close(io);

    var names = std.ArrayList([]u8).empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        const name_copy = try allocator.dupe(u8, entry.name);
        errdefer allocator.free(name_copy);
        try names.append(allocator, name_copy);
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);
    for (names.items) |name| {
        const full = try std.fs.path.join(allocator, &.{ path, name });
        defer allocator.free(full);
        try hashPathInto(io, allocator, full, hasher);
    }
}

fn writeManifest(io: std.Io, allocator: std.mem.Allocator, out_path: []const u8, fact_count: usize, base_path: ?[]const u8, data_path: ?[]const u8) !void {
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const manifest_path = try std.fmt.bufPrint(&path_buf, "{s}.manifest.json", .{out_path});

    var data_hash: ?[64]u8 = null;
    if (data_path) |dp| {
        data_hash = hashPath(io, allocator, dp) catch null;
    }

    var out: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\n");
    try w.writeAll("  \"version\": 1,\n");
    try w.print("  \"fact_count\": {d},\n", .{fact_count});
    try w.writeAll("  \"base\": ");
    if (base_path) |bp| { try writeJsonString(w, bp); } else { try w.writeAll("null"); }
    try w.writeAll(",\n  \"data\": ");
    if (data_path) |dp| { try writeJsonString(w, dp); } else { try w.writeAll("null"); }
    try w.writeAll(",\n  \"data_sha256\": ");
    if (data_hash) |h| { try w.writeByte('"'); try w.writeAll(&h); try w.writeByte('"'); } else { try w.writeAll("null"); }
    try w.writeAll(",\n  \"model\": ");
    try writeJsonString(w, out_path);
    try w.writeAll("\n}\n");

    var tmp_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const tmp_path = try std.fmt.bufPrint(&tmp_buf, "{s}.saving", .{manifest_path});
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    {
        var file = try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
        defer file.close(io);
        try file.writeStreamingAll(io, out.written());
    }
    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), manifest_path, io);
    log.print("Wrote manifest to {s}\n", .{manifest_path});
}

fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| switch (c) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (c < 0x20) try w.print("\\u00{x:0>2}", .{c}) else try w.writeByte(c),
    };
    try w.writeByte('"');
}

const Stats = struct {
    files: usize = 0,
    added: usize = 0,
    skipped: usize = 0,
};

const Format = enum { json, jsonl, txt, csv };

fn formatOf(path: []const u8) ?Format {
    const ext = std.fs.path.extension(path);
    if (std.mem.eql(u8, ext, ".json")) return .json;
    if (std.mem.eql(u8, ext, ".jsonl") or std.mem.eql(u8, ext, ".ndjson")) return .jsonl;
    if (std.mem.eql(u8, ext, ".txt")) return .txt;
    if (std.mem.eql(u8, ext, ".csv")) return .csv;
    return null;
}

fn loadBaseFacts(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact)) !void {
    var bundle = qa.loadBundle(allocator, io, path) catch |err| {
        log.print("Could not load base model '{s}': {s}\n", .{ path, @errorName(err) });
        return err;
    };
    defer bundle.deinit(allocator);
    var added: usize = 0;
    for (bundle.facts) |f| {
        if (try addFactWithMeta(allocator, facts, f.q, f.a, f.title, f.context)) added += 1;
    }
    log.print("Loaded {d} base fact(s) from {s}.\n", .{ added, path });
}

pub fn loadPath(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact)) !void {
    var stats = Stats{};
    try loadPathStats(allocator, io, path, facts, &stats);
    log.print("Parsed {d} facts from {d} file(s) ({d} skipped).\n", .{ stats.added, stats.files, stats.skipped });
}

fn loadPathStats(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact), stats: *Stats) !void {
    // Try as directory first.
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch {
        // Not a dir: treat as file.
        try loadFile(allocator, io, path, facts, stats);
        return;
    };
    defer dir.close(io);

    var names = std.ArrayList([]u8).empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (formatOf(entry.name) == null) continue;
        const name_copy = try allocator.dupe(u8, entry.name);
        errdefer allocator.free(name_copy);
        try names.append(allocator, name_copy);
    }

    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    for (names.items) |name| {
        const full = try std.fs.path.join(allocator, &.{ path, name });
        defer allocator.free(full);
        try loadFile(allocator, io, full, facts, stats);
    }
}

fn loadFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact), stats: *Stats) !void {
    const format = formatOf(path) orelse {
        log.print("Skipping unsupported file: {s} (use .json, .jsonl, .txt or .csv)\n", .{path});
        stats.skipped += 1;
        return;
    };
    stats.files += 1;
    switch (format) {
        .json => try loadJsonFile(allocator, io, path, facts, stats),
        .jsonl => try loadJsonlFile(allocator, io, path, facts, stats),
        .txt => try loadTxtFile(allocator, io, path, facts, stats),
        .csv => try loadCsvFile(allocator, io, path, facts, stats),
    }
}

fn readData(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(8 * 1024 * 1024)) catch |err| {
        log.print("Could not read {s}: {s}\n", .{ path, @errorName(err) });
        return err;
    };
}

fn stripUtf8Bom(data: []const u8) []const u8 {
    if (data.len >= 3 and data[0] == 0xEF and data[1] == 0xBB and data[2] == 0xBF) return data[3..];
    return data;
}

fn addFact(allocator: std.mem.Allocator, facts: *std.ArrayList(qa.Fact), q: []const u8, a: []const u8) !bool {
    return addFactWithMeta(allocator, facts, q, a, "", "");
}

fn freeFact(allocator: std.mem.Allocator, f: qa.Fact) void {
    allocator.free(@constCast(f.q));
    allocator.free(@constCast(f.a));
    if (f.title.len > 0) allocator.free(@constCast(f.title));
    if (f.context.len > 0) allocator.free(@constCast(f.context));
}

fn addFactWithMeta(allocator: std.mem.Allocator, facts: *std.ArrayList(qa.Fact), q: []const u8, a: []const u8, title: []const u8, context: []const u8) !bool {
    const tq = std.mem.trim(u8, q, " \t\r\n");
    const ta = std.mem.trim(u8, a, " \t\r\n");
    if (tq.len == 0 or ta.len == 0) return false;
    const tt = std.mem.trim(u8, title, " \t\r\n");
    const tc = std.mem.trim(u8, context, " \t\r\n");
    const q_copy = try allocator.dupe(u8, tq);
    errdefer allocator.free(q_copy);
    const a_copy = try allocator.dupe(u8, ta);
    errdefer allocator.free(a_copy);
    const title_copy: []const u8 = if (tt.len > 0) try allocator.dupe(u8, tt) else "";
    errdefer if (title_copy.len > 0) allocator.free(@constCast(title_copy));
    const context_copy: []const u8 = if (tc.len > 0) try allocator.dupe(u8, tc) else "";
    errdefer if (context_copy.len > 0) allocator.free(@constCast(context_copy));
    try facts.append(allocator, .{ .q = q_copy, .a = a_copy, .title = title_copy, .context = context_copy });
    return true;
}

fn loadJsonFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact), stats: *Stats) !void {
    const raw_data = try readData(allocator, io, path);
    defer allocator.free(raw_data);
    const data = stripUtf8Bom(raw_data);

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch |err| {
        log.print("{s}: invalid JSON: {s}\n", .{ path, @errorName(err) });
        stats.skipped += 1;
        return;
    };
    defer parsed.deinit();

    switch (parsed.value) {
        .array => |arr| {
            for (arr.items, 0..) |item, idx| {
                if (try addFactFromValue(allocator, item, facts)) {
                    stats.added += 1;
                } else {
                    log.print("{s}: entry {d}: skipped (expected {{\"q\": \"...\", \"a\": \"...\"}})\n", .{ path, idx });
                    stats.skipped += 1;
                }
            }
        },
        .object => {
            // allow {"facts":[...]}
            if (parsed.value.object.get("facts")) |v| {
                if (v == .array) {
                    for (v.array.items, 0..) |item, idx| {
                        if (try addFactFromValue(allocator, item, facts)) {
                            stats.added += 1;
                        } else {
                            log.print("{s}: facts[{d}]: skipped (expected {{\"q\": \"...\", \"a\": \"...\"}})\n", .{ path, idx });
                            stats.skipped += 1;
                        }
                    }
                    return;
                }
            }
            log.print("{s}: expected a JSON array or {{\"facts\": [...]}}\n", .{path});
            stats.skipped += 1;
        },
        else => {
            log.print("{s}: expected a JSON array or {{\"facts\": [...]}}\n", .{path});
            stats.skipped += 1;
        },
    }
}

fn loadJsonlFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact), stats: *Stats) !void {
    const raw_data = try readData(allocator, io, path);
    defer allocator.free(raw_data);
    const data = stripUtf8Bom(raw_data);

    var lines = std.mem.splitScalar(u8, data, '\n');
    var line_no: usize = 0;
    while (lines.next()) |raw| {
        line_no += 1;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch {
            log.print("{s}:{d}: invalid JSON, skipped\n", .{ path, line_no });
            stats.skipped += 1;
            continue;
        };
        defer parsed.deinit();
        if (try addFactFromValue(allocator, parsed.value, facts)) {
            stats.added += 1;
        } else {
            log.print("{s}:{d}: skipped (expected {{\"q\": \"...\", \"a\": \"...\"}})\n", .{ path, line_no });
            stats.skipped += 1;
        }
    }
}

fn loadTxtFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact), stats: *Stats) !void {
    const raw_data = try readData(allocator, io, path);
    defer allocator.free(raw_data);
    const data = stripUtf8Bom(raw_data);

    var question: ?[]const u8 = null;
    var q_line: usize = 0;
    var answer: std.ArrayList(u8) = .empty;
    defer answer.deinit(allocator);

    var lines = std.mem.splitScalar(u8, data, '\n');
    var line_no: usize = 0;
    while (lines.next()) |raw| {
        line_no += 1;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) {
            if (question != null) {
                if (try addFact(allocator, facts, question.?, answer.items)) {
                    stats.added += 1;
                } else {
                    log.print("{s}:{d}: question without answer, skipped\n", .{ path, q_line });
                    stats.skipped += 1;
                }
                question = null;
                answer.clearRetainingCapacity();
            }
            continue;
        }
        if (std.ascii.startsWithIgnoreCase(line, "Q:")) {
            if (question != null) {
                if (try addFact(allocator, facts, question.?, answer.items)) {
                    stats.added += 1;
                } else {
                    log.print("{s}:{d}: question without answer, skipped\n", .{ path, q_line });
                    stats.skipped += 1;
                }
                answer.clearRetainingCapacity();
            }
            question = std.mem.trim(u8, line[2..], " \t");
            q_line = line_no;
        } else if (std.ascii.startsWithIgnoreCase(line, "A:")) {
            if (question == null) {
                log.print("{s}:{d}: answer without question, skipped\n", .{ path, line_no });
                stats.skipped += 1;
                continue;
            }
            if (answer.items.len > 0) try answer.append(allocator, ' ');
            try answer.appendSlice(allocator, std.mem.trim(u8, line[2..], " \t"));
        } else if (std.mem.indexOf(u8, line, "=>")) |sep| {
            // Close any open Q/A block before adding a standalone inline fact.
            if (question != null) {
                if (try addFact(allocator, facts, question.?, answer.items)) {
                    stats.added += 1;
                } else {
                    log.print("{s}:{d}: question without answer, skipped\n", .{ path, q_line });
                    stats.skipped += 1;
                }
                question = null;
                answer.clearRetainingCapacity();
            }
            // one-line "question => answer"
            if (try addFact(allocator, facts, line[0..sep], line[sep + 2 ..])) {
                stats.added += 1;
            } else {
                log.print("{s}:{d}: skipped (empty question or answer)\n", .{ path, line_no });
                stats.skipped += 1;
            }
        } else if (question != null) {
            // continuation of a multi-line answer
            if (answer.items.len > 0) try answer.append(allocator, ' ');
            try answer.appendSlice(allocator, line);
        } else {
            log.print("{s}:{d}: skipped (expected \"Q: ...\" / \"A: ...\" or \"question => answer\")\n", .{ path, line_no });
            stats.skipped += 1;
        }
    }
    if (question != null) {
        if (try addFact(allocator, facts, question.?, answer.items)) {
            stats.added += 1;
        } else {
            log.print("{s}:{d}: question without answer, skipped\n", .{ path, q_line });
            stats.skipped += 1;
        }
    }
}

fn loadCsvFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, facts: *std.ArrayList(qa.Fact), stats: *Stats) !void {
    const raw_data = try readData(allocator, io, path);
    defer allocator.free(raw_data);
    const data = stripUtf8Bom(raw_data);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const tmp = arena_state.allocator();

    var pos: usize = 0;
    var line_no: usize = 1;
    var saw_header = false;
    while (pos < data.len) {
        // Skip blank lines (only spaces, tabs, and line breaks).
        var q = pos;
        while (q < data.len and (data[q] == ' ' or data[q] == '\t' or data[q] == '\r')) : (q += 1) {}
        if (q < data.len and data[q] == '\n') {
            pos = q + 1;
            line_no += 1;
            continue;
        }
        if (q >= data.len) break;

        _ = arena_state.reset(.retain_capacity);
        var fields: std.ArrayList([]const u8) = .empty;
        var extra_lines: usize = 0;
        parseCsvRecord(tmp, data, &pos, &fields, &extra_lines) catch {
            log.print("{s}:{d}: invalid CSV, skipped\n", .{ path, line_no });
            stats.skipped += 1;
            // Move to the start of the next line.
            while (pos < data.len and data[pos] != '\n') pos += 1;
            if (pos < data.len) {
                pos += 1;
                line_no += 1;
            }
            continue;
        };
        if (fields.items.len < 2) {
            log.print("{s}:{d}: expected at least 2 columns (question, answer), skipped\n", .{ path, line_no });
            stats.skipped += 1;
            line_no += extra_lines + 1;
            continue;
        }
        if (!saw_header) {
            saw_header = true;
            const f0 = fields.items[0];
            if (std.ascii.eqlIgnoreCase(f0, "q") or std.ascii.eqlIgnoreCase(f0, "question")) {
                line_no += extra_lines + 1;
                continue;
            }
        }
        if (try addFact(allocator, facts, fields.items[0], fields.items[1])) {
            stats.added += 1;
        } else {
            log.print("{s}:{d}: skipped (empty question or answer)\n", .{ path, line_no });
            stats.skipped += 1;
        }
        line_no += extra_lines + 1;
    }
}

/// Parse one CSV record starting at `pos`. Quoted fields can hold commas,
/// doubled quotes, and line breaks. An unclosed quote or junk after a closing
/// quote returns error.InvalidCsv. On success `pos` moves past the record.
fn parseCsvRecord(
    allocator: std.mem.Allocator,
    data: []const u8,
    pos: *usize,
    fields: *std.ArrayList([]const u8),
    extra_lines: *usize,
) !void {
    var p = pos.*;
    extra_lines.* = 0;
    while (true) {
        while (p < data.len and (data[p] == ' ' or data[p] == '\t')) : (p += 1) {}
        if (p < data.len and data[p] == '"') {
            p += 1;
            var buf: std.ArrayList(u8) = .empty;
            var closed = false;
            while (p < data.len) {
                const c = data[p];
                if (c == '"') {
                    if (p + 1 < data.len and data[p + 1] == '"') {
                        try buf.append(allocator, '"');
                        p += 2;
                    } else {
                        p += 1;
                        closed = true;
                        break;
                    }
                } else {
                    if (c == '\n') extra_lines.* += 1;
                    try buf.append(allocator, c);
                    p += 1;
                }
            }
            if (!closed) {
                pos.* = p;
                return error.InvalidCsv;
            }
            while (p < data.len and (data[p] == ' ' or data[p] == '\t')) : (p += 1) {}
            try fields.append(allocator, buf.items);
            if (p >= data.len) break;
            if (data[p] == ',') {
                p += 1;
                continue;
            }
            if (data[p] == '\r') {
                p += 1;
                if (p < data.len and data[p] == '\n') p += 1;
                break;
            }
            if (data[p] == '\n') {
                p += 1;
                break;
            }
            pos.* = p;
            return error.InvalidCsv;
        } else {
            const start = p;
            while (p < data.len and data[p] != ',' and data[p] != '\n' and data[p] != '\r') : (p += 1) {}
            try fields.append(allocator, std.mem.trim(u8, data[start..p], " \t"));
            if (p >= data.len) break;
            if (data[p] == ',') {
                p += 1;
                continue;
            }
            if (data[p] == '\r') {
                p += 1;
                if (p < data.len and data[p] == '\n') p += 1;
                break;
            }
            if (data[p] == '\n') {
                p += 1;
                break;
            }
        }
    }
    pos.* = p;
}

fn addFactFromValue(allocator: std.mem.Allocator, item: std.json.Value, facts: *std.ArrayList(qa.Fact)) !bool {
    if (item != .object) return false;
    const obj = item.object;
    const q = getString(obj, "q") orelse getString(obj, "question") orelse return false;
    const a = getString(obj, "a") orelse getString(obj, "answer") orelse return false;
    const title = getString(obj, "ttl") orelse getString(obj, "title") orelse "";
    const context = getString(obj, "ctx") orelse getString(obj, "context") orelse "";
    return addFactWithMeta(allocator, facts, q, a, title, context);
}

fn getString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

const SeenEntry = struct { a: []const u8, out_index: usize };

fn dedupeFacts(allocator: std.mem.Allocator, facts: *std.ArrayList(qa.Fact)) !void {
    var seen = std.StringHashMap(SeenEntry).init(allocator);
    defer seen.deinit();

    var out: usize = 0;
    var duplicates: usize = 0;
    var conflicts: usize = 0;
    for (facts.items) |f| {
        const gop = try seen.getOrPut(f.q);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{ .a = f.a, .out_index = out };
            facts.items[out] = f;
            out += 1;
        } else if (std.mem.eql(u8, gop.value_ptr.a, f.a)) {
            duplicates += 1;
            freeFact(allocator, f);
        } else {
            conflicts += 1;
            log.print("Warning: conflicting answers for \"{s}\" (kept newer answer).\n", .{f.q});
            // Replace the earlier fact with the newer one.
            const prev = facts.items[gop.value_ptr.out_index];
            freeFact(allocator, prev);
            facts.items[gop.value_ptr.out_index] = f;
            gop.value_ptr.a = f.a;
        }
    }
    facts.shrinkRetainingCapacity(out);
    if (duplicates > 0 or conflicts > 0) {
        log.print("Deduplicated: {d} duplicate(s) removed, {d} conflict(s) resolved (newer kept).\n", .{ duplicates, conflicts });
    }
}

fn argError(msg: []const u8) error{InvalidArgument} {
    log.print("{s}\n", .{msg});
    return error.InvalidArgument;
}

fn printUsageStdout(io: std.Io) void {
    std.Io.File.stdout().writeStreamingAll(io,
        \\Usage:
        \\  gx_ai train-qa [--data <file-or-dir>] [--base <model.model>] [--out <model.model>] [--log <path>]
        \\
        \\Options:
        \\  --data, -d <path>   Data file or directory (default: ./data, fallback: built-in facts)
        \\  --base <path>      Existing QA model bundle to merge as base facts (incremental)
        \\  --out, -o <path>    Output model file (default: asset/gx_ai-local.model)
        \\  --min-accuracy <n>  Fail without saving if training accuracy is below n percent
        \\  --log <path>        Write terminal log lines to this file
        \\  --help, -h          Show this help
        \\
        \\Supported formats:
        \\  .json    [{"q": "Question", "a": "Answer", "ttl": "...", "ctx": "..."}] or {"facts": [...]}
        \\  .jsonl   one {"q": "...", "a": "..."} per line (ttl/ctx optional)
        \\  .txt     "Q: question" / "A: answer" blocks, or "question => answer" lines
        \\  .csv     question,answer (header optional; quoted fields supported)
        \\
    ) catch {};
}

fn printUsage() void {
    log.print(
        \\Usage:
        \\  gx_ai train-qa [--data <file-or-dir>] [--base <model.model>] [--out <model.model>] [--log <path>]
        \\
        \\Options:
        \\  --data <path>   Data file or directory (default: ./data, fallback: built-in facts)
        \\  --base <path>        Existing QA model bundle to merge as base facts (incremental)
        \\  --out <path>         Output model file (default: {s})
        \\  --min-accuracy <n>   Fail without saving if training accuracy is below n percent
        \\  --log <path>         Write terminal log lines to this file
        \\
        \\Supported formats:
        \\  .json    [{{"q": "Question", "a": "Answer", "ttl": "...", "ctx": "..."}}] or {{"facts": [...]}}
        \\  .jsonl   one {{"q": "...", "a": "..."}} per line (ttl/ctx optional)
        \\  .txt     "Q: question" / "A: answer" blocks, or "question => answer" lines
        \\  .csv     question,answer (header optional; quoted fields supported)
        \\
    , .{default_model_path});
}

fn testHasFact(facts: []const qa.Fact, question: []const u8, answer: []const u8) bool {
    for (facts) |f| {
        if (std.mem.eql(u8, f.q, question) and std.mem.eql(u8, f.a, answer)) return true;
    }
    return false;
}

test "parsers handle BOM and close TXT blocks before inline facts" {
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    const csv_path = try std.fs.path.join(a, &.{ dir, "bom.csv" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = csv_path, .data = "\xEF\xBB\xBFquestion,answer\nWhat is BOM?,BOM works\n" });
    var facts: std.ArrayList(qa.Fact) = .empty;
    try loadPath(a, io, csv_path, &facts);
    try std.testing.expectEqual(@as(usize, 1), facts.items.len);
    try std.testing.expect(testHasFact(facts.items, "What is BOM?", "BOM works"));

    facts.clearRetainingCapacity();
    const txt_path = try std.fs.path.join(a, &.{ dir, "inline.txt" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = txt_path, .data = "\xEF\xBB\xBFQ: First question\nA: First answer\nSecond => Second answer\n" });
    try loadPath(a, io, txt_path, &facts);
    try std.testing.expectEqual(@as(usize, 2), facts.items.len);
    try std.testing.expect(testHasFact(facts.items, "First question", "First answer"));
    try std.testing.expect(testHasFact(facts.items, "Second", "Second answer"));
}

test "parsers read JSON, JSONL, TXT, and CSV facts" {
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    // JSON array with one bad entry that must be skipped.
    const json_path = try std.fs.path.join(a, &.{ dir, "a.json" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = json_path, .data =
        \\[
        \\  {"q": "What is gravity?", "a": "A force that pulls objects.", "ttl": "Gravity", "ctx": "Gravity pulls mass."},
        \\  {"question": "What is light?", "answer": "Energy that we can see.", "title": "Light", "context": "Light is energy we can see."},
        \\  {"q": "", "a": "empty question is skipped"}
        \\]
    });
    var facts: std.ArrayList(qa.Fact) = .empty;
    try loadPath(a, io, json_path, &facts);
    try std.testing.expectEqual(@as(usize, 2), facts.items.len);
    try std.testing.expect(testHasFact(facts.items, "What is gravity?", "A force that pulls objects."));
    try std.testing.expect(testHasFact(facts.items, "What is light?", "Energy that we can see."));
    try std.testing.expectEqualStrings("Gravity", facts.items[0].title);
    try std.testing.expectEqualStrings("Gravity pulls mass.", facts.items[0].context);
    try std.testing.expectEqualStrings("Light", facts.items[1].title);
    try std.testing.expectEqualStrings("Light is energy we can see.", facts.items[1].context);

    // JSON object with a "facts" array.
    const obj_json_path = try std.fs.path.join(a, &.{ dir, "b.json" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = obj_json_path, .data =
        \\{"facts":[{"q":"Q obj","a":"A obj"}]}
    });
    facts.clearRetainingCapacity();
    try loadPath(a, io, obj_json_path, &facts);
    try std.testing.expectEqual(@as(usize, 1), facts.items.len);
    try std.testing.expect(testHasFact(facts.items, "Q obj", "A obj"));

    // JSONL with a comment line and one bad line.
    const jsonl_path = try std.fs.path.join(a, &.{ dir, "c.jsonl" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = jsonl_path, .data = "{\"q\":\"J1\",\"a\":\"A1\"}\n" ++
        "# comment\n" ++
        "not json\n" ++
        "{\"q\":\"J2\",\"a\":\"A2\"}\n" });
    facts.clearRetainingCapacity();
    try loadPath(a, io, jsonl_path, &facts);
    try std.testing.expectEqual(@as(usize, 2), facts.items.len);
    try std.testing.expect(testHasFact(facts.items, "J1", "A1"));
    try std.testing.expect(testHasFact(facts.items, "J2", "A2"));

    // TXT with blocks, a multi-line answer, and an inline "=>" fact.
    const txt_path = try std.fs.path.join(a, &.{ dir, "d.txt" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = txt_path, .data = "Q: First question\n" ++
        "A: First answer\n" ++
        "\n" ++
        "Q: Multi question\n" ++
        "A: Line one\n" ++
        "continued line\n" ++
        "\n" ++
        "Inline question => Inline answer\n" });
    facts.clearRetainingCapacity();
    try loadPath(a, io, txt_path, &facts);
    try std.testing.expectEqual(@as(usize, 3), facts.items.len);
    try std.testing.expect(testHasFact(facts.items, "First question", "First answer"));
    try std.testing.expect(testHasFact(facts.items, "Multi question", "Line one continued line"));
    try std.testing.expect(testHasFact(facts.items, "Inline question", "Inline answer"));

    // CSV with a header, quoted fields, a doubled quote, a line break inside
    // quotes, and one record with an unclosed quote that must be skipped.
    const csv_path = try std.fs.path.join(a, &.{ dir, "e.csv" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = csv_path, .data = "question,answer\n" ++
        "\"What is \"\"quoted\"\"?\",\"An answer, with comma\"\n" ++
        "plain question,Plain answer\n" ++
        "\"Multi line\",\"Line one\nLine two\"\n" ++
        "broken,\"never closed\n" });
    facts.clearRetainingCapacity();
    try loadPath(a, io, csv_path, &facts);
    try std.testing.expectEqual(@as(usize, 3), facts.items.len);
    try std.testing.expect(testHasFact(facts.items, "What is \"quoted\"?", "An answer, with comma"));
    try std.testing.expect(testHasFact(facts.items, "plain question", "Plain answer"));
    try std.testing.expect(testHasFact(facts.items, "Multi line", "Line one\nLine two"));

    // Loading the whole directory reads every supported file in name order.
    facts.clearRetainingCapacity();
    try loadPath(a, io, dir, &facts);
    try std.testing.expectEqual(@as(usize, 11), facts.items.len);
}

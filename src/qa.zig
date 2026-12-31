//! Local question-answer model used by the `gx_ai train-qa` and `gx_ai serve` commands.
//!
//! The model learns which hand-written fact answers which question with plain
//! gradient descent written in Zig.

const std = @import("std");
const log = @import("log.zig");

pub const Fact = struct {
    q: []const u8,
    a: []const u8,
    title: []const u8 = "",
    context: []const u8 = "",
};

const feature_count = 2048;
const train_epochs = 200;
const learning_rate: f64 = 0.1;
pub const min_confidence: f64 = 0.25;


// Model file: tag (11 bytes), 1 pad byte, class count u32, feature count u32.
const save_tag = "gx_ai-qa-v1";
const save_header_len = 20;
const max_model_file_bytes = 1024 * 1024 * 1024;
/// Largest QA class count accepted by loaders and Model.init.
/// Each class holds `feature_count` f64 weights, so an unchecked header
/// class count can force very large allocations from a small file.
pub const max_class_count: usize = 4096;

pub const Model = struct {
    class_count: usize,
    weights: [][feature_count]f64,
    bias: []f64,

    pub fn init(allocator: std.mem.Allocator, class_count: usize) !Model {
        if (class_count > max_class_count) return error.ModelTooLarge;
        const weights = try allocator.alloc([feature_count]f64, class_count);
        errdefer allocator.free(weights);
        for (weights) |*row| @memset(row, 0.0);
        const bias = try allocator.alloc(f64, class_count);
        @memset(bias, 0.0);
        return .{ .class_count = class_count, .weights = weights, .bias = bias };
    }

    pub fn train(self: *Model, allocator: std.mem.Allocator, facts: []const Fact) !void {
        const probs = try allocator.alloc(f64, self.class_count);
        defer allocator.free(probs);
        for (0..train_epochs) |epoch| {
            for (facts, 0..) |fact, class| {
                const features = factFeatureVector(fact);
                self.softmax(&features, probs);
                for (0..self.class_count) |c| {
                    const target: f64 = if (c == class) 1.0 else 0.0;
                    const diff = probs[c] - target;
                    self.bias[c] -= learning_rate * diff;
                    for (features.indices[0..features.len], features.values[0..features.len]) |idx, value| {
                        self.weights[c][idx] -= learning_rate * diff * value;
                    }
                }
            }
            if ((epoch + 1) % 10 != 0) continue;
            // Stop early when every training fact is classified with confidence.
            var correct: usize = 0;
            for (facts, 0..) |fact, class| {
                const features = factFeatureVector(fact);
                self.softmax(&features, probs);
                var best: usize = 0;
                for (probs[1..], 1..) |p, i| {
                    if (p > probs[best]) best = i;
                }
                if (best == class and probs[best] >= min_confidence) correct += 1;
            }
            if (correct == facts.len) break;
        }
    }

    pub fn predict(self: *const Model, allocator: std.mem.Allocator, question: []const u8) !struct { class: usize, confidence: f64 } {
        const ranked = try self.rank(allocator, question);
        defer allocator.free(ranked);
        return .{ .class = ranked[0].class, .confidence = ranked[0].score };
    }

    pub const Ranked = struct { class: usize, score: f64 };
    pub fn rank(self: *const Model, allocator: std.mem.Allocator, question: []const u8) ![]Ranked {
        const features = featureVector(question);
        const probs = try allocator.alloc(f64, self.class_count);
        defer allocator.free(probs);
        self.softmax(&features, probs);
        const out = try allocator.alloc(Ranked, self.class_count);
        for (out, 0..) |*o, i| o.* = .{ .class = i, .score = probs[i] };
        std.mem.sort(Ranked, out, {}, struct {
            fn lessThan(_: void, a: Ranked, b: Ranked) bool { return a.score > b.score; }
        }.lessThan);
        return out;
    }

    /// A fact candidate with its combined score (classifier probability + lexical overlap).
    pub const Retrieval = struct {
        class: usize,
        score: f64,
        prob: f64,
        lexical: f64,
    };

    /// Rank facts for a question using the classifier probability blended with
    /// word overlap against the fact question/answer. Returns up to `top_k`
    /// candidates that have at least some signal.
    pub fn retrieve(
        self: *const Model,
        allocator: std.mem.Allocator,
        facts: []const Fact,
        question: []const u8,
        top_k: usize,
    ) ![]Retrieval {
        const ranked = try self.rank(allocator, question);
        defer allocator.free(ranked);
        const max_prob: f64 = if (ranked.len > 0) ranked[0].score else 0;

        var term_buf: [32][]const u8 = undefined;
        const terms = tokenizeTerms(question, &term_buf);

        var out: std.ArrayList(Retrieval) = .empty;
        errdefer out.deinit(allocator);
        for (ranked) |r| {
            const lexical: f64 = if (terms.len == 0 or r.class >= facts.len) 0 else lexicalScore(facts[r.class], terms);
            const prob_norm: f64 = if (max_prob > 0) r.score / max_prob else 0;
            const score = 0.25 * prob_norm + 0.75 * lexical;
            try out.append(allocator, .{ .class = r.class, .score = score, .prob = r.score, .lexical = lexical });
        }
        std.mem.sort(Retrieval, out.items, {}, struct {
            fn lessThan(_: void, a: Retrieval, b: Retrieval) bool { return a.score > b.score; }
        }.lessThan);

        var n: usize = 0;
        for (out.items) |item| {
            if (n >= top_k) break;
            // require either word overlap or a confident classifier match
            if (item.lexical < 0.15 and item.prob < min_confidence) continue;
            out.items[n] = item;
            n += 1;
        }
        out.shrinkRetainingCapacity(n);
        return out.toOwnedSlice(allocator);
    }

    fn tokenizeTerms(question: []const u8, buf: *[32][]const u8) []const []const u8 {
        var n: usize = 0;
        var it = std.mem.tokenizeAny(u8, question, " \t\r\n.,!?;:'\"()[]{}<>/\\-_|");
        while (it.next()) |word| {
            if (n >= buf.len) break;
            if (word.len < 2) continue;
            if (isRetrievalStopWord(word)) continue;
            buf[n] = word;
            n += 1;
        }
        return buf[0..n];
    }

    fn isRetrievalStopWord(word: []const u8) bool {
        const stops = [_][]const u8{
            "what", "who",  "where", "when", "why",  "how",   "is",   "are",   "was",  "were",
            "the",  "a",    "an",    "of",   "to",   "in",    "on",   "for",   "and",  "or",
            "do",   "does", "did",   "can",  "could", "you",  "your", "i",     "me",   "my",
            "it",   "this", "that",  "there", "give", "tell", "about", "define", "explain", "please",
        };
        for (stops) |s| {
            if (std.ascii.eqlIgnoreCase(word, s)) return true;
        }
        return false;
    }

    fn lexicalScore(fact: Fact, terms: []const []const u8) f64 {
        if (terms.len == 0) return 0;
        var hits: f64 = 0;
        var q_hits: usize = 0;
        for (terms) |term| {
            if (containsToken(fact.q, term)) {
                hits += 1.0;
                q_hits += 1;
            } else if (fact.title.len > 0 and containsToken(fact.title, term)) {
                hits += 0.75;
            } else if (containsToken(fact.a, term)) {
                hits += 0.20;
            }
        }
        var score = hits / @as(f64, @floatFromInt(terms.len));
        // Strong bonus only when every query term appears in the fact question.
        // Extra query words (like "green" in "Why is the sky green?") must
        // lower the score, so a partial match is not treated as a full one.
        if (q_hits == terms.len) score += 0.60;
        return @min(score, 1.6);
    }


    fn containsToken(haystack: []const u8, needle: []const u8) bool {
        var it = std.mem.tokenizeAny(u8, haystack, " \t\r\n.,!?;:'\"()[]{}<>/\\-_|");
        while (it.next()) |word| {
            if (std.ascii.eqlIgnoreCase(word, needle)) return true;
        }
        return false;
    }

    fn softmax(self: *const Model, features: *const Sparse, out: []f64) void {
        var max_logit: f64 = -1e308;
        for (0..self.class_count) |c| {
            var sum = self.bias[c];
            for (features.indices[0..features.len], features.values[0..features.len]) |idx, value| {
                sum += self.weights[c][idx] * value;
            }
            out[c] = sum;
            if (sum > max_logit) max_logit = sum;
        }
        var total: f64 = 0.0;
        for (out) |*v| {
            v.* = @exp(v.* - max_logit);
            total += v.*;
        }
        for (out) |*v| v.* /= total;
    }

    /// Write weights and biases to a binary file atomically.
    pub fn save(self: *const Model, io: std.Io, path: []const u8) !void {
        if (self.class_count > std.math.maxInt(u32)) return error.ModelTooLarge;
        var tmp_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const tmp_path = try std.fmt.bufPrint(&tmp_buf, "{s}.saving", .{path});
        errdefer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        {
            var file = try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
            defer file.close(io);
            var buffer: [4096]u8 = undefined;
            var file_writer = file.writer(io, &buffer);
            try self.writeTo(&file_writer.interface);
            try file_writer.interface.flush();
        }
        try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
    }

    /// Load a model from a file written by `save`.
    /// The caller must check that `class_count` matches its fact list.
    pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Model {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_model_file_bytes));
        defer allocator.free(data);
        return readFrom(allocator, data);
    }

    pub fn writeTo(self: *const Model, writer: *std.Io.Writer) !void {
        var header: [save_header_len]u8 = @splat(0);
        @memcpy(header[0..save_tag.len], save_tag);
        std.mem.writeInt(u32, header[12..16], @intCast(self.class_count), .little);
        std.mem.writeInt(u32, header[16..20], @intCast(feature_count), .little);
        try writer.writeAll(&header);
        for (self.weights) |row| {
            for (row) |value| try writeF64(writer, value);
        }
        for (self.bias) |value| try writeF64(writer, value);
    }
};

/// Fraction of query content words that appear in the fact question or title.
pub fn questionCoverage(fact: Fact, question: []const u8) f64 {
    var buf: [32][]const u8 = undefined;
    const terms = Model.tokenizeTerms(question, &buf);
    if (terms.len == 0) return 0;
    var hits: usize = 0;
    for (terms) |term| {
        if (Model.containsToken(fact.q, term) or (fact.title.len > 0 and Model.containsToken(fact.title, term))) hits += 1;
    }
    return @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(terms.len));
}

/// True when one retrieved candidate is strong enough to answer safely.
/// Almost every query word must be in the fact question, or the classifier
/// must be very confident with at least half of the words covered. Extra
/// words in a false-premise question ("Why is the sky green?") fail this.
pub fn isConfidentMatch(facts: []const Fact, question: []const u8, candidate: Model.Retrieval) bool {
    if (candidate.class >= facts.len) return false;
    if (candidate.lexical < 0.15 and candidate.prob < min_confidence) return false;
    const coverage = questionCoverage(facts[candidate.class], question);
    if (coverage >= 0.8) return true;
    return coverage >= 0.5 and candidate.prob >= 0.8;
}

fn writeF64(writer: *std.Io.Writer, value: f64) !void {
    var bytes: [@sizeOf(f64)]u8 = undefined;
    std.mem.writeInt(u64, &bytes, @bitCast(value), .little);
    try writer.writeAll(&bytes);
}

fn readF64(data: []const u8, offset: *usize) f64 {
    const bits = std.mem.readInt(u64, data[offset.*..][0..@sizeOf(f64)], .little);
    offset.* += @sizeOf(f64);
    return @bitCast(bits);
}

fn writeF32(writer: *std.Io.Writer, value: f32) !void {
    var bytes: [@sizeOf(f32)]u8 = undefined;
    std.mem.writeInt(u32, &bytes, @bitCast(value), .little);
    try writer.writeAll(&bytes);
}

fn readF32(data: []const u8, offset: *usize) f64 {
    const bits = std.mem.readInt(u32, data[offset.*..][0..@sizeOf(f32)], .little);
    offset.* += @sizeOf(f32);
    const v: f32 = @bitCast(bits);
    return @floatCast(v);
}

pub const ModelBundle = struct {
    model: Model,
    facts: []Fact,

    pub fn deinit(self: *ModelBundle, allocator: std.mem.Allocator) void {
        for (self.facts) |f| {
            allocator.free(@constCast(f.q));
            allocator.free(@constCast(f.a));
            if (f.title.len > 0) allocator.free(@constCast(f.title));
            if (f.context.len > 0) allocator.free(@constCast(f.context));
        }
        allocator.free(self.facts);
        allocator.free(self.model.weights);
        allocator.free(self.model.bias);
    }
};

/// Save model + facts into one compact self-contained file (v4, sparse f32 weights).
pub fn saveBundle(self: *const Model, io: std.Io, path: []const u8, facts: []const Fact) !void {
    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var file_writer = file.writer(io, &buffer);
    try writeBundleTo(self, &file_writer.interface, facts);
    try file_writer.interface.flush();
}

/// Write a compact v5 sparse bundle (only non-zero weights stored as (u16 idx, f32 val)).
/// Each fact stores question, answer, title, and context.
pub fn writeBundleTo(self: *const Model, w: *std.Io.Writer, facts: []const Fact) !void {
    if (self.class_count > std.math.maxInt(u32)) return error.ModelTooLarge;
    if (facts.len != self.class_count) return error.FactCountMismatch;

    var header: [save_header_len]u8 = @splat(0);
    @memcpy(header[0..11], "gx_ai-qa-v5");
    std.mem.writeInt(u32, header[12..16], @intCast(self.class_count), .little);
    std.mem.writeInt(u32, header[16..20], @intCast(feature_count), .little);
    try w.writeAll(&header);

    for (self.weights, self.bias) |row, bias_val| {
        var nnz: u16 = 0;
        for (row) |value| {
            if (@as(f32, @floatCast(value)) != 0.0) nnz += 1;
        }
        var nnz_bytes: [2]u8 = undefined;
        std.mem.writeInt(u16, &nnz_bytes, nnz, .little);
        try w.writeAll(&nnz_bytes);
        for (row, 0..) |value, idx| {
            const v: f32 = @floatCast(value);
            if (v == 0.0) continue;
            var idx_bytes: [2]u8 = undefined;
            std.mem.writeInt(u16, &idx_bytes, @intCast(idx), .little);
            try w.writeAll(&idx_bytes);
            try writeF32(w, v);
        }
        try writeF32(w, @floatCast(bias_val));
    }

    for (facts) |f| {
        if (f.q.len > std.math.maxInt(u32) or f.a.len > std.math.maxInt(u32) or
            f.title.len > std.math.maxInt(u32) or f.context.len > std.math.maxInt(u32))
            return error.FactTooLarge;
        var lens: [16]u8 = undefined;
        std.mem.writeInt(u32, lens[0..4], @intCast(f.q.len), .little);
        std.mem.writeInt(u32, lens[4..8], @intCast(f.a.len), .little);
        std.mem.writeInt(u32, lens[8..12], @intCast(f.title.len), .little);
        std.mem.writeInt(u32, lens[12..16], @intCast(f.context.len), .little);
        try w.writeAll(&lens);
        try w.writeAll(f.q);
        try w.writeAll(f.a);
        try w.writeAll(f.title);
        try w.writeAll(f.context);
    }
}

fn readFactString(allocator: std.mem.Allocator, data: []const u8, offset: *usize, len: usize) ![]const u8 {
    const end = std.math.add(usize, offset.*, len) catch return error.InvalidFile;
    if (end > data.len) return error.InvalidFile;
    if (len == 0) return "";
    const s = try allocator.dupe(u8, data[offset.*..end]);
    offset.* = end;
    return s;
}

/// Load a self-contained model bundle (v5/v4 sparse f32, v3 f32, v2 f64, v1 weights-only).
pub fn loadBundle(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !ModelBundle {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_model_file_bytes));
    defer allocator.free(data);
    return loadBundleFromBytes(allocator, data);
}

/// Load a self-contained model bundle directly from memory.
pub fn loadBundleFromBytes(allocator: std.mem.Allocator, data: []const u8) !ModelBundle {
    if (data.len < save_header_len) return error.InvalidFile;
    const is_v5 = std.mem.eql(u8, data[0..11], "gx_ai-qa-v5");
    const is_v4 = std.mem.eql(u8, data[0..11], "gx_ai-qa-v4");
    const is_v3 = std.mem.eql(u8, data[0..11], "gx_ai-qa-v3");
    const is_v2 = std.mem.eql(u8, data[0..11], "gx_ai-qa-v2");
    const is_v1 = std.mem.eql(u8, data[0..save_tag.len], save_tag);
    if (!is_v5 and !is_v4 and !is_v3 and !is_v2 and !is_v1) return error.InvalidFile;

    const class_count: usize = std.mem.readInt(u32, data[12..16], .little);
    const stored_features = std.mem.readInt(u32, data[16..20], .little);
    if (stored_features != feature_count or class_count == 0 or class_count > max_class_count)
        return error.InvalidFile;

    var offset: usize = save_header_len;

    const model = if (is_v5 or is_v4) blk: {
        const m = try Model.init(allocator, class_count);
        errdefer {
            allocator.free(m.weights);
            allocator.free(m.bias);
        }
        for (0..class_count) |c| {
            if (offset + 2 > data.len) return error.InvalidFile;
            const nnz: usize = std.mem.readInt(u16, data[offset..][0..2], .little);
            offset += 2;
            if (nnz > feature_count) return error.InvalidFile;
            const entries_bytes = std.math.mul(usize, nnz, 6) catch return error.InvalidFile;
            const row_end = std.math.add(usize, offset, entries_bytes) catch return error.InvalidFile;
            const bias_end = std.math.add(usize, row_end, @sizeOf(f32)) catch return error.InvalidFile;
            if (bias_end > data.len) return error.InvalidFile;
            for (0..nnz) |_| {
                const idx: usize = std.mem.readInt(u16, data[offset..][0..2], .little);
                offset += 2;
                if (idx >= feature_count) return error.InvalidFile;
                m.weights[c][idx] = readF32(data, &offset);
            }
            m.bias[c] = readF32(data, &offset);
        }
        break :blk m;
    } else blk: {
        const m = try readWeightsFrom(allocator, data, class_count, is_v2 or is_v3, is_v1 or is_v2);
        errdefer {
            allocator.free(m.weights);
            allocator.free(m.bias);
        }
        if (is_v1) {
            return .{ .model = m, .facts = try allocator.alloc(Fact, 0) };
        }
        const value_count = std.math.mul(usize, class_count, feature_count + 1) catch return error.InvalidFile;
        const value_bytes = std.math.mul(usize, value_count, if (is_v3) @sizeOf(f32) else @sizeOf(f64)) catch return error.InvalidFile;
        offset = std.math.add(usize, save_header_len, value_bytes) catch return error.InvalidFile;
        break :blk m;
    };
    errdefer {
        allocator.free(model.weights);
        allocator.free(model.bias);
    }

    const facts = try allocator.alloc(Fact, class_count);
    var loaded: usize = 0;
    errdefer {
        for (facts[0..loaded]) |f| {
            allocator.free(@constCast(f.q));
            allocator.free(@constCast(f.a));
            if (f.title.len > 0) allocator.free(@constCast(f.title));
            if (f.context.len > 0) allocator.free(@constCast(f.context));
        }
        allocator.free(facts);
    }
    for (0..class_count) |idx| {
        const hdr_len: usize = if (is_v5) 16 else 8;
        const len_end = std.math.add(usize, offset, hdr_len) catch return error.InvalidFile;
        if (len_end > data.len) return error.InvalidFile;
        const q_len: usize = std.mem.readInt(u32, data[offset..][0..4], .little);
        const a_len: usize = std.mem.readInt(u32, data[offset + 4 ..][0..4], .little);
        const title_len: usize = if (is_v5) std.mem.readInt(u32, data[offset + 8 ..][0..4], .little) else 0;
        const context_len: usize = if (is_v5) std.mem.readInt(u32, data[offset + 12 ..][0..4], .little) else 0;
        offset = len_end;

        const q = try readFactString(allocator, data, &offset, q_len);
        errdefer if (q.len > 0) allocator.free(@constCast(q));
        const a = try readFactString(allocator, data, &offset, a_len);
        errdefer if (a.len > 0) allocator.free(@constCast(a));
        const title = try readFactString(allocator, data, &offset, title_len);
        errdefer if (title.len > 0) allocator.free(@constCast(title));
        const context = try readFactString(allocator, data, &offset, context_len);
        errdefer if (context.len > 0) allocator.free(@constCast(context));

        facts[idx] = .{ .q = q, .a = a, .title = title, .context = context };
        loaded += 1;
    }
    if (offset != data.len) return error.InvalidFile;
    return .{ .model = model, .facts = facts };
}

pub const MergeStats = struct {
    facts: usize,
    duplicates: usize,
    conflicts: usize,
};

/// Merge trained QA model bundles into one model. Facts and classifier rows
/// are concatenated; duplicate questions are kept once (first model wins).
pub fn mergeBundles(allocator: std.mem.Allocator, io: std.Io, inputs: []const []const u8, out_path: []const u8) !MergeStats {
    if (inputs.len == 0) return error.NoInput;
    var merged_facts: std.ArrayList(Fact) = .empty;
    defer {
        for (merged_facts.items) |f| {
            allocator.free(@constCast(f.q));
            allocator.free(@constCast(f.a));
            if (f.title.len > 0) allocator.free(@constCast(f.title));
            if (f.context.len > 0) allocator.free(@constCast(f.context));
        }
        merged_facts.deinit(allocator);
    }
    var rows: std.ArrayList([feature_count]f64) = .empty;
    defer rows.deinit(allocator);
    var biases: std.ArrayList(f64) = .empty;
    defer biases.deinit(allocator);
    var seen = std.StringHashMap([]const u8).init(allocator);
    defer seen.deinit();

    // Pre-count facts so the merged arrays can be reserved at their final
    // size. This avoids ArrayList growth doubling, which would otherwise
    // peak at roughly twice the final memory and can OOM on large merges.
    var total_input_facts: usize = 0;
    for (inputs) |path| {
        var bundle = loadBundle(allocator, io, path) catch continue;
        total_input_facts += bundle.facts.len;
        bundle.deinit(allocator);
    }
    rows.ensureTotalCapacity(allocator, total_input_facts) catch {};
    biases.ensureTotalCapacity(allocator, total_input_facts) catch {};
    merged_facts.ensureTotalCapacity(allocator, total_input_facts) catch {};
    seen.ensureTotalCapacity(@intCast(total_input_facts)) catch {};

    var duplicates: usize = 0;
    var conflicts: usize = 0;
    for (inputs) |path| {
        var bundle = loadBundle(allocator, io, path) catch |err| {
            log.print("Could not load QA model {s}: {s}\n", .{ path, @errorName(err) });
            return err;
        };
        defer bundle.deinit(allocator);
        if (bundle.facts.len != bundle.model.class_count) return error.InvalidFile;
        for (bundle.facts, 0..) |f, ci| {
            if (seen.get(f.q)) |kept_answer| {
                duplicates += 1;
                if (!std.mem.eql(u8, kept_answer, f.a)) {
                    conflicts += 1;
                    log.print("Warning: conflicting answers for \"{s}\" (kept answer differs).\n", .{f.q});
                }
                continue;
            }
            const q = try allocator.dupe(u8, f.q);
            const a = allocator.dupe(u8, f.a) catch |err| {
                allocator.free(q);
                return err;
            };
            const title: []const u8 = if (f.title.len > 0) allocator.dupe(u8, f.title) catch |err| {
                allocator.free(q);
                allocator.free(a);
                return err;
            } else "";
            const context: []const u8 = if (f.context.len > 0) allocator.dupe(u8, f.context) catch |err| {
                allocator.free(q);
                allocator.free(a);
                if (title.len > 0) allocator.free(@constCast(title));
                return err;
            } else "";
            merged_facts.append(allocator, .{ .q = q, .a = a, .title = title, .context = context }) catch |err| {
                allocator.free(q);
                allocator.free(a);
                if (title.len > 0) allocator.free(@constCast(title));
                if (context.len > 0) allocator.free(@constCast(context));
                return err;
            };
            try rows.append(allocator, bundle.model.weights[ci]);
            try biases.append(allocator, bundle.model.bias[ci]);
            try seen.put(q, a);
        }
    }
    if (merged_facts.items.len == 0) return error.NoFacts;

    const merged_weights = try rows.toOwnedSlice(allocator);
    const merged_bias = biases.toOwnedSlice(allocator) catch |err| {
        allocator.free(merged_weights);
        return err;
    };
    defer allocator.free(merged_weights);
    defer allocator.free(merged_bias);
    const merged = Model{
        .class_count = merged_facts.items.len,
        .weights = merged_weights,
        .bias = merged_bias,
    };

    if (estimatedBundleBytes(&merged, merged_facts.items) > max_model_file_bytes) {
        log.print("Warning: merged model is larger than 1 GB. `gx_ai serve` cannot load files over 1 GB.\n", .{});
    }
    try saveBundle(&merged, io, out_path, merged_facts.items);
    return .{ .facts = merged_facts.items.len, .duplicates = duplicates, .conflicts = conflicts };
}

fn estimatedBundleBytes(model: *const Model, facts: []const Fact) usize {
    var total: usize = save_header_len;
    for (model.weights) |row| {
        var nnz: usize = 0;
        for (row) |value| {
            if (@as(f32, @floatCast(value)) != 0.0) nnz += 1;
        }
        total += 2 + nnz * 6 + 4;
    }
    for (facts) |f| total += 16 + f.q.len + f.a.len + f.title.len + f.context.len;
    return total;
}

const qa_merge_usage =
    \\Usage: gx_ai qa-merge --out <merged.model> [--log <path>] <chunk.model>...
    \\       gx_ai qa-merge --out <merged.model> [--log <path>] --in <chunk.model> [--in <chunk.model>...]
    \\
    \\Options:
    \\  --in <path>         Input QA model file (repeatable)
    \\  --out, -o <path>    Output merged QA model path (required)
    \\  --log <path>        Write terminal log lines to this file
    \\  --help, -h          Show this help
    \\
    \\Notes:
    \\  - Merges facts and classifier rows from trained QA models.
    \\  - Duplicate questions are kept once (first model wins).
    \\  - Output must stay under 1 GB to load in `gx_ai serve`.
    \\
;

fn nextOptionValue(args: []const []const u8, i: *usize, inline_value: ?[]const u8, flag: []const u8) ![]const u8 {
    if (inline_value) |v| return v;
    if (i.* + 1 >= args.len) {
        log.print("Missing value for {s}\n", .{flag});
        return error.MissingValue;
    }
    i.* += 1;
    return args[i.*];
}

/// CLI entry point for `gx_ai qa-merge`.
pub fn runMergeCmd(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8) !void {
    const io = init.io;
    var out_path: ?[]const u8 = null;
    var log_path: ?[]const u8 = null;
    var inputs: std.ArrayList([]const u8) = .empty;
    defer inputs.deinit(allocator);
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const raw = args[i];
        const eq = std.mem.indexOfScalar(u8, raw, '=');
        const a = if (eq) |idx| raw[0..idx] else raw;
        const val: ?[]const u8 = if (eq) |idx| raw[idx + 1 ..] else null;
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.Io.File.stdout().writeStreamingAll(io, qa_merge_usage) catch {};
            return;
        } else if (std.mem.eql(u8, a, "--out") or std.mem.eql(u8, a, "-o")) {
            out_path = try nextOptionValue(args, &i, val, a);
        } else if (std.mem.eql(u8, a, "--in") or std.mem.eql(u8, a, "-i")) {
            try inputs.append(allocator, try nextOptionValue(args, &i, val, a));
        } else if (std.mem.eql(u8, a, "--log")) {
            log_path = try nextOptionValue(args, &i, val, a);
        } else if (raw.len > 0 and raw[0] == '-') {
            log.print("Unknown argument: {s}\n{s}", .{ raw, qa_merge_usage });
            return error.UnknownArgument;
        } else {
            try inputs.append(allocator, raw);
        }
    }
    const out = out_path orelse {
        log.print("{s}", .{qa_merge_usage});
        return error.MissingValue;
    };
    if (inputs.items.len == 0) {
        log.print("No input QA models given.\n{s}", .{qa_merge_usage});
        return error.MissingValue;
    }
    try log.init(io, log_path);
    defer log.deinit();
    // Use the page allocator for the merge: the arena allocator passed by
    // main never frees, which would OOM on large merges.
    const stats = try mergeBundles(std.heap.page_allocator, io, inputs.items, out);
    log.print("Merged {d} QA models into {s}: {d} facts ({d} duplicate(s) skipped).\n", .{ inputs.items.len, out, stats.facts, stats.duplicates });
}

fn readWeightsFrom(allocator: std.mem.Allocator, data: []const u8, class_count: usize, has_facts: bool, weights_f64: bool) !Model {
    if (class_count == 0 or class_count > max_class_count) return error.InvalidFile;
    const value_count = std.math.mul(usize, class_count, feature_count + 1) catch return error.InvalidFile;
    const scalar_size: usize = if (weights_f64) @sizeOf(f64) else @sizeOf(f32);
    const value_bytes = std.math.mul(usize, value_count, scalar_size) catch return error.InvalidFile;
    const min_len = std.math.add(usize, save_header_len, value_bytes) catch return error.InvalidFile;
    if (has_facts) {
        if (data.len < min_len) return error.InvalidFile;
    } else {
        if (data.len != min_len) return error.InvalidFile;
    }
    const model = try Model.init(allocator, class_count);
    errdefer { allocator.free(model.weights); allocator.free(model.bias); }
    var offset: usize = save_header_len;
    for (model.weights) |*row| {
        for (row) |*value| value.* = if (weights_f64) readF64(data, &offset) else readF32(data, &offset);
    }
    for (model.bias) |*value| value.* = if (weights_f64) readF64(data, &offset) else readF32(data, &offset);
    return model;
}

fn readFrom(allocator: std.mem.Allocator, data: []const u8) !Model {
    if (data.len < save_header_len) return error.InvalidFile;
    if (!std.mem.eql(u8, data[0..save_tag.len], save_tag)) return error.InvalidFile;
    const class_count: usize = std.mem.readInt(u32, data[12..16], .little);
    const stored_features = std.mem.readInt(u32, data[16..20], .little);
    if (stored_features != feature_count or class_count == 0 or class_count > max_class_count)
        return error.InvalidFile;
    return readWeightsFrom(allocator, data, class_count, false, true);
}

/// Entry point for a standalone helper binary. Reads the question from the
/// command line, trains the small model, and writes one answer to stdout.
pub fn run(init: std.process.Init, comptime facts: []const Fact) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    return runArgs(init, allocator, args[1..], facts);
}

/// Answer one question from `args`, using the given fact list.
pub fn runArgs(init: std.process.Init, allocator: std.mem.Allocator, args: []const []const u8, comptime facts: []const Fact) !void {
    const io = init.io;

    var show_training = false;
    var question: std.ArrayList(u8) = .empty;
    defer question.deinit(allocator);
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--train")) {
            show_training = true;
        } else {
            if (question.items.len > 0) try question.append(allocator, ' ');
            try question.appendSlice(allocator, arg);
        }
    }

    var model = try Model.init(allocator, facts.len);
    defer {
        allocator.free(model.weights);
        allocator.free(model.bias);
    }
    try model.train(allocator, facts);

    const stdout = std.Io.File.stdout();
    if (show_training) {
        var correct: usize = 0;
        for (facts) |fact| {
            const result = try model.predict(allocator, fact.q);
            if (std.mem.eql(u8, facts[result.class].q, fact.q)) correct += 1;
        }
        var buf: [128]u8 = undefined;
        const line = try std.fmt.bufPrint(&buf, "Trained on {d} hand-written facts. Training accuracy: {d}/{d}.\n", .{ facts.len, correct, facts.len });
        try stdout.writeStreamingAll(io, line);
        if (question.items.len == 0) return;
    }

    if (question.items.len == 0) {
        log.print("Missing question.\n", .{});
        return error.MissingQuestion;
    }

    const result = try model.predict(allocator, question.items);
    if (result.confidence < min_confidence or !hasKnownWord(facts, question.items)) {
        try stdout.writeStreamingAll(io, "I don't have a reliable answer for that in my local knowledge yet. Ask a basic science or general question.\n");
        return;
    }
    try stdout.writeStreamingAll(io, facts[result.class].a);
    try stdout.writeStreamingAll(io, "\n");
}

const stop_words = [_][]const u8{
    "a",    "an",   "and",  "are", "at",   "be",   "can",   "do",    "does", "for",
    "from", "how",  "i",    "in",  "is",   "it",   "of",    "on",    "or",   "that",
    "the",  "this", "to",   "we",  "what", "when", "where", "which", "who",  "why",
    "with", "you",  "your",
};

fn isStopWord(word: []const u8) bool {
    for (stop_words) |sw| {
        if (std.mem.eql(u8, word, sw)) return true;
    }
    return false;
}

/// True when the question has a word that appears in a fact question.
/// For short phrases like "Who are you", keep the stop words too.
pub fn hasKnownWord(facts: []const Fact, text: []const u8) bool {
    var q_store: [256]u8 = undefined;
    var q_words: [64][]const u8 = undefined;
    var q_count = collectWords(text, &q_store, &q_words, false);
    if (q_count == 0) q_count = collectWords(text, &q_store, &q_words, true);
    if (q_count == 0) return false;

    for (facts) |fact| {
        var f_store: [256]u8 = undefined;
        var f_words: [64][]const u8 = undefined;
        var f_count = collectWords(fact.q, &f_store, &f_words, false);
        if (f_count == 0) f_count = collectWords(fact.q, &f_store, &f_words, true);
        // include title words and a small cap of context words
        if (f_count < 64 and fact.title.len > 0) {
            var t_store: [128]u8 = undefined;
            var t_words: [64][]const u8 = undefined;
            var t_count = collectWords(fact.title, &t_store, &t_words, false);
            if (t_count == 0) t_count = collectWords(fact.title, &t_store, &t_words, true);
            var ti: usize = 0;
            while (ti < t_count and f_count < 64) : (ti += 1) {
                f_words[f_count] = t_words[ti];
                f_count += 1;
            }
        }
        // Small cap of context words, so hybrid answers can use context without
        // making the known-word gate too loose.
        if (f_count < 64 and fact.context.len > 0) {
            var c_store: [256]u8 = undefined;
            var c_words: [64][]const u8 = undefined;
            var c_count = collectWords(fact.context, &c_store, &c_words, false);
            if (c_count == 0) c_count = collectWords(fact.context, &c_store, &c_words, true);
            var ci: usize = 0;
            while (ci < c_count and ci < 8 and f_count < 64) : (ci += 1) {
                f_words[f_count] = c_words[ci];
                f_count += 1;
            }
        }

        for (q_words[0..q_count]) |qw| {
            for (f_words[0..f_count]) |fw| {
                if (std.mem.eql(u8, qw, fw)) return true;
            }
        }
    }
    return false;
}

fn collectWords(text: []const u8, store: []u8, out: *[64][]const u8, keep_stop: bool) usize {
    var count: usize = 0;
    var used: usize = 0;
    var word_start: usize = 0;
    var in_word = false;
    for (text) |ch| {
        const is_word = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9');
        if (is_word) {
            if (!in_word and count < out.len and used < store.len) {
                word_start = used;
                in_word = true;
            }
            if (in_word and used < store.len) {
                store[used] = std.ascii.toLower(ch);
                used += 1;
            }
        } else if (in_word) {
            in_word = false;
            const word = store[word_start..used];
            if (keep_stop or !isStopWord(word)) {
                out[count] = word;
                count += 1;
            } else {
                used = word_start;
            }
        }
    }
    if (in_word and count < out.len) {
        const word = store[word_start..used];
        if (keep_stop or !isStopWord(word)) {
            out[count] = word;
            count += 1;
        }
    }
    return count;
}

fn hashBytes(text: []const u8, seed: u64) usize {
    var h: u64 = 1469598103934665603 ^ seed;
    for (text) |byte| {
        h ^= byte;
        h *%= 1099511628211;
    }
    return @intCast(h % feature_count);
}

const Sparse = struct {
    indices: [128]usize = undefined,
    values: [128]f64 = undefined,
    len: usize = 0,

    fn add(self: *Sparse, index: usize, value: f64) void {
        for (self.indices[0..self.len], 0..) |existing, i| {
            if (existing == index) {
                self.values[i] += value;
                return;
            }
        }
        if (self.len < self.indices.len) {
            self.indices[self.len] = index;
            self.values[self.len] = value;
            self.len += 1;
        }
    }
};

/// Add weighted, normalized hashed features from one text field into a sparse vector.
fn addTextFeatures(out: *Sparse, text: []const u8, weight: f64, max_words: usize) void {
    var store: [512]u8 = undefined;
    var word_slices: [64][]const u8 = undefined;
    var word_count = collectWords(text, &store, &word_slices, false);
    if (word_count == 0) word_count = collectWords(text, &store, &word_slices, true);
    if (word_count > max_words) word_count = max_words;
    if (word_count == 0) return;

    var tmp = Sparse{};
    for (word_slices[0..word_count], 0..) |word, i| {
        tmp.add(hashBytes(word, 0), 1.0);
        if (i + 1 < word_count) {
            const next = word_slices[i + 1];
            const bi = hashBytes(word, 1) ^ hashBytes(next, 2);
            tmp.add(bi % feature_count, 0.5);
        }
    }
    var norm: f64 = 0.0;
    for (tmp.values[0..tmp.len]) |v| norm += v * v;
    if (norm <= 0.0) return;
    const scale = weight / @sqrt(norm);
    for (tmp.indices[0..tmp.len], tmp.values[0..tmp.len]) |idx, v| {
        out.add(idx, v * scale);
    }
}

/// Feature vector for a stored fact: question with full weight, title with medium
/// weight, and context with a small weight. Used at training time so the
/// classifier rows also respond to title and context words.
fn factFeatureVector(fact: Fact) Sparse {
    var out = Sparse{};
    addTextFeatures(&out, fact.q, 1.0, 64);
    if (fact.title.len > 0) addTextFeatures(&out, fact.title, 0.5, 16);

    var norm: f64 = 0.0;
    for (out.values[0..out.len]) |v| norm += v * v;
    if (norm > 0.0) {
        const inv = 1.0 / @sqrt(norm);
        for (out.values[0..out.len]) |*v| v.* *= inv;
    }
    return out;
}

/// Turn text into a normalized sparse bag of unigram and bigram hashed features.
fn featureVector(text: []const u8) Sparse {
    var out = Sparse{};
    var store: [512]u8 = undefined;
    var word_slices: [64][]const u8 = undefined;
    var word_count = collectWords(text, &store, &word_slices, false);
    if (word_count == 0) word_count = collectWords(text, &store, &word_slices, true);

    for (word_slices[0..word_count], 0..) |word, i| {
        out.add(hashBytes(word, 0), 1.0);
        if (i + 1 < word_count) {
            const next = word_slices[i + 1];
            const bi = hashBytes(word, 1) ^ hashBytes(next, 2);
            out.add(bi % feature_count, 0.5);
        }
    }

    var norm: f64 = 0.0;
    for (out.values[0..out.len]) |v| norm += v * v;
    if (norm > 0.0) {
        const inv = 1.0 / @sqrt(norm);
        for (out.values[0..out.len]) |*v| v.* *= inv;
    }
    return out;
}

test "confident match rejects false premises and weak partial matches" {
    const allocator = std.testing.allocator;
    const test_facts = [_]Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light." },
        .{ .q = "What is a phone", .a = "A phone is a device used to talk to people far away." },
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass toward each other." },
    };
    var model = try Model.init(allocator, test_facts.len);
    defer {
        allocator.free(model.weights);
        allocator.free(model.bias);
    }
    try model.train(allocator, &test_facts);

    const sky = try model.retrieve(allocator, &test_facts, "Why is the sky blue?", 3);
    defer allocator.free(sky);
    try std.testing.expect(sky.len > 0);
    try std.testing.expect(isConfidentMatch(&test_facts, "Why is the sky blue?", sky[0]));

    const green = try model.retrieve(allocator, &test_facts, "Why is the sky green?", 3);
    defer allocator.free(green);
    for (green) |candidate| {
        try std.testing.expect(!isConfidentMatch(&test_facts, "Why is the sky green?", candidate));
    }

    const phone = try model.retrieve(allocator, &test_facts, "What is the phone number of my neighbor?", 3);
    defer allocator.free(phone);
    for (phone) |candidate| {
        try std.testing.expect(!isConfidentMatch(&test_facts, "What is the phone number of my neighbor?", candidate));
    }

    const gravity = try model.retrieve(allocator, &test_facts, "What is gravity?", 3);
    defer allocator.free(gravity);
    try std.testing.expect(gravity.len > 0);
    try std.testing.expect(isConfidentMatch(&test_facts, "What is gravity?", gravity[0]));
    try std.testing.expectApproxEqAbs(1.0, questionCoverage(test_facts[2], "What is gravity?"), 1e-9);
    try std.testing.expectApproxEqAbs(0.5, questionCoverage(test_facts[0], "Why is the sky green?"), 1e-9);
}

test "shared model answers a small fact list" {
    const allocator = std.testing.allocator;
    const test_facts = [_]Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light." },
        .{ .q = "What is the speed of light", .a = "About 300,000 kilometers per second." },
    };
    var model = try Model.init(allocator, test_facts.len);
    defer {
        allocator.free(model.weights);
        allocator.free(model.bias);
    }
    try model.train(allocator, &test_facts);

    const sky = try model.predict(allocator, "Why is the sky blue?");
    try std.testing.expect(sky.confidence >= min_confidence);
    try std.testing.expectEqualStrings(test_facts[sky.class].a, "Air scatters blue light more than red light.");

    const light = try model.predict(allocator, "What is the speed of light?");
    try std.testing.expect(light.confidence >= min_confidence);
    try std.testing.expectEqualStrings(test_facts[light.class].a, "About 300,000 kilometers per second.");

    try std.testing.expect(hasKnownWord(&test_facts, "Why is the sky blue?"));
    try std.testing.expect(!hasKnownWord(&test_facts, "What is the capital of France?"));
}

test "model save and load round trip" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const test_facts = [_]Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light." },
        .{ .q = "What is the speed of light", .a = "About 300,000 kilometers per second." },
    };
    var model = try Model.init(std.testing.allocator, test_facts.len);
    defer {
        std.testing.allocator.free(model.weights);
        std.testing.allocator.free(model.bias);
    }
    try model.train(std.testing.allocator, &test_facts);

    var out: std.Io.Writer.Allocating = .init(arena);
    try model.writeTo(&out.writer);
    const saved = out.written();

    var loaded = try readFrom(std.testing.allocator, saved);
    defer {
        std.testing.allocator.free(loaded.weights);
        std.testing.allocator.free(loaded.bias);
    }
    try std.testing.expectEqual(model.class_count, loaded.class_count);
    const got = try loaded.predict(arena, "Why is the sky blue?");
    try std.testing.expectEqualStrings(test_facts[got.class].a, "Air scatters blue light more than red light.");

    try std.testing.expectError(error.InvalidFile, readFrom(std.testing.allocator, "bad"));
    try std.testing.expectError(error.InvalidFile, readFrom(std.testing.allocator, saved[0 .. saved.len - 1]));
}

test "qa sparse bundle round trip is compact and exact" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const test_facts = [_]Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light." },
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass toward each other." },
    };
    var model = try Model.init(std.testing.allocator, test_facts.len);
    defer {
        std.testing.allocator.free(model.weights);
        std.testing.allocator.free(model.bias);
    }
    try model.train(std.testing.allocator, &test_facts);

    var out: std.Io.Writer.Allocating = .init(arena);
    try writeBundleTo(&model, &out.writer, &test_facts);
    const saved = out.written();
    // Sparse format must be dramatically smaller than dense f64 (2 * 2048 * 8 = 32KB).
    try std.testing.expect(saved.len < 2048);

    var bundle = try loadBundleFromBytes(std.testing.allocator, saved);
    defer bundle.deinit(std.testing.allocator);
    try std.testing.expectEqual(test_facts.len, bundle.facts.len);
    const got = try bundle.model.predict(arena, "What is gravity?");
    try std.testing.expectEqualStrings(test_facts[1].a, bundle.facts[got.class].a);

    try std.testing.expectError(error.InvalidFile, loadBundleFromBytes(std.testing.allocator, saved[0 .. saved.len - 1]));
}

test "qa v5 bundle keeps title and context beside q and a" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const test_facts = [_]Fact{
        .{
            .q = "Why is the sky blue",
            .a = "Air scatters blue light more than red light.",
            .title = "Rayleigh scattering",
            .context = "Short waves scatter more in air than long waves.",
        },
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass toward each other." },
    };
    var model = try Model.init(std.testing.allocator, test_facts.len);
    defer {
        std.testing.allocator.free(model.weights);
        std.testing.allocator.free(model.bias);
    }
    try model.train(std.testing.allocator, &test_facts);

    var out: std.Io.Writer.Allocating = .init(arena);
    try writeBundleTo(&model, &out.writer, &test_facts);
    const saved = out.written();

    var bundle = try loadBundleFromBytes(std.testing.allocator, saved);
    defer bundle.deinit(std.testing.allocator);
    try std.testing.expectEqual(test_facts.len, bundle.facts.len);
    try std.testing.expectEqualStrings("Rayleigh scattering", bundle.facts[0].title);
    try std.testing.expectEqualStrings("Short waves scatter more in air than long waves.", bundle.facts[0].context);
    try std.testing.expectEqualStrings("", bundle.facts[1].title);
    try std.testing.expectEqualStrings("", bundle.facts[1].context);
    try std.testing.expectError(error.InvalidFile, loadBundleFromBytes(std.testing.allocator, saved[0 .. saved.len - 1]));
}

/// Build an old v4 sparse QA file: facts store only q and a.
fn writeV4SparseBundle(allocator: std.mem.Allocator, model: *const Model, facts: []const Fact) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    const w = &out.writer;
    var header: [save_header_len]u8 = @splat(0);
    @memcpy(header[0..11], "gx_ai-qa-v4");
    std.mem.writeInt(u32, header[12..16], @intCast(model.class_count), .little);
    std.mem.writeInt(u32, header[16..20], @intCast(feature_count), .little);
    try w.writeAll(&header);
    for (model.weights, model.bias) |row, bias_val| {
        var nnz: u16 = 0;
        for (row) |value| {
            if (@as(f32, @floatCast(value)) != 0.0) nnz += 1;
        }
        var nnz_bytes: [2]u8 = undefined;
        std.mem.writeInt(u16, &nnz_bytes, nnz, .little);
        try w.writeAll(&nnz_bytes);
        for (row, 0..) |value, idx| {
            const v: f32 = @floatCast(value);
            if (v == 0.0) continue;
            var idx_bytes: [2]u8 = undefined;
            std.mem.writeInt(u16, &idx_bytes, @intCast(idx), .little);
            try w.writeAll(&idx_bytes);
            try writeF32(w, v);
        }
        try writeF32(w, @floatCast(bias_val));
    }
    for (facts) |f| {
        var lens: [8]u8 = undefined;
        std.mem.writeInt(u32, lens[0..4], @intCast(f.q.len), .little);
        std.mem.writeInt(u32, lens[4..8], @intCast(f.a.len), .little);
        try w.writeAll(&lens);
        try w.writeAll(f.q);
        try w.writeAll(f.a);
    }
    return try out.toOwnedSlice();
}

test "qa v4 bundle loads with empty title and context" {
    const allocator = std.testing.allocator;
    const v4_facts = [_]Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light." },
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass." },
    };
    var model = try Model.init(allocator, v4_facts.len);
    defer {
        allocator.free(model.weights);
        allocator.free(model.bias);
    }
    model.weights[0][7] = 0.5;
    model.weights[1][100] = -0.25;
    model.bias[0] = 0.125;
    model.bias[1] = -0.5;

    const v4 = try writeV4SparseBundle(allocator, &model, &v4_facts);
    defer allocator.free(v4);
    var bundle = try loadBundleFromBytes(allocator, v4);
    defer bundle.deinit(allocator);
    try std.testing.expectEqual(v4_facts.len, bundle.facts.len);
    for (v4_facts, 0..) |f, i| {
        try std.testing.expectEqualStrings(f.q, bundle.facts[i].q);
        try std.testing.expectEqualStrings(f.a, bundle.facts[i].a);
        try std.testing.expectEqualStrings("", bundle.facts[i].title);
        try std.testing.expectEqualStrings("", bundle.facts[i].context);
    }
    try std.testing.expectEqual(@as(f64, 0.5), bundle.model.weights[0][7]);
    try std.testing.expectEqual(@as(f64, -0.25), bundle.model.weights[1][100]);
    try std.testing.expectError(error.InvalidFile, loadBundleFromBytes(allocator, v4[0 .. v4.len - 1]));
}

/// Build an old dense QA file: v1 = f64 weights only, v2 = f64 weights + facts,
/// v3 = f32 weights + facts.
fn writeLegacyBundle(allocator: std.mem.Allocator, tag: []const u8, model: *const Model, use_f32: bool, facts: []const Fact) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    const w = &out.writer;
    var header: [save_header_len]u8 = @splat(0);
    @memcpy(header[0..tag.len], tag);
    std.mem.writeInt(u32, header[12..16], @intCast(model.class_count), .little);
    std.mem.writeInt(u32, header[16..20], @intCast(feature_count), .little);
    try w.writeAll(&header);
    if (use_f32) {
        for (model.weights) |row| {
            for (row) |value| try writeF32(w, @floatCast(value));
        }
        for (model.bias) |value| try writeF32(w, @floatCast(value));
    } else {
        for (model.weights) |row| {
            for (row) |value| try writeF64(w, value);
        }
        for (model.bias) |value| try writeF64(w, value);
    }
    for (facts) |f| {
        var lens: [8]u8 = undefined;
        std.mem.writeInt(u32, lens[0..4], @intCast(f.q.len), .little);
        std.mem.writeInt(u32, lens[4..8], @intCast(f.a.len), .little);
        try w.writeAll(&lens);
        try w.writeAll(f.q);
        try w.writeAll(f.a);
    }
    return try out.toOwnedSlice();
}

test "qa v1, v2, and v3 bundles load weights and facts" {
    const allocator = std.testing.allocator;
    const legacy_facts = [_]Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light." },
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass." },
    };
    var model = try Model.init(allocator, legacy_facts.len);
    defer {
        allocator.free(model.weights);
        allocator.free(model.bias);
    }
    // Values chosen so f32 and f64 store them exactly.
    model.weights[0][7] = 0.5;
    model.weights[1][100] = -0.25;
    model.bias[0] = 0.125;
    model.bias[1] = -0.5;

    const v1 = try writeLegacyBundle(allocator, "gx_ai-qa-v1", &model, false, &.{});
    defer allocator.free(v1);
    const v2 = try writeLegacyBundle(allocator, "gx_ai-qa-v2", &model, false, &legacy_facts);
    defer allocator.free(v2);
    const v3 = try writeLegacyBundle(allocator, "gx_ai-qa-v3", &model, true, &legacy_facts);
    defer allocator.free(v3);

    var b1 = try loadBundleFromBytes(allocator, v1);
    defer b1.deinit(allocator);
    try std.testing.expectEqual(model.class_count, b1.model.class_count);
    try std.testing.expectEqual(@as(usize, 0), b1.facts.len);
    try std.testing.expectEqual(@as(f64, 0.5), b1.model.weights[0][7]);
    try std.testing.expectEqual(@as(f64, -0.25), b1.model.weights[1][100]);
    try std.testing.expectEqual(@as(f64, 0.0), b1.model.weights[0][8]);
    try std.testing.expectEqual(@as(f64, 0.125), b1.model.bias[0]);
    try std.testing.expectEqual(@as(f64, -0.5), b1.model.bias[1]);

    const with_facts = [_][]const u8{ v2, v3 };
    for (with_facts) |bytes| {
        var b = try loadBundleFromBytes(allocator, bytes);
        defer b.deinit(allocator);
        try std.testing.expectEqual(model.class_count, b.model.class_count);
        try std.testing.expectEqual(legacy_facts.len, b.facts.len);
        for (legacy_facts, 0..) |f, i| {
            try std.testing.expectEqualStrings(f.q, b.facts[i].q);
            try std.testing.expectEqualStrings(f.a, b.facts[i].a);
        }
        try std.testing.expectEqual(@as(f64, 0.5), b.model.weights[0][7]);
        try std.testing.expectEqual(@as(f64, -0.25), b.model.weights[1][100]);
        try std.testing.expectEqual(@as(f64, 0.125), b.model.bias[0]);
        try std.testing.expectEqual(@as(f64, 0.0), b.model.weights[1][7]);
        const ranked = try b.model.rank(allocator, "Why is the sky blue?");
        defer allocator.free(ranked);
        try std.testing.expectEqual(@as(usize, 2), ranked.len);
    }

    // Short files must fail cleanly.
    try std.testing.expectError(error.InvalidFile, loadBundleFromBytes(allocator, v1[0 .. v1.len - 1]));
    try std.testing.expectError(error.InvalidFile, loadBundleFromBytes(allocator, v2[0 .. v2.len - 1]));
    try std.testing.expectError(error.InvalidFile, loadBundleFromBytes(allocator, v3[0 .. v3.len - 1]));
}

test "qa merge combines model chunks and skips duplicate questions" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    const facts_a = [_]Fact{
        .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light.", .title = "Sky", .context = "Air scatters blue light." },
        .{ .q = "What is the speed of light", .a = "About 300,000 kilometers per second." },
    };
    const facts_b = [_]Fact{
        .{ .q = "What is gravity", .a = "Gravity pulls objects with mass toward each other.", .title = "Gravity", .context = "Mass attracts mass." },
        .{ .q = "Why is the sky blue", .a = "Duplicate answer.", .title = "Dup", .context = "Dup context." },
    };
    var model_a = try Model.init(allocator, facts_a.len);
    defer {
        allocator.free(model_a.weights);
        allocator.free(model_a.bias);
    }
    try model_a.train(allocator, &facts_a);
    var model_b = try Model.init(allocator, facts_b.len);
    defer {
        allocator.free(model_b.weights);
        allocator.free(model_b.bias);
    }
    try model_b.train(allocator, &facts_b);

    const path_a = try std.fs.path.join(a, &.{ dir, "a.model" });
    const path_b = try std.fs.path.join(a, &.{ dir, "b.model" });
    const path_out = try std.fs.path.join(a, &.{ dir, "merged.model" });
    try saveBundle(&model_a, io, path_a, &facts_a);
    try saveBundle(&model_b, io, path_b, &facts_b);

    const inputs = [_][]const u8{ path_a, path_b };
    const stats = try mergeBundles(allocator, io, &inputs, path_out);
    try std.testing.expectEqual(@as(usize, 3), stats.facts);
    try std.testing.expectEqual(@as(usize, 1), stats.duplicates);
    try std.testing.expectEqual(@as(usize, 1), stats.conflicts);

    var merged = try loadBundle(allocator, io, path_out);
    defer merged.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), merged.model.class_count);
    try std.testing.expectEqual(@as(usize, 3), merged.facts.len);
    try std.testing.expectEqualStrings("Why is the sky blue", merged.facts[0].q);
    try std.testing.expectEqualStrings("Sky", merged.facts[0].title);
    try std.testing.expectEqualStrings("Air scatters blue light.", merged.facts[0].context);
    try std.testing.expectEqualStrings("Gravity", merged.facts[2].title);
    try std.testing.expectEqualStrings("Mass attracts mass.", merged.facts[2].context);

    const hits_gravity = try merged.model.retrieve(allocator, merged.facts, "What is gravity?", 3);
    defer allocator.free(hits_gravity);
    try std.testing.expect(hits_gravity.len > 0);
    try std.testing.expectEqualStrings("Gravity pulls objects with mass toward each other.", merged.facts[hits_gravity[0].class].a);

    const hits_light = try merged.model.retrieve(allocator, merged.facts, "What is the speed of light?", 3);
    defer allocator.free(hits_light);
    try std.testing.expect(hits_light.len > 0);
    try std.testing.expectEqualStrings("About 300,000 kilometers per second.", merged.facts[hits_light[0].class].a);

    try std.testing.expectError(error.NoInput, mergeBundles(allocator, io, &.{}, path_out));
}

test "qa loader and model cap class_count" {
    const allocator = std.testing.allocator;
    var header: [save_header_len]u8 = @splat(0);
    @memcpy(header[0..11], "gx_ai-qa-v5");
    std.mem.writeInt(u32, header[12..16], @intCast(max_class_count + 1), .little);
    std.mem.writeInt(u32, header[16..20], @intCast(feature_count), .little);
    try std.testing.expectError(error.InvalidFile, loadBundleFromBytes(allocator, &header));
    @memcpy(header[0..save_tag.len], save_tag);
    try std.testing.expectError(error.InvalidFile, readFrom(allocator, &header));
    try std.testing.expectError(error.ModelTooLarge, Model.init(allocator, max_class_count + 1));
}

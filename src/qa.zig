//! Local question-answer model used by the `gx_ai train` and `gx_ai serve` commands.
//!
//! The model learns which hand-written fact answers which question with plain
//! gradient descent written in Zig.

const std = @import("std");

pub const Fact = struct {
    q: []const u8,
    a: []const u8,
};

const feature_count = 2048;
const train_epochs = 1200;
const learning_rate: f64 = 0.1;
pub const min_confidence: f64 = 0.25;

// Model file: tag (11 bytes), 1 pad byte, class count u32, feature count u32.
const save_tag = "gx_ai-qa-v1";
const save_header_len = 20;
const max_model_file_bytes = 64 * 1024 * 1024;

pub const Model = struct {
    class_count: usize,
    weights: [][feature_count]f64,
    bias: []f64,

    pub fn init(allocator: std.mem.Allocator, class_count: usize) !Model {
        const weights = try allocator.alloc([feature_count]f64, class_count);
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
                const features = featureVector(fact.q);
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
                const features = featureVector(fact.q);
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
            const score = 0.55 * prob_norm + 0.45 * lexical;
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
        for (terms) |term| {
            if (containsToken(fact.q, term)) {
                hits += 1;
            } else if (containsToken(fact.a, term)) {
                hits += 0.25;
            }
        }
        return hits / @as(f64, @floatFromInt(terms.len));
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

    /// Write weights and biases to a binary file.
    pub fn save(self: *const Model, io: std.Io, path: []const u8) !void {
        if (self.class_count > std.math.maxInt(u32)) return error.ModelTooLarge;
        var file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        var buffer: [4096]u8 = undefined;
        var file_writer = file.writer(io, &buffer);
        try self.writeTo(&file_writer.interface);
        try file_writer.interface.flush();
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

/// Write a compact v4 sparse bundle (only non-zero weights stored as (u16 idx, f32 val)).
pub fn writeBundleTo(self: *const Model, w: *std.Io.Writer, facts: []const Fact) !void {
    if (self.class_count > std.math.maxInt(u32)) return error.ModelTooLarge;
    if (facts.len != self.class_count) return error.FactCountMismatch;

    var header: [save_header_len]u8 = @splat(0);
    @memcpy(header[0..11], "gx_ai-qa-v4");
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
        if (f.q.len > std.math.maxInt(u32) or f.a.len > std.math.maxInt(u32)) return error.FactTooLarge;
        var lens: [8]u8 = undefined;
        std.mem.writeInt(u32, lens[0..4], @intCast(f.q.len), .little);
        std.mem.writeInt(u32, lens[4..8], @intCast(f.a.len), .little);
        try w.writeAll(&lens);
        try w.writeAll(f.q);
        try w.writeAll(f.a);
    }
}

/// Load a self-contained model bundle (v4 sparse f32, v3 f32, v2 f64, v1 weights-only).
pub fn loadBundle(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !ModelBundle {
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_model_file_bytes));
    defer allocator.free(data);
    return loadBundleFromBytes(allocator, data);
}

/// Load a self-contained model bundle directly from memory.
pub fn loadBundleFromBytes(allocator: std.mem.Allocator, data: []const u8) !ModelBundle {
    if (data.len < save_header_len) return error.InvalidFile;
    const is_v4 = std.mem.eql(u8, data[0..11], "gx_ai-qa-v4");
    const is_v3 = std.mem.eql(u8, data[0..11], "gx_ai-qa-v3");
    const is_v2 = std.mem.eql(u8, data[0..11], "gx_ai-qa-v2");
    const is_v1 = std.mem.eql(u8, data[0..save_tag.len], save_tag);
    if (!is_v4 and !is_v3 and !is_v2 and !is_v1) return error.InvalidFile;

    const class_count: usize = std.mem.readInt(u32, data[12..16], .little);
    const stored_features = std.mem.readInt(u32, data[16..20], .little);
    if (stored_features != feature_count or class_count == 0) return error.InvalidFile;

    var offset: usize = save_header_len;

    const model = if (is_v4) blk: {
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
        for (facts[0..loaded]) |f| { allocator.free(@constCast(f.q)); allocator.free(@constCast(f.a)); }
        allocator.free(facts);
    }
    for (0..class_count) |idx| {
        const len_end = std.math.add(usize, offset, 8) catch return error.InvalidFile;
        if (len_end > data.len) return error.InvalidFile;
        const q_len: usize = std.mem.readInt(u32, data[offset..][0..4], .little);
        const a_len: usize = std.mem.readInt(u32, data[offset + 4 ..][0..4], .little);
        offset = len_end;
        const q_end = std.math.add(usize, offset, q_len) catch return error.InvalidFile;
        const a_end = std.math.add(usize, q_end, a_len) catch return error.InvalidFile;
        if (a_end > data.len) return error.InvalidFile;
        const q = try allocator.dupe(u8, data[offset..q_end]);
        offset = q_end;
        const a = try allocator.dupe(u8, data[offset..a_end]);
        offset = a_end;
        facts[idx] = .{ .q = q, .a = a };
        loaded += 1;
    }
    if (offset != data.len) return error.InvalidFile;
    return .{ .model = model, .facts = facts };
}

fn readWeightsFrom(allocator: std.mem.Allocator, data: []const u8, class_count: usize, has_facts: bool, weights_f64: bool) !Model {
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
    if (stored_features != feature_count or class_count == 0) return error.InvalidFile;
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
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--train")) {
            show_training = true;
        } else {
            if (question.items.len > 0) try question.append(allocator, ' ');
            try question.appendSlice(allocator, arg);
        }
    }

    var model = try Model.init(allocator, facts.len);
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
        std.debug.print("Missing question.\n", .{});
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
    indices: [64]usize = undefined,
    values: [64]f64 = undefined,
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

test "qa v4 sparse bundle round trip is compact and exact" {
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
    // Sparse v4 must be dramatically smaller than dense f64 (2 * 2048 * 8 = 32KB).
    try std.testing.expect(saved.len < 2048);

    var bundle = try loadBundleFromBytes(std.testing.allocator, saved);
    defer bundle.deinit(std.testing.allocator);
    try std.testing.expectEqual(test_facts.len, bundle.facts.len);
    const got = try bundle.model.predict(arena, "What is gravity?");
    try std.testing.expectEqualStrings(test_facts[1].a, bundle.facts[got.class].a);

    try std.testing.expectError(error.InvalidFile, loadBundleFromBytes(std.testing.allocator, saved[0 .. saved.len - 1]));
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

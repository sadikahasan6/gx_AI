//! Local question-answer model used by the `gx_ai ask` and `gx_ai serve` commands.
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
        const features = featureVector(question);
        const probs = try allocator.alloc(f64, self.class_count);
        defer allocator.free(probs);
        self.softmax(&features, probs);
        var best: usize = 0;
        for (probs[1..], 1..) |p, i| {
            if (p > probs[best]) best = i;
        }
        return .{ .class = best, .confidence = probs[best] };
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
};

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

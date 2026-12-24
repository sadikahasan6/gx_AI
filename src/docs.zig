//! Lightweight document memory for gx_ai (rule 3: external indexed memory).
//!
//! Loads plain-text/markdown files as chunks and retrieves the most relevant
//! chunks for a question using simple lexical overlap. No model training.

const std = @import("std");

pub const Chunk = struct {
    source: []const u8,
    text: []const u8,
};

pub const Hit = struct {
    chunk: Chunk,
    score: f64,
};

pub const Store = struct {
    chunks: []Chunk,

    pub fn empty() Store {
        return .{ .chunks = &.{} };
    }

    pub fn deinit(self: *Store, allocator: std.mem.Allocator) void {
        for (self.chunks) |c| {
            allocator.free(c.source);
            allocator.free(c.text);
        }
        allocator.free(self.chunks);
        self.chunks = &.{};
    }
};

pub fn loadPath(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Store {
    var list: std.ArrayList(Chunk) = .empty;
    errdefer {
        for (list.items) |c| {
            allocator.free(c.source);
            allocator.free(c.text);
        }
        list.deinit(allocator);
    }
    loadPathInner(allocator, io, path, &list) catch |err| {
        // Missing docs dir is not fatal.
        if (err == error.FileNotFound or err == error.NotDir) return Store.empty();
        return err;
    };
    return .{ .chunks = try list.toOwnedSlice(allocator) };
}

fn loadPathInner(allocator: std.mem.Allocator, io: std.Io, path: []const u8, out: *std.ArrayList(Chunk)) !void {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch {
        try loadFile(allocator, io, path, out);
        return;
    };
    defer dir.close(io);

    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!isDocFile(entry.name)) continue;
        try names.append(allocator, try allocator.dupe(u8, entry.name));
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);
    for (names.items) |name| {
        const full = try std.fs.path.join(allocator, &.{ path, name });
        defer allocator.free(full);
        try loadFile(allocator, io, full, out);
    }
}

fn isDocFile(name: []const u8) bool {
    const ext = std.fs.path.extension(name);
    return std.mem.eql(u8, ext, ".txt") or std.mem.eql(u8, ext, ".md") or std.mem.eql(u8, ext, ".markdown");
}

fn loadFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, out: *std.ArrayList(Chunk)) !void {
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024)) catch return;
    defer allocator.free(data);
    try splitChunks(allocator, path, data, out);
}

fn splitChunks(allocator: std.mem.Allocator, source: []const u8, data: []const u8, out: *std.ArrayList(Chunk)) !void {
    var start: usize = 0;
    var i: usize = 0;
    while (i <= data.len) {
        const at_end = i == data.len;
        const is_sep = at_end or (data[i] == '\n' and (i + 1 == data.len or data[i + 1] == '\n'));
        if (!is_sep) {
            i += 1;
            continue;
        }
        const raw = data[start..i];
        try pushChunk(allocator, source, raw, out);
        // skip blank lines
        i += 1;
        while (i < data.len and data[i] == '\n') i += 1;
        start = i;
    }
}

fn pushChunk(allocator: std.mem.Allocator, source: []const u8, raw: []const u8, out: *std.ArrayList(Chunk)) !void {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len < 20) return;
    // Skip very large chunks by slicing to a reasonable limit at a boundary.
    var text = trimmed;
    if (text.len > 1200) {
        var end: usize = 1200;
        while (end > 0 and text[end] != ' ' and text[end] != '\n') end -= 1;
        if (end < 200) end = 1200;
        text = std.mem.trim(u8, text[0..end], " \t\r\n");
    }
    try out.append(allocator, .{
        .source = try allocator.dupe(u8, source),
        .text = try allocator.dupe(u8, text),
    });
}

pub fn retrieve(allocator: std.mem.Allocator, store: *const Store, question: []const u8, top_k: usize) ![]Hit {
    if (store.chunks.len == 0 or top_k == 0) return try allocator.alloc(Hit, 0);
    var terms_buf: [32][]const u8 = undefined;
    const terms = tokenizeTerms(question, &terms_buf);
    if (terms.len == 0) return try allocator.alloc(Hit, 0);

    var hits: std.ArrayList(Hit) = .empty;
    errdefer hits.deinit(allocator);
    for (store.chunks) |chunk| {
        const score = lexicalScore(chunk.text, terms);
        if (score < 0.15) continue;
        try hits.append(allocator, .{ .chunk = chunk, .score = score });
    }
    std.mem.sort(Hit, hits.items, {}, struct {
        fn lessThan(_: void, a: Hit, b: Hit) bool {
            return a.score > b.score;
        }
    }.lessThan);
    const n = @min(top_k, hits.items.len);
    hits.shrinkRetainingCapacity(n);
    return hits.toOwnedSlice(allocator);
}

fn tokenizeTerms(question: []const u8, buf: *[32][]const u8) []const []const u8 {
    var n: usize = 0;
    var it = std.mem.tokenizeAny(u8, question, " \t\r\n.,!?;:'\"()[]{}<>/\\-_|");
    while (it.next()) |word| {
        if (n >= buf.len) break;
        if (word.len < 2) continue;
        if (isStopWord(word)) continue;
        buf[n] = word;
        n += 1;
    }
    return buf[0..n];
}

fn isStopWord(word: []const u8) bool {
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

fn lexicalScore(text: []const u8, terms: []const []const u8) f64 {
    if (terms.len == 0) return 0;
    var hits: f64 = 0;
    for (terms) |term| {
        if (containsToken(text, term)) hits += 1;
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

/// Format top hits as a compact context block for an LM prompt.
pub fn formatContext(allocator: std.mem.Allocator, hits: []const Hit) ![]const u8 {
    if (hits.len == 0) return try allocator.dupe(u8, "");
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (hits) |hit| {
        try out.appendSlice(allocator, "- ");
        try out.appendSlice(allocator, hit.chunk.text);
        try out.appendSlice(allocator, "\n");
    }
    return out.toOwnedSlice(allocator);
}

test "docs retrieve finds relevant chunk" {
    const alloc = std.testing.allocator;
    var list: std.ArrayList(Chunk) = .empty;
    defer {
        for (list.items) |c| { alloc.free(c.source); alloc.free(c.text); }
        list.deinit(alloc);
    }
    try pushChunk(alloc, "notes.txt", "Zig is a general-purpose programming language.", &list);
    try pushChunk(alloc, "notes.txt", "Bananas are yellow fruit.", &list);
    var store = Store{ .chunks = try list.toOwnedSlice(alloc) };
    defer store.deinit(alloc);

    const hits = try retrieve(alloc, &store, "What is Zig programming language?", 3);
    defer alloc.free(hits);
    try std.testing.expect(hits.len >= 1);
    try std.testing.expect(std.mem.indexOf(u8, hits[0].chunk.text, "Zig") != null);
}

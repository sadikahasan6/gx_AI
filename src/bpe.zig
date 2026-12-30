const std = @import("std");

/// Very small byte-pair encoding tokenizer.
/// Starts from 256 byte tokens, then learns merge rules from text.
pub const BpeTokenizer = struct {
    allocator: std.mem.Allocator,
    // merge pair -> new token id
    merges: std.ArrayList(Merge),
    // token id -> bytes
    vocab: std.ArrayList([]u8),

    pub const Merge = struct { a: u32, b: u32 };

    pub fn init(allocator: std.mem.Allocator) !BpeTokenizer {
        var vocab = std.ArrayList([]u8).empty;
        errdefer {
            for (vocab.items) |b| allocator.free(b);
            vocab.deinit(allocator);
        }
        for (0..256) |i| {
            const b = try allocator.alloc(u8, 1);
            b[0] = @intCast(i);
            try vocab.append(allocator, b);
        }
        return .{ .allocator = allocator, .merges = .empty, .vocab = vocab };
    }

    pub fn deinit(self: *BpeTokenizer) void {
        for (self.vocab.items) |b| self.allocator.free(b);
        self.vocab.deinit(self.allocator);
        self.merges.deinit(self.allocator);
    }

    pub fn vocabSize(self: *const BpeTokenizer) usize {
        return self.vocab.items.len;
    }

    /// Number of original bytes represented by one token id.
    pub fn tokenByteLen(self: *const BpeTokenizer, token: u16) usize {
        const idx: usize = token;
        if (idx >= self.vocab.items.len) return 1;
        return self.vocab.items[idx].len;
    }

    /// Maximum number of bytes used to learn merges. Larger corpora are
    /// sampled evenly across the input so BPE training stays bounded in RAM
    /// and time (encoding still covers the full corpus).
    pub const max_train_bytes: usize = 2 * 1024 * 1024;

    pub fn train(self: *BpeTokenizer, text: []const u8, max_vocab: usize) !void {
        if (max_vocab <= 256 or text.len < 2) return;
        // Use a freeing allocator for intermediates; callers may pass an arena.
        const alloc = std.heap.smp_allocator;

        // Sample evenly spaced chunks from large corpora so the pair-count map
        // and id array stay small.
        var sample_buf: ?[]u8 = null;
        defer if (sample_buf) |buf| alloc.free(buf);
        var train_text = text;
        if (text.len > max_train_bytes) {
            const buf = try alloc.alloc(u8, max_train_bytes);
            sample_buf = buf;
            const chunks: usize = 32;
            const chunk: usize = max_train_bytes / chunks;
            for (0..chunks) |ci| {
                const max_off = text.len - chunk;
                const src_off = (max_off / (chunks - 1)) * ci;
                @memcpy(buf[ci * chunk .. (ci + 1) * chunk], text[src_off .. src_off + chunk]);
            }
            train_text = buf;
        }

        // Token sequence, compacted in place as merges are applied.
        var ids = try alloc.alloc(u32, train_text.len);
        defer alloc.free(ids);
        for (train_text, 0..) |b, i| ids[i] = b;
        var n: usize = train_text.len;

        // Pair counts, maintained incrementally so we never rescan the whole
        // sequence just to find the most frequent pair.
        var counts = std.AutoHashMap(Merge, usize).init(alloc);
        defer counts.deinit();

        var i: usize = 0;
        while (i + 1 < n) : (i += 1) {
            const p = BpeTokenizer.Merge{ .a = ids[i], .b = ids[i + 1] };
            const gop = try counts.getOrPut(p);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
        }

        while (self.vocab.items.len < max_vocab and n >= 2) {
            // Pick the pair with the highest count (ties broken arbitrarily).
            var best: ?BpeTokenizer.Merge = null;
            var best_count: usize = 1;
            var cit = counts.iterator();
            while (cit.next()) |entry| {
                if (entry.value_ptr.* > best_count) {
                    best_count = entry.value_ptr.*;
                    best = entry.key_ptr.*;
                }
            }
            const pair = best orelse break;

            const new_id: u32 = @intCast(self.vocab.items.len);
            try self.merges.append(self.allocator, .{ .a = pair.a, .b = pair.b });
            const merged = try std.mem.concat(self.allocator, u8, &.{ self.vocab.items[pair.a], self.vocab.items[pair.b] });
            try self.vocab.append(self.allocator, merged);

            // Apply the merge in place, updating neighbor pair counts.
            var write: usize = 0;
            var j: usize = 0;
            while (j < n) {
                if (j + 1 < n and ids[j] == pair.a and ids[j + 1] == pair.b) {
                    if (write > 0) {
                        const left = ids[write - 1];
                        decCount(&counts, Merge{ .a = left, .b = pair.a });
                        try incCount(&counts, Merge{ .a = left, .b = new_id });
                    }
                    if (j + 2 < n) {
                        const right = ids[j + 2];
                        decCount(&counts, Merge{ .a = pair.b, .b = right });
                        try incCount(&counts, Merge{ .a = new_id, .b = right });
                    }
                    decCount(&counts, pair);
                    ids[write] = new_id;
                    write += 1;
                    j += 2;
                } else {
                    ids[write] = ids[j];
                    write += 1;
                    j += 1;
                }
            }
            n = write;
        }
    }

    fn incCount(counts: *std.AutoHashMap(Merge, usize), pair: Merge) !void {
        const gop = try counts.getOrPut(pair);
        if (!gop.found_existing) gop.value_ptr.* = 0;
        gop.value_ptr.* += 1;
    }

    fn decCount(counts: *std.AutoHashMap(Merge, usize), pair: Merge) void {
        if (counts.getPtr(pair)) |v| {
            if (v.* <= 1) {
                _ = counts.remove(pair);
            } else {
                v.* -= 1;
            }
        }
    }

    /// Encode text using greedy longest-match over the learned vocabulary.
    /// This is O(text length * max token length) and needs memory proportional
    /// to the output instead of one full pass per merge rule, so it scales to
    /// large corpora while round-tripping exactly through `decode`.
    pub fn encode(self: *const BpeTokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u16 {
        // Build a trie of vocabulary bytes: edge key = (node << 8) | byte.
        var edges = std.AutoHashMap(u64, u32).init(allocator);
        defer edges.deinit();
        var terminal = std.AutoHashMap(u32, u32).init(allocator);
        defer terminal.deinit();
        var node_count: u32 = 1; // 0 is the root
        for (self.vocab.items, 0..) |token_bytes, token_id| {
            if (token_bytes.len == 0) continue;
            var node: u32 = 0;
            for (token_bytes) |byte| {
                const key = (@as(u64, node) << 8) | byte;
                if (edges.get(key)) |next| {
                    node = next;
                } else {
                    const next = node_count;
                    node_count += 1;
                    try edges.put(key, next);
                    node = next;
                }
            }
            const id: u32 = @intCast(token_id);
            if (!terminal.contains(node)) try terminal.put(node, id);
        }

        var out = std.ArrayList(u16).empty;
        errdefer out.deinit(allocator);
        var pos: usize = 0;
        while (pos < text.len) {
            var node: u32 = 0;
            var best_len: usize = 0;
            var best_id: u32 = text[pos];
            var j = pos;
            while (j < text.len) : (j += 1) {
                const key = (@as(u64, node) << 8) | text[j];
                node = edges.get(key) orelse break;
                if (terminal.get(node)) |tid| {
                    best_len = j - pos + 1;
                    best_id = tid;
                }
            }
            if (best_len == 0) {
                best_len = 1;
                best_id = text[pos];
            }
            if (best_id > std.math.maxInt(u16)) return error.TokenTooLarge;
            try out.append(allocator, @intCast(best_id));
            pos += best_len;
        }
        return out.toOwnedSlice(allocator);
    }

    pub fn decode(self: *const BpeTokenizer, allocator: std.mem.Allocator, tokens: []const u16) ![]u8 {
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        for (tokens) |t| {
            if (t >= self.vocab.items.len) return error.InvalidToken;
            try out.appendSlice(allocator, self.vocab.items[t]);
        }
        return out.toOwnedSlice(allocator);
    }

    pub fn save(self: *const BpeTokenizer, io: std.Io, path: []const u8) !void {
        var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
        defer file.close(io);
        var buffer: [4096]u8 = undefined;
        var fw = file.writer(io, &buffer);
        try self.saveToWriter(&fw.interface);
        try fw.interface.flush();
    }

    pub fn saveToWriter(self: *const BpeTokenizer, w: *std.Io.Writer) !void {
        if (self.merges.items.len > std.math.maxInt(u32)) return error.TooManyMerges;
        try w.writeAll("GXBPEv1\x00");
        try writeU32(w, @intCast(self.merges.items.len));
        for (self.merges.items) |m| {
            try writeU32(w, m.a);
            try writeU32(w, m.b);
        }
    }

    pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !BpeTokenizer {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(data);
        return loadFromBytes(allocator, data);
    }

    pub fn loadFromBytes(allocator: std.mem.Allocator, data: []const u8) !BpeTokenizer {
        if (data.len < 12 or !std.mem.eql(u8, data[0..8], "GXBPEv1\x00")) return error.InvalidFile;
        const count = std.mem.readInt(u32, data[8..12], .little);
        if (256 + @as(usize, count) > std.math.maxInt(u16) + 1) return error.InvalidFile;
        var tok = try BpeTokenizer.init(allocator);
        errdefer tok.deinit();
        var off: usize = 12;
        for (0..count) |_| {
            const end = std.math.add(usize, off, 8) catch return error.InvalidFile;
            if (end > data.len) return error.InvalidFile;
            const a = std.mem.readInt(u32, data[off..][0..4], .little);
            const b = std.mem.readInt(u32, data[off + 4 ..][0..4], .little);
            off = end;
            if (a >= tok.vocab.items.len or b >= tok.vocab.items.len) return error.InvalidFile;
            const merged = try std.mem.concat(allocator, u8, &.{ tok.vocab.items[a], tok.vocab.items[b] });
            try tok.vocab.append(allocator, merged);
            try tok.merges.append(allocator, .{ .a = a, .b = b });
        }
        if (off != data.len) return error.InvalidFile;
        return tok;
    }
};

fn writeU32(w: *std.Io.Writer, v: u32) !void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, v, .little);
    try w.writeAll(&bytes);
}

test "bpe train encode decode and serialization round trip" {
    const allocator = std.testing.allocator;
    var tok = try BpeTokenizer.init(allocator);
    defer tok.deinit();
    try tok.train("banana banana bandana banana", 262);
    try std.testing.expect(tok.vocabSize() > 256);

    const enc = try tok.encode(allocator, "banana");
    defer allocator.free(enc);
    try std.testing.expect(enc.len < "banana".len);

    const dec = try tok.decode(allocator, enc);
    defer allocator.free(dec);
    try std.testing.expectEqualStrings("banana", dec);

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try tok.saveToWriter(&out.writer);

    var loaded = try BpeTokenizer.loadFromBytes(allocator, out.written());
    defer loaded.deinit();
    try std.testing.expectEqual(tok.vocabSize(), loaded.vocabSize());
    const dec2 = try loaded.decode(allocator, enc);
    defer allocator.free(dec2);
    try std.testing.expectEqualStrings("banana", dec2);

    try std.testing.expectError(error.InvalidFile, BpeTokenizer.loadFromBytes(allocator, "bad"));
}

test "bpe encode scales to long text and round-trips" {
    const allocator = std.testing.allocator;
    var tok = try BpeTokenizer.init(allocator);
    defer tok.deinit();
    try tok.train("banana banana bandana banana", 280);

    const pattern = "banana bandana banana ";
    const big = try allocator.alloc(u8, 120_000);
    defer allocator.free(big);
    for (big, 0..) |*b, i| b.* = pattern[i % pattern.len];

    const enc = try tok.encode(allocator, big);
    defer allocator.free(enc);
    try std.testing.expect(enc.len < big.len / 2);

    const dec = try tok.decode(allocator, enc);
    defer allocator.free(dec);
    try std.testing.expectEqualStrings(big, dec);
}


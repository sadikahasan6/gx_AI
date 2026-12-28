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

    pub fn train(self: *BpeTokenizer, text: []const u8, max_vocab: usize) !void {
        if (max_vocab <= 256 or text.len < 2) return;
        // Use a freeing allocator for intermediates; callers may pass an arena.
        const alloc = std.heap.smp_allocator;

        // Token sequence, compacted in place as merges are applied.
        var ids = try alloc.alloc(u32, text.len);
        defer alloc.free(ids);
        for (text, 0..) |b, i| ids[i] = b;
        var n: usize = text.len;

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

    pub fn encode(self: *const BpeTokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u16 {
        var ids = std.ArrayList(u32).empty;
        defer ids.deinit(allocator);
        for (text) |b| try ids.append(allocator, b);

        for (self.merges.items, 0..) |m, mi| {
            const new_id: u32 = @intCast(256 + mi);
            var out = std.ArrayList(u32).empty;
            defer out.deinit(allocator);
            var i: usize = 0;
            while (i < ids.items.len) {
                if (i + 1 < ids.items.len and ids.items[i] == m.a and ids.items[i + 1] == m.b) {
                    try out.append(allocator, new_id);
                    i += 2;
                } else {
                    try out.append(allocator, ids.items[i]);
                    i += 1;
                }
            }
            std.mem.swap(std.ArrayList(u32), &ids, &out);
        }

        const out = try allocator.alloc(u16, ids.items.len);
        for (ids.items, 0..) |id, idx| {
            if (id > std.math.maxInt(u16)) return error.TokenTooLarge;
            out[idx] = @intCast(id);
        }
        return out;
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


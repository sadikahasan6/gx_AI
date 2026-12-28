//! Virtual trinary machine for AI math.
//!
//! A trit is -1, 0, or +1. The module keeps three matrix paths:
//!   - Pure trit path: weights and inputs are stored in two bit planes
//!     (positive, negative), one bit per trit per plane. Dense math is then
//!     Boolean at the bit level:
//!       trit x trit: dot = popcount(Wp & Xp) + popcount(Wn & Xn)
//!                      - popcount(Wp & Xn) - popcount(Wn & Xp)
//!   - Ternary int8 activation path (used by LM inference): ternary weights
//!     are cached row-major as i8 values and multiplied against int8
//!     activations with a vectorized dot product. Int8 activations keep much
//!     more quality than trit activations.
//!   - Octal int8 activation path: eight signed weight levels (-4..3) use the
//!     same row-major int8 vector dot product.

const std = @import("std");

pub const Trit = enum(i8) { neg = -1, zero = 0, pos = 1 };

fn setBit(words: []u64, index: usize, value: bool) void {
    if (!value) return;
    words[index / 64] |= @as(u64, 1) << @intCast(index % 64);
}

fn tritBit(words: []const u64, index: usize) bool {
    return (words[index / 64] >> @intCast(index % 64)) & 1 == 1;
}

fn wordsFor(len: usize) usize {
    return (len + 63) / 64;
}

fn absMax(values: []const f64) f64 {
    var m: f64 = 0;
    for (values) |v| m = @max(m, @abs(v));
    return m;
}

fn meanAbs(values: []const f64) f64 {
    if (values.len == 0) return 0;
    var sum: f64 = 0;
    for (values) |v| sum += @abs(v);
    return sum / @as(f64, @floatFromInt(values.len));
}

/// A trit vector packed as two bit planes.
pub const TritVec = struct {
    len: usize,
    words: usize,
    pos: []u64,
    neg: []u64,
    scale: f64,

    pub fn fromTrits(allocator: std.mem.Allocator, trits: []const Trit) !TritVec {
        const words = wordsFor(trits.len);
        const pos = try allocator.alloc(u64, words);
        errdefer allocator.free(pos);
        const neg = try allocator.alloc(u64, words);
        errdefer allocator.free(neg);
        @memset(pos, 0);
        @memset(neg, 0);
        for (trits, 0..) |t, i| {
            if (t == .pos) setBit(pos, i, true) else if (t == .neg) setBit(neg, i, true);
        }
        return .{ .len = trits.len, .words = words, .pos = pos, .neg = neg, .scale = 1.0 };
    }

    /// Quantize floats to trits: values above max/3 become +1, below -max/3
    /// become -1, the rest become 0. The scale is the max absolute value.
    pub fn fromFloats(allocator: std.mem.Allocator, values: []const f64) !TritVec {
        const words = wordsFor(values.len);
        const pos = try allocator.alloc(u64, words);
        errdefer allocator.free(pos);
        const neg = try allocator.alloc(u64, words);
        errdefer allocator.free(neg);
        @memset(pos, 0);
        @memset(neg, 0);
        const m = absMax(values);
        if (m > 0) {
            const cut = m / 3.0;
            for (values, 0..) |v, i| {
                if (v > cut) setBit(pos, i, true) else if (v < -cut) setBit(neg, i, true);
            }
        }
        return .{ .len = values.len, .words = words, .pos = pos, .neg = neg, .scale = m };
    }

    pub fn deinit(self: *TritVec, allocator: std.mem.Allocator) void {
        allocator.free(self.pos);
        allocator.free(self.neg);
        self.* = undefined;
    }

    pub fn at(self: *const TritVec, index: usize) Trit {
        if (tritBit(self.pos, index)) return .pos;
        if (tritBit(self.neg, index)) return .neg;
        return .zero;
    }

    /// Exact integer dot product: sum of trit[i] * other[i].
    pub fn dot(self: *const TritVec, other: *const TritVec) i64 {
        std.debug.assert(self.len == other.len);
        var c0: u32 = 0;
        var c1: u32 = 0;
        for (0..self.words) |w| {
            c0 += @popCount(self.pos[w] & other.pos[w]) + @popCount(self.neg[w] & other.neg[w]);
            c1 += @popCount(self.pos[w] & other.neg[w]) + @popCount(self.neg[w] & other.pos[w]);
        }
        return @as(i64, c0) - @as(i64, c1);
    }
};

/// A trit matrix stored row-major by output row (rows x cols).
pub const TritMat = struct {
    rows: usize,
    cols: usize,
    words: usize,
    pos: []u64,
    neg: []u64,
    rows_i8: []i8,
    scales: []f64,

    /// `values` is row-major [rows][cols] floats. Each row is quantized to
    /// trits with its own scale (row max absolute value).
    pub fn fromFloats(allocator: std.mem.Allocator, values: []const f64, rows: usize, cols: usize) !TritMat {
        std.debug.assert(values.len == rows * cols);
        const words = wordsFor(cols);
        const pos = try allocator.alloc(u64, rows * words);
        errdefer allocator.free(pos);
        const neg = try allocator.alloc(u64, rows * words);
        errdefer allocator.free(neg);
        const rows_i8 = try allocator.alloc(i8, rows * cols);
        errdefer allocator.free(rows_i8);
        const scales = try allocator.alloc(f64, rows);
        errdefer allocator.free(scales);
        @memset(pos, 0);
        @memset(neg, 0);
        @memset(rows_i8, 0);
        for (0..rows) |r| {
            const row = values[r * cols .. (r + 1) * cols];
            const m = absMax(row);
            scales[r] = m;
            if (m <= 0) continue;
            const cut = m / 3.0;
            for (row, 0..) |v, c| {
                if (v > cut) {
                    setBit(pos[r * words .. (r + 1) * words], c, true);
                    rows_i8[r * cols + c] = 1;
                } else if (v < -cut) {
                    setBit(neg[r * words .. (r + 1) * words], c, true);
                    rows_i8[r * cols + c] = -1;
                }
            }
        }
        return .{ .rows = rows, .cols = cols, .words = words, .pos = pos, .neg = neg, .rows_i8 = rows_i8, .scales = scales };
    }

    pub fn deinit(self: *TritMat, allocator: std.mem.Allocator) void {
        allocator.free(self.pos);
        allocator.free(self.neg);
        allocator.free(self.rows_i8);
        allocator.free(self.scales);
        self.* = undefined;
    }

    pub fn at(self: *const TritMat, row: usize, col: usize) Trit {
        const off = row * self.words;
        if (tritBit(self.pos[off .. off + self.words], col)) return .pos;
        if (tritBit(self.neg[off .. off + self.words], col)) return .neg;
        return .zero;
    }

    fn rowDot(self: *const TritMat, r: usize, x: *const TritVec) i64 {
        const rp = self.pos[r * self.words .. (r + 1) * self.words];
        const rn = self.neg[r * self.words .. (r + 1) * self.words];
        var c0: u32 = 0;
        var c1: u32 = 0;
        for (0..self.words) |w| {
            c0 += @popCount(rp[w] & x.pos[w]) + @popCount(rn[w] & x.neg[w]);
            c1 += @popCount(rp[w] & x.neg[w]) + @popCount(rn[w] & x.pos[w]);
        }
        return @as(i64, c0) - @as(i64, c1);
    }

    /// Exact integer matrix-vector product: out[r] = sum_c trit(r,c) * x[c].
    pub fn matvecInt(self: *const TritMat, x: *const TritVec, out: []i64) void {
        std.debug.assert(x.len == self.cols);
        std.debug.assert(out.len >= self.rows);
        for (0..self.rows) |r| out[r] = self.rowDot(r, x);
    }

    /// Dequantized dense layer on the virtual trinary machine:
    /// out[r] = (integer dot) * row_scale * x.scale.
    pub fn matvec(self: *const TritMat, x: *const TritVec, out: []f64) void {
        std.debug.assert(x.len == self.cols);
        std.debug.assert(out.len >= self.rows);
        for (0..self.rows) |r| {
            out[r] = @as(f64, @floatFromInt(self.rowDot(r, x))) * self.scales[r] * x.scale;
        }
    }

    /// Max columns for the int8 activation kernel input buffer.
    pub const max_int8_cols = 64 * 64;

    /// Dense layer with int8 activations and ternary weights.
    /// `xq` holds signed int8 activations (-127..127); `x_scale` is the
    /// dequantization scale (row max abs / 127). Uses the vectorized row-major
    /// i8 cache for speed. out[r] = dot * row_scale * x_scale.
    pub fn matvecInt8(self: *const TritMat, xq: []const i8, x_scale: f64, out: []f64) void {
        matvecI8Rows(self.rows_i8, self.scales, xq, x_scale, out, self.rows, self.cols);
    }
};

pub fn matvecI8Rows(
    weights: []const i8,
    scales: []const f64,
    xq: []const i8,
    x_scale: f64,
    out: []f64,
    rows: usize,
    cols: usize,
) void {
    std.debug.assert(xq.len == cols);
    std.debug.assert(out.len >= rows);
    const V = 8;
    const Vi32 = @Vector(V, i32);
    for (0..rows) |r| {
        const row = weights[r * cols .. (r + 1) * cols];
        var accv: Vi32 = @splat(0);
        var i: usize = 0;
        while (i + V <= cols) : (i += V) {
            const wv: @Vector(V, i8) = row[i..][0..V].*;
            const xv: @Vector(V, i8) = xq[i..][0..V].*;
            accv +%= @as(Vi32, @intCast(wv)) *% @as(Vi32, @intCast(xv));
        }
        var dot: i64 = @reduce(.Add, accv);
        while (i < cols) : (i += 1) dot += @as(i64, row[i]) * @as(i64, xq[i]);
        out[r] = @as(f64, @floatFromInt(dot)) * scales[r] * x_scale;
    }
}

/// An 8-level (octal) matrix stored row-major as signed int8 codes (-4..3).
/// Each row has one scale: row max abs / 4.
pub const OctMat = struct {
    rows: usize,
    cols: usize,
    rows_i8: []i8,
    scales: []f64,

    pub fn fromFloats(allocator: std.mem.Allocator, values: []const f64, rows: usize, cols: usize) !OctMat {
        std.debug.assert(values.len == rows * cols);
        const rows_i8 = try allocator.alloc(i8, rows * cols);
        errdefer allocator.free(rows_i8);
        const scales = try allocator.alloc(f64, rows);
        errdefer allocator.free(scales);
        for (0..rows) |r| {
            const row = values[r * cols .. (r + 1) * cols];
            const m = absMax(row);
            scales[r] = m / 4.0;
            if (m <= 0) {
                @memset(rows_i8[r * cols .. (r + 1) * cols], 0);
                continue;
            }
            for (row, 0..) |v, c| {
                const q = @round(v / scales[r]);
                rows_i8[r * cols + c] = @intFromFloat(@max(-4.0, @min(3.0, q)));
            }
        }
        return .{ .rows = rows, .cols = cols, .rows_i8 = rows_i8, .scales = scales };
    }

    pub fn deinit(self: *OctMat, allocator: std.mem.Allocator) void {
        allocator.free(self.rows_i8);
        allocator.free(self.scales);
        self.* = undefined;
    }

    pub fn at(self: *const OctMat, row: usize, col: usize) i8 {
        return self.rows_i8[row * self.cols + col];
    }

    pub fn matvecInt8(self: *const OctMat, xq: []const i8, x_scale: f64, out: []f64) void {
        matvecI8Rows(self.rows_i8, self.scales, xq, x_scale, out, self.rows, self.cols);
    }
};

/// A 2-level (binary) matrix stored row-major as signed int8 codes (-1/+1).
/// Each row has one scale: row mean absolute value. Uses the same vectorized
/// int8 row-dot kernel as ternary and octal weights.
pub const BinMat = struct {
    rows: usize,
    cols: usize,
    rows_i8: []i8,
    scales: []f64,

    pub fn fromFloats(allocator: std.mem.Allocator, values: []const f64, rows: usize, cols: usize) !BinMat {
        std.debug.assert(values.len == rows * cols);
        const rows_i8 = try allocator.alloc(i8, rows * cols);
        errdefer allocator.free(rows_i8);
        const scales = try allocator.alloc(f64, rows);
        errdefer allocator.free(scales);
        for (0..rows) |r| {
            const row = values[r * cols .. (r + 1) * cols];
            const m = meanAbs(row);
            scales[r] = m;
            if (m <= 0) {
                @memset(rows_i8[r * cols .. (r + 1) * cols], 0);
                continue;
            }
            for (row, 0..) |v, c| {
                rows_i8[r * cols + c] = if (v >= 0) 1 else -1;
            }
        }
        return .{ .rows = rows, .cols = cols, .rows_i8 = rows_i8, .scales = scales };
    }

    pub fn deinit(self: *BinMat, allocator: std.mem.Allocator) void {
        allocator.free(self.rows_i8);
        allocator.free(self.scales);
        self.* = undefined;
    }

    pub fn at(self: *const BinMat, row: usize, col: usize) i8 {
        return self.rows_i8[row * self.cols + col];
    }

    pub fn matvecInt8(self: *const BinMat, xq: []const i8, x_scale: f64, out: []f64) void {
        matvecI8Rows(self.rows_i8, self.scales, xq, x_scale, out, self.rows, self.cols);
    }
};

fn refDot(a: []const Trit, b: []const Trit) i64 {
    var s: i64 = 0;
    for (a, b) |x, y| s += @as(i64, @intFromEnum(x)) * @as(i64, @intFromEnum(y));
    return s;
}

test "trinary dot uses Boolean bit planes correctly" {
    const alloc = std.testing.allocator;
    for ([_]usize{ 0, 1, 7, 63, 64, 65, 130 }) |n| {
        const a = try alloc.alloc(Trit, n);
        defer alloc.free(a);
        const b = try alloc.alloc(Trit, n);
        defer alloc.free(b);
        for (0..n) |i| {
            const ta: i8 = @as(i8, @intCast((i * 5 + 1) % 3)) - 1;
            const tb: i8 = @as(i8, @intCast((i * 7 + 2) % 3)) - 1;
            a[i] = @enumFromInt(ta);
            b[i] = @enumFromInt(tb);
        }
        var va = try TritVec.fromTrits(alloc, a);
        defer va.deinit(alloc);
        var vb = try TritVec.fromTrits(alloc, b);
        defer vb.deinit(alloc);
        try std.testing.expectEqual(refDot(a, b), va.dot(&vb));
        for (0..n) |i| {
            try std.testing.expectEqual(a[i], va.at(i));
            try std.testing.expectEqual(b[i], vb.at(i));
        }
    }
}

test "trinary matrix-vector multiply matches scalar reference" {
    const alloc = std.testing.allocator;
    const rows = 7;
    const cols = 130;
    const w = try alloc.alloc(Trit, rows * cols);
    defer alloc.free(w);
    const x = try alloc.alloc(Trit, cols);
    defer alloc.free(x);
    const vals = try alloc.alloc(f64, rows * cols);
    defer alloc.free(vals);
    for (w, 0..) |*t, i| {
        const tw: i8 = @as(i8, @intCast((i * 11 + 4) % 3)) - 1;
        t.* = @enumFromInt(tw);
    }
    for (x, 0..) |*t, i| {
        const tx: i8 = @as(i8, @intCast((i * 13 + 5) % 3)) - 1;
        t.* = @enumFromInt(tx);
    }
    for (w, vals) |t, *v| v.* = @floatFromInt(@intFromEnum(t));
    var vx = try TritVec.fromTrits(alloc, x);
    defer vx.deinit(alloc);
    var mat = try TritMat.fromFloats(alloc, vals, rows, cols);
    defer mat.deinit(alloc);

    const got_i = try alloc.alloc(i64, rows);
    defer alloc.free(got_i);
    mat.matvecInt(&vx, got_i);
    const got_f = try alloc.alloc(f64, rows);
    defer alloc.free(got_f);
    mat.matvec(&vx, got_f);
    for (0..rows) |r| {
        try std.testing.expectEqual(refDot(w[r * cols .. (r + 1) * cols], x), got_i[r]);
        // All row values are -1, 0, or +1, so row scale is 1.0.
        try std.testing.expectEqual(@as(f64, 1.0), mat.scales[r]);
        try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(got_i[r])), got_f[r], 1e-9);
        for (0..cols) |c| try std.testing.expectEqual(w[r * cols + c], mat.at(r, c));
    }
}

test "trinary float quantization thresholds" {
    const alloc = std.testing.allocator;
    const vals = [_]f64{ 1.0, 0.1, -0.9, 0.0, 0.5, -0.2 };
    var v = try TritVec.fromFloats(alloc, &vals);
    defer v.deinit(alloc);
    try std.testing.expectEqual(@as(f64, 1.0), v.scale);
    try std.testing.expectEqual(Trit.pos, v.at(0));
    try std.testing.expectEqual(Trit.zero, v.at(1));
    try std.testing.expectEqual(Trit.neg, v.at(2));
    try std.testing.expectEqual(Trit.zero, v.at(3));
    try std.testing.expectEqual(Trit.pos, v.at(4));
    try std.testing.expectEqual(Trit.zero, v.at(5));

    // Zero vector: scale 0, all trits 0.
    const zeros = [_]f64{ 0.0, 0.0, 0.0 };
    var z = try TritVec.fromFloats(alloc, &zeros);
    defer z.deinit(alloc);
    try std.testing.expectEqual(@as(f64, 0.0), z.scale);
    try std.testing.expectEqual(Trit.zero, z.at(0));
}

test "trinary weights with int8 activations match scalar reference" {
    const alloc = std.testing.allocator;
    const rows = 5;
    const cols = 130;
    const vals = try alloc.alloc(f64, rows * cols);
    defer alloc.free(vals);
    const w = try alloc.alloc(Trit, rows * cols);
    defer alloc.free(w);
    const xq = try alloc.alloc(i8, cols);
    defer alloc.free(xq);
    for (w, vals, 0..) |*t, *v, i| {
        const tv: i8 = @as(i8, @intCast((i * 7 + 1) % 3)) - 1;
        t.* = @enumFromInt(tv);
        v.* = @floatFromInt(tv);
    }
    for (xq, 0..) |*q, i| {
        const mag: i8 = @intCast((i * 37 + 5) % 127);
        q.* = if (i % 2 == 0) mag else -mag;
    }
    var mat = try TritMat.fromFloats(alloc, vals, rows, cols);
    defer mat.deinit(alloc);
    const got = try alloc.alloc(f64, rows);
    defer alloc.free(got);
    mat.matvecInt8(xq, 0.05, got);
    for (0..rows) |r| {
        var expected: i64 = 0;
        for (0..cols) |c| {
            expected += @as(i64, @intFromEnum(w[r * cols + c])) * @as(i64, xq[c]);
        }
        try std.testing.expectEqual(@as(f64, 1.0), mat.scales[r]);
        try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(expected)) * 0.05, got[r], 1e-12);
    }
}

test "octal float quantization thresholds" {
    const alloc = std.testing.allocator;
    const vals = [_]f64{ 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0 };
    var mat = try OctMat.fromFloats(alloc, &vals, 1, vals.len);
    defer mat.deinit(alloc);
    const expected = [_]i8{ 3, 3, 2, 1, 0, -1, -2, -3, -4 };
    for (expected, 0..) |e, c| try std.testing.expectEqual(e, mat.at(0, c));

    const zeros = [_]f64{ 0.0, 0.0, 0.0 };
    var z = try OctMat.fromFloats(alloc, &zeros, 1, zeros.len);
    defer z.deinit(alloc);
    try std.testing.expectEqual(@as(f64, 0.0), z.scales[0]);
    try std.testing.expectEqual(@as(i8, 0), z.at(0, 0));
}

test "octal weights with int8 activations match scalar reference" {
    const alloc = std.testing.allocator;
    const rows = 5;
    const cols = 130;
    const vals = try alloc.alloc(f64, rows * cols);
    defer alloc.free(vals);
    const xq = try alloc.alloc(i8, cols);
    defer alloc.free(xq);
    for (vals, 0..) |*v, i| {
        const code: i8 = @as(i8, @intCast(i % 8)) - 4;
        v.* = @floatFromInt(code);
    }
    for (xq, 0..) |*q, i| {
        const mag: i8 = @intCast((i * 37 + 5) % 127);
        q.* = if (i % 2 == 0) mag else -mag;
    }
    var mat = try OctMat.fromFloats(alloc, vals, rows, cols);
    defer mat.deinit(alloc);
    const got = try alloc.alloc(f64, rows);
    defer alloc.free(got);
    mat.matvecInt8(xq, 0.05, got);
    for (0..rows) |r| {
        var expected: i64 = 0;
        for (0..cols) |c| {
            expected += @as(i64, mat.at(r, c)) * @as(i64, xq[c]);
        }
        try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(expected)) * mat.scales[r] * 0.05, got[r], 1e-12);
    }
}

test "octal int8 matvec handles large columns without overflow" {
    const alloc = std.testing.allocator;
    const cols = 2048;
    const vals = try alloc.alloc(f64, cols);
    defer alloc.free(vals);
    @memset(vals, 4.0);
    const xq = try alloc.alloc(i8, cols);
    defer alloc.free(xq);
    @memset(xq, 127);
    var mat = try OctMat.fromFloats(alloc, vals, 1, cols);
    defer mat.deinit(alloc);
    const got = try alloc.alloc(f64, 1);
    defer alloc.free(got);
    mat.matvecInt8(xq, 1.0, got);
    try std.testing.expectEqual(@as(f64, 2048.0 * 3.0 * 127.0), got[0]);
}

test "binary float quantization thresholds and mean-abs scale" {
    const alloc = std.testing.allocator;
    const vals = [_]f64{ 2.0, -1.0, 0.0, 4.0 };
    var mat = try BinMat.fromFloats(alloc, &vals, 1, vals.len);
    defer mat.deinit(alloc);
    try std.testing.expectApproxEqAbs(@as(f64, 1.75), mat.scales[0], 1e-12);
    try std.testing.expectEqual(@as(i8, 1), mat.at(0, 0));
    try std.testing.expectEqual(@as(i8, -1), mat.at(0, 1));
    try std.testing.expectEqual(@as(i8, 1), mat.at(0, 2));
    try std.testing.expectEqual(@as(i8, 1), mat.at(0, 3));

    const zeros = [_]f64{ 0.0, 0.0, 0.0 };
    var z = try BinMat.fromFloats(alloc, &zeros, 1, zeros.len);
    defer z.deinit(alloc);
    try std.testing.expectEqual(@as(f64, 0.0), z.scales[0]);
    try std.testing.expectEqual(@as(i8, 0), z.at(0, 0));
}

test "binary weights with int8 activations match scalar reference" {
    const alloc = std.testing.allocator;
    const rows = 5;
    const cols = 130;
    const vals = try alloc.alloc(f64, rows * cols);
    defer alloc.free(vals);
    const xq = try alloc.alloc(i8, cols);
    defer alloc.free(xq);
    for (vals, 0..) |*v, i| {
        v.* = if ((i * 7 + 1) % 2 == 0) 1.5 else -0.5;
    }
    for (xq, 0..) |*q, i| {
        const mag: i8 = @intCast((i * 37 + 5) % 127);
        q.* = if (i % 2 == 0) mag else -mag;
    }
    var mat = try BinMat.fromFloats(alloc, vals, rows, cols);
    defer mat.deinit(alloc);
    const got = try alloc.alloc(f64, rows);
    defer alloc.free(got);
    mat.matvecInt8(xq, 0.05, got);
    for (0..rows) |r| {
        var expected: i64 = 0;
        for (0..cols) |c| {
            expected += @as(i64, mat.at(r, c)) * @as(i64, xq[c]);
        }
        try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(expected)) * mat.scales[r] * 0.05, got[r], 1e-12);
    }
}

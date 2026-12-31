//! A small transformer language model written from scratch in Zig.
//!
//! It predicts the next token from a short window of tokens. The pieces are:
//!   - token and position embeddings
//!   - transformer blocks: layer norm, causal multi-head attention, MLP
//!   - a final layer norm and a linear output layer (logits over tokens)
//!   - next-token cross-entropy loss with manual backpropagation
//!   - Adam optimizer updates
//!   - greedy or sampled text generation
//!   - binary save and load for trained weights
//!
//! Everything uses plain `f64` arrays and needs only the Zig standard library.

const std = @import("std");
const builtin = @import("builtin");
pub const tokenizer = @import("tokenizer.zig");
const trinary = @import("trinary.zig");

pub const Config = struct {
    vocab_size: usize = 256,
    context_len: usize = 32,
    embed_dim: usize = 32,
    n_heads: usize = 4,
    n_layers: usize = 2,
    mlp_dim: usize = 64,
    learning_rate: f64 = 0.003,
    beta1: f64 = 0.9,
    beta2: f64 = 0.999,
    eps: f64 = 1e-8,

    pub fn validate(self: Config) !void {
        if (self.vocab_size == 0 or self.context_len == 0 or self.embed_dim == 0 or
            self.n_heads == 0 or self.n_layers == 0 or self.mlp_dim == 0)
            return error.InvalidConfig;
        if (self.embed_dim % self.n_heads != 0) return error.InvalidConfig;
        if (self.learning_rate <= 0.0) return error.InvalidConfig;
    }
};

const Fill = enum { zeros, ones, random };

/// Worker threads used by the linear layers (1 = single-threaded).
var train_threads: usize = 1;
const max_parallel_threads = 32;
/// Below this many multiply-adds, threading costs more than it saves.
const parallel_work_threshold: usize = 256 * 1024;

pub fn setThreads(n: usize) void {
    train_threads = @max(n, 1);
}

pub fn threadCount() usize {
    return train_threads;
}

/// Split [0, total) into ranges and run `work` on each, in parallel when useful.
fn runRange(comptime Ctx: type, ctx: Ctx, comptime work: fn (Ctx, usize, usize) void, total: usize) void {
    const threads = @min(train_threads, total);
    if (threads <= 1) {
        work(ctx, 0, total);
        return;
    }
    const chunk = (total + threads - 1) / threads;
    var handles: [max_parallel_threads]std.Thread = undefined;
    var spawned: usize = 0;
    var next: usize = chunk;
    while (next < total and spawned < threads - 1 and spawned < handles.len) {
        const end = @min(next + chunk, total);
        if (std.Thread.spawn(.{}, struct {
            fn run(c: Ctx, s: usize, e: usize) void {
                work(c, s, e);
            }
        }.run, .{ ctx, next, end })) |h| {
            handles[spawned] = h;
            spawned += 1;
            next = end;
        } else |_| break;
    }
    work(ctx, 0, @min(chunk, total));
    // If spawning failed, finish the remaining ranges here.
    work(ctx, next, total);
    for (handles[0..spawned]) |h| h.join();
}

/// One trainable tensor plus its gradient and Adam optimizer state.
const Param = struct {
    data: []f64,
    // False when `data` points into memory we do not own (e.g. a read-only
    // mmap). In that case deinit must not free it. grad/m/v are always owned.
    data_owned: bool = true,
    // True when the f64 weight data was freed (packed inference-only model).
    // deinit and parameterCount check this instead of relying on an empty slice.
    data_freed: bool = false,
    grad: []f64,
    m: []f64,
    v: []f64,
    // Optional ternary cache for inference (Rule 1): 2-bit codes + scale.
    ternary_codes: ?[]u8 = null,
    ternary_scale: f64 = 0,
    // Unpacked int8 ternary cache (-1,0,1) for faster integer dot.
    ternary_i8: ?[]i8 = null,
    // Opt-in inference cache: rows stored as trinary bit planes for popcount math.
    trit: ?trinary.TritMat = null,
    // Opt-in inference cache: 8-level octal rows for int8 activation math.
    oct: ?trinary.OctMat = null,
    // Opt-in inference cache: 2-level binary rows for int8 activation math.
    bin: ?trinary.BinMat = null,
    // Opt-in inference cache: 2-bit I2_S-style packed ternary (block scales, bit-shift unpack).
    packed_trit: ?trinary.PackedTritMat = null,
    // Straight-through QAT: effective quantized weights (same layout as data).
    quant: ?[]f64 = null,
    // True zero-copy packed data: raw mmap'd packed bytes for this param (includes
    // scales and bit-packed codes). When set, inference reads directly from these
    // bytes instead of decoded caches. Null for non-packed or heap-cached models.
    packed_bytes: ?[]const u8 = null,
    packed_kind: enum { none, ternary_single, ternary_out, ternary_block, octal_out } = .none,

    fn init(allocator: std.mem.Allocator, len: usize, rng: std.Random, fill: Fill, scale: f64) !Param {
        const data = try allocator.alloc(f64, len);
        errdefer allocator.free(data);
        const grad = try allocator.alloc(f64, len);
        errdefer allocator.free(grad);
        const m = try allocator.alloc(f64, len);
        errdefer allocator.free(m);
        const v = try allocator.alloc(f64, len);
        errdefer allocator.free(v);

        switch (fill) {
            .zeros => @memset(data, 0.0),
            .ones => @memset(data, 1.0),
            .random => for (data) |*value| {
                value.* = (rng.float(f64) - 0.5) * 2.0 * scale;
            },
        }
        @memset(grad, 0.0);
        @memset(m, 0.0);
        @memset(v, 0.0);
        return .{ .data = data, .grad = grad, .m = m, .v = v };
    }

    fn deinit(self: *Param, allocator: std.mem.Allocator) void {
        if (self.data_owned and !self.data_freed) allocator.free(self.data);
        allocator.free(self.grad);
        allocator.free(self.m);
        allocator.free(self.v);
        if (self.ternary_codes) |c| allocator.free(c);
        if (self.ternary_i8) |c| allocator.free(c);
        if (self.trit) |*t| t.deinit(allocator);
        if (self.oct) |*o| o.deinit(allocator);
        if (self.bin) |*b| b.deinit(allocator);
        if (self.packed_trit) |*t| t.deinit(allocator);
        if (self.quant) |q| allocator.free(q);
    }

    fn zeroGrad(self: *Param) void {
        @memset(self.grad, 0.0);
    }

    fn clearInferenceCaches(self: *Param, allocator: std.mem.Allocator) void {
        if (self.trit) |*t| {
            t.deinit(allocator);
            self.trit = null;
        }
        if (self.packed_trit) |*t| {
            t.deinit(allocator);
            self.packed_trit = null;
        }
        if (self.oct) |*o| {
            o.deinit(allocator);
            self.oct = null;
        }
        if (self.bin) |*b| {
            b.deinit(allocator);
            self.bin = null;
        }
    }

    /// Refresh the straight-through trinary copy of the weights. Each output
    /// column is quantized independently: max/3 cutoff, values become
    /// +max, 0, or -max. This matches the inference weight quantization.
    fn refreshQuant(self: *Param, allocator: std.mem.Allocator, in_dim: usize, out_dim: usize) !void {
        if (self.data.len != in_dim * out_dim) return error.InvalidConfig;
        if (self.quant == null or self.quant.?.len != self.data.len) {
            const new_quant = try allocator.alloc(f64, self.data.len);
            if (self.quant) |q| allocator.free(q);
            self.quant = new_quant;
        }
        const dst = self.quant.?;
        for (0..out_dim) |o| {
            var max_abs: f64 = 0.0;
            for (0..in_dim) |i| max_abs = @max(max_abs, @abs(self.data[i * out_dim + o]));
            const cut = max_abs / 3.0;
            for (0..in_dim) |i| {
                const v = self.data[i * out_dim + o];
                dst[i * out_dim + o] = if (v > cut) max_abs else if (v < -cut) -max_abs else 0.0;
            }
        }
    }

    fn clearQuant(self: *Param, allocator: std.mem.Allocator) void {
        if (self.quant) |q| {
            allocator.free(q);
            self.quant = null;
        }
    }

    /// Refresh the straight-through octal copy of the weights. Each output
    /// column is quantized independently to 8 signed levels (-4..3) with
    /// scale max_abs/4.
    fn refreshQuantOctal(self: *Param, allocator: std.mem.Allocator, in_dim: usize, out_dim: usize) !void {
        if (self.data.len != in_dim * out_dim) return error.InvalidConfig;
        if (self.quant == null or self.quant.?.len != self.data.len) {
            const new_quant = try allocator.alloc(f64, self.data.len);
            if (self.quant) |q| allocator.free(q);
            self.quant = new_quant;
        }
        const dst = self.quant.?;
        for (0..out_dim) |o| {
            var max_abs: f64 = 0.0;
            for (0..in_dim) |i| max_abs = @max(max_abs, @abs(self.data[i * out_dim + o]));
            const scale = max_abs / 4.0;
            for (0..in_dim) |i| {
                if (scale <= 0) {
                    dst[i * out_dim + o] = 0.0;
                } else {
                    const q = @max(-4.0, @min(3.0, @round(self.data[i * out_dim + o] / scale)));
                    dst[i * out_dim + o] = q * scale;
                }
            }
        }
    }

    /// Refresh the straight-through binary copy of the weights. Each output
    /// column is quantized to two levels (-scale, +scale) with scale = mean abs.
    fn refreshQuantBinary(self: *Param, allocator: std.mem.Allocator, in_dim: usize, out_dim: usize) !void {
        if (self.data.len != in_dim * out_dim) return error.InvalidConfig;
        if (self.quant == null or self.quant.?.len != self.data.len) {
            const new_quant = try allocator.alloc(f64, self.data.len);
            if (self.quant) |q| allocator.free(q);
            self.quant = new_quant;
        }
        const dst = self.quant.?;
        for (0..out_dim) |o| {
            var sum_abs: f64 = 0.0;
            for (0..in_dim) |i| sum_abs += @abs(self.data[i * out_dim + o]);
            const scale = if (in_dim == 0) 0.0 else sum_abs / @as(f64, @floatFromInt(in_dim));
            for (0..in_dim) |i| {
                const v = self.data[i * out_dim + o];
                dst[i * out_dim + o] = if (scale <= 0) 0.0 else if (v >= 0) scale else -scale;
            }
        }
    }

    /// Build binary rows for inference. Weight data is [in][out]; BinMat stores
    /// rows by output [out][in], so transpose while copying.
    fn buildBin(self: *Param, allocator: std.mem.Allocator, in_dim: usize, out_dim: usize) !void {
        if (self.bin != null) return;
        if (self.data.len != in_dim * out_dim) return error.InvalidConfig;
        const vals = try allocator.alloc(f64, self.data.len);
        defer allocator.free(vals);
        for (0..in_dim) |i| {
            const row = self.data[i * out_dim .. (i + 1) * out_dim];
            for (row, 0..) |v, o| vals[o * in_dim + i] = v;
        }
        self.bin = try trinary.BinMat.fromFloats(allocator, vals, out_dim, in_dim);
    }

    /// Build trinary bit-plane rows for inference. Weight data is [in][out];
    /// TritMat stores rows by output [out][in], so transpose while copying.
    fn buildTrit(self: *Param, allocator: std.mem.Allocator, in_dim: usize, out_dim: usize) !void {
        if (self.trit != null) return;
        if (self.data.len != in_dim * out_dim) return error.InvalidConfig;
        const vals = try allocator.alloc(f64, self.data.len);
        defer allocator.free(vals);
        for (0..in_dim) |i| {
            const row = self.data[i * out_dim .. (i + 1) * out_dim];
            for (row, 0..) |v, o| vals[o * in_dim + i] = v;
        }
        self.trit = try trinary.TritMat.fromFloats(allocator, vals, out_dim, in_dim);
    }

    /// Build I2_S-style 2-bit packed ternary rows for inference. Weight data is
    /// [in][out]; PackedTritMat stores rows by output [out][in], so transpose.
    fn buildPackedTrit(self: *Param, allocator: std.mem.Allocator, in_dim: usize, out_dim: usize, block_size: usize) !void {
        if (self.packed_trit != null) return;
        if (self.data.len != in_dim * out_dim) return error.InvalidConfig;
        const vals = try allocator.alloc(f64, self.data.len);
        defer allocator.free(vals);
        for (0..in_dim) |i| {
            const row = self.data[i * out_dim .. (i + 1) * out_dim];
            for (row, 0..) |v, o| vals[o * in_dim + i] = v;
        }
        self.packed_trit = try trinary.PackedTritMat.fromFloats(allocator, vals, out_dim, in_dim, block_size);
    }

    /// Build octal rows for inference. Weight data is [in][out]; OctMat stores
    /// rows by output [out][in], so transpose while copying.
    fn buildOct(self: *Param, allocator: std.mem.Allocator, in_dim: usize, out_dim: usize) !void {
        if (self.oct != null) return;
        if (self.data.len != in_dim * out_dim) return error.InvalidConfig;
        const vals = try allocator.alloc(f64, self.data.len);
        defer allocator.free(vals);
        for (0..in_dim) |i| {
            const row = self.data[i * out_dim .. (i + 1) * out_dim];
            for (row, 0..) |v, o| vals[o * in_dim + i] = v;
        }
        self.oct = try trinary.OctMat.fromFloats(allocator, vals, out_dim, in_dim);
    }

    /// Build a packed ternary cache (2 bits/weight) for fast inference.
    fn buildTernaryCache(self: *Param, allocator: std.mem.Allocator) !void {
        if (self.ternary_codes != null) return;
        var max_abs: f64 = 0.0;
        for (self.data) |v| {
            const a = @abs(v);
            if (a > max_abs) max_abs = a;
        }
        self.ternary_scale = max_abs;
        const packed_len = (self.data.len + 3) / 4;
        const codes = try allocator.alloc(u8, packed_len);
        errdefer allocator.free(codes);
        @memset(codes, 0);
        var i: usize = 0;
        var bi: usize = 0;
        while (i < self.data.len) {
            var byte: u8 = 0;
            var k: usize = 0;
            while (k < 4 and i < self.data.len) : (k += 1) {
                const t = if (max_abs <= 0) 0.0 else self.data[i] / max_abs;
                const code: u8 = if (t > 0.33) 1 else if (t < -0.33) 2 else 0;
                byte |= @as(u8, code & 3) << @intCast(k * 2);
                i += 1;
            }
            codes[bi] = byte;
            bi += 1;
        }
        // Also build unpacked i8 view for faster integer accumulation.
        const i8buf = try allocator.alloc(i8, self.data.len);
        errdefer allocator.free(i8buf);
        for (self.data, 0..) |_, idx| {
            const byte = codes[idx / 4];
            const code: u8 = (byte >> @intCast((idx % 4) * 2)) & 3;
            i8buf[idx] = switch (code) {
                1 => 1,
                2 => -1,
                else => 0,
            };
        }
        self.ternary_codes = codes;
        self.ternary_i8 = i8buf;
    }

    fn ternaryDot(self: *const Param, row: usize, cols: usize, x: []const f64) f64 {
        const codes = self.ternary_codes orelse return 0.0;
        const scale = self.ternary_scale;
        if (scale == 0) return 0.0;
        var acc: f64 = 0.0;
        const base = row * cols;
        var j: usize = 0;
        while (j < cols) : (j += 1) {
            const idx = base + j;
            const byte = codes[idx / 4];
            const code: u8 = (byte >> @intCast((idx % 4) * 2)) & 3;
            // add/sub only (Rule 1): no per-weight multiply
            if (code == 1) acc += x[j] else if (code == 2) acc -= x[j];
        }
        return acc * scale;
    }

    fn adamStep(self: *Param, cfg: Config, step: usize) void {
        // Never write to read-only (mmap zero-copy) or freed weights.
        if (self.data_freed or !self.data_owned or self.data.len == 0) return;
        const step_f: f64 = @floatFromInt(step);
        const bc1 = 1.0 - std.math.pow(f64, cfg.beta1, step_f);
        const bc2 = 1.0 - std.math.pow(f64, cfg.beta2, step_f);
        const b1 = cfg.beta1;
        const b2 = cfg.beta2;
        const lr = cfg.learning_rate;
        const eps = cfg.eps;
        const b1v: VecF64 = @splat(b1);
        const b2v: VecF64 = @splat(b2);
        const omb1v: VecF64 = @splat(1.0 - b1);
        const omb2v: VecF64 = @splat(1.0 - b2);
        const inv_bc1v: VecF64 = @splat(1.0 / bc1);
        const inv_bc2v: VecF64 = @splat(1.0 / bc2);
        const lrv: VecF64 = @splat(lr);
        const epsv: VecF64 = @splat(eps);
        const n = self.data.len;
        var i: usize = 0;
        while (i + simd_lanes <= n) : (i += simd_lanes) {
            const wv: VecF64 = self.data[i..][0..simd_lanes].*;
            const gv: VecF64 = self.grad[i..][0..simd_lanes].*;
            const mold: VecF64 = self.m[i..][0..simd_lanes].*;
            const vold: VecF64 = self.v[i..][0..simd_lanes].*;
            const mv = b1v * mold + omb1v * gv;
            const vv = b2v * vold + omb2v * (gv * gv);
            self.m[i..][0..simd_lanes].* = mv;
            self.v[i..][0..simd_lanes].* = vv;
            const mhat = mv * inv_bc1v;
            const vhat = vv * inv_bc2v;
            const neww = wv - lrv * mhat / (@sqrt(vhat) + epsv);
            self.data[i..][0..simd_lanes].* = neww;
        }
        while (i < n) : (i += 1) {
            const g = self.grad[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            const m_hat = self.m[i] / bc1;
            const v_hat = self.v[i] / bc2;
            self.data[i] -= lr * m_hat / (@sqrt(v_hat) + eps);
        }
    }
};

const layer_param_count = 16;

// Names for the 16 parameter slots inside one transformer layer.
const P = struct {
    const wq = 0;
    const bq = 1;
    const wk = 2;
    const bk = 3;
    const wv = 4;
    const bv = 5;
    const wo = 6;
    const bo = 7;
    const ln1_gamma = 8;
    const ln1_beta = 9;
    const w1 = 10;
    const b1 = 11;
    const w2 = 12;
    const b2 = 13;
    const ln2_gamma = 14;
    const ln2_beta = 15;
};

const ParamSpec = struct {
    len: usize,
    fill: Fill,
    scale: f64,
};

const QKVCache = struct {
    i8: []i8,
    scales: []f64,
    kind: Int8Kind,
    dim: usize,
};

pub const KvQuant = enum { none, f16, int8 };

pub const LayerKv = struct {
    capacity: usize,
    dim: usize,
    len: usize = 0,
    // f16 storage
    k_f16: ?[]f16 = null,
    v_f16: ?[]f16 = null,
    // int8 storage
    k_i8: ?[]i8 = null,
    v_i8: ?[]i8 = null,
    k_scale: ?[]f32 = null,
    v_scale: ?[]f32 = null,
};

pub const KvCache = struct {
    allocator: std.mem.Allocator,
    mode: KvQuant,
    capacity: usize,
    dim: usize,
    n_layers: usize,
    layers: []LayerKv,

    pub fn init(allocator: std.mem.Allocator, mode: KvQuant, n_layers: usize, capacity: usize, dim: usize) !KvCache {
        const layers = try allocator.alloc(LayerKv, n_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*l| {
                if (l.k_f16) |b| allocator.free(b);
                if (l.v_f16) |b| allocator.free(b);
                if (l.k_i8) |b| allocator.free(b);
                if (l.v_i8) |b| allocator.free(b);
                if (l.k_scale) |b| allocator.free(b);
                if (l.v_scale) |b| allocator.free(b);
            }
            allocator.free(layers);
        }
        for (layers) |*l| {
            l.* = .{ .capacity = capacity, .dim = dim };
            built += 1;
            try allocLayerKv(allocator, l, mode, capacity, dim);
        }
        return .{ .allocator = allocator, .mode = mode, .capacity = capacity, .dim = dim, .n_layers = n_layers, .layers = layers };
    }

    fn allocLayerKv(allocator: std.mem.Allocator, l: *LayerKv, mode: KvQuant, capacity: usize, dim: usize) !void {
        switch (mode) {
            .none => {},
            .f16 => {
                l.k_f16 = try allocator.alloc(f16, capacity * dim);
                l.v_f16 = try allocator.alloc(f16, capacity * dim);
            },
            .int8 => {
                l.k_i8 = try allocator.alloc(i8, capacity * dim);
                l.v_i8 = try allocator.alloc(i8, capacity * dim);
                l.k_scale = try allocator.alloc(f32, capacity);
                l.v_scale = try allocator.alloc(f32, capacity);
            },
        }
    }

    pub fn deinit(self: *KvCache) void {
        for (self.layers) |*l| {
            if (l.k_f16) |b| self.allocator.free(b);
            if (l.v_f16) |b| self.allocator.free(b);
            if (l.k_i8) |b| self.allocator.free(b);
            if (l.v_i8) |b| self.allocator.free(b);
            if (l.k_scale) |b| self.allocator.free(b);
            if (l.v_scale) |b| self.allocator.free(b);
        }
        self.allocator.free(self.layers);
    }

    pub fn reset(self: *KvCache) void {
        for (self.layers) |*l| l.len = 0;
    }

    pub fn store(self: *KvCache, layer: usize, t: usize, k: []const f64, v: []const f64) void {
        std.debug.assert(layer < self.n_layers);
        var l = &self.layers[layer];
        std.debug.assert(t < l.capacity);
        std.debug.assert(k.len == self.dim and v.len == self.dim);
        const base = t * self.dim;
        switch (self.mode) {
            .none => {},
            .f16 => {
                const kf = l.k_f16.?;
                const vf = l.v_f16.?;
                for (0..self.dim) |d| {
                    kf[base + d] = @floatCast(k[d]);
                    vf[base + d] = @floatCast(v[d]);
                }
            },
            .int8 => {
                // per-token scale
                var maxk: f64 = 0;
                var maxv: f64 = 0;
                for (0..self.dim) |d| {
                    const a = @abs(k[d]);
                    if (a > maxk) maxk = a;
                    const b = @abs(v[d]);
                    if (b > maxv) maxv = b;
                }
                const sk: f32 = @floatCast(if (maxk <= 0) 1.0 else maxk / 127.0);
                const sv: f32 = @floatCast(if (maxv <= 0) 1.0 else maxv / 127.0);
                l.k_scale.?[t] = sk;
                l.v_scale.?[t] = sv;
                const ki = l.k_i8.?;
                const vi = l.v_i8.?;
                const invk: f64 = if (maxk <= 0) 0.0 else 127.0 / maxk;
                const invv: f64 = if (maxv <= 0) 0.0 else 127.0 / maxv;
                for (0..self.dim) |d| {
                    ki[base + d] = @intFromFloat(@round(std.math.clamp(k[d] * invk, -127.0, 127.0)));
                    vi[base + d] = @intFromFloat(@round(std.math.clamp(v[d] * invv, -127.0, 127.0)));
                }
            },
        }
        if (t + 1 > l.len) l.len = t + 1;
    }

    pub fn dequantK(self: *const KvCache, layer: usize, t: usize, out: []f64) void {
        std.debug.assert(layer < self.n_layers);
        const l = &self.layers[layer];
        const base = t * self.dim;
        switch (self.mode) {
            .none => {},
            .f16 => {
                const kf = l.k_f16.?;
                for (0..self.dim) |d| out[d] = @floatCast(kf[base + d]);
            },
            .int8 => {
                const ki = l.k_i8.?;
                const sk = l.k_scale.?[t];
                for (0..self.dim) |d| out[d] = @as(f64, @floatFromInt(ki[base + d])) * @as(f64, sk);
            },
        }
    }

    pub fn dequantV(self: *const KvCache, layer: usize, t: usize, out: []f64) void {
        std.debug.assert(layer < self.n_layers);
        const l = &self.layers[layer];
        const base = t * self.dim;
        switch (self.mode) {
            .none => {},
            .f16 => {
                const vf = l.v_f16.?;
                for (0..self.dim) |d| out[d] = @floatCast(vf[base + d]);
            },
            .int8 => {
                const vi = l.v_i8.?;
                const sv = l.v_scale.?[t];
                for (0..self.dim) |d| out[d] = @as(f64, @floatFromInt(vi[base + d])) * @as(f64, sv);
            },
        }
    }
};

const Layer = struct {
    params: [layer_param_count]Param,
    qkv_cache: ?QKVCache = null,

    fn init(allocator: std.mem.Allocator, cfg: Config, rng: std.Random) !Layer {
        const dim = cfg.embed_dim;
        const mlp = cfg.mlp_dim;
        const random_scale = 0.1;
        const specs = [layer_param_count]ParamSpec{
            .{ .len = dim * dim, .fill = .random, .scale = random_scale }, // wq
            .{ .len = dim, .fill = .zeros, .scale = 0.0 }, // bq
            .{ .len = dim * dim, .fill = .random, .scale = random_scale }, // wk
            .{ .len = dim, .fill = .zeros, .scale = 0.0 }, // bk
            .{ .len = dim * dim, .fill = .random, .scale = random_scale }, // wv
            .{ .len = dim, .fill = .zeros, .scale = 0.0 }, // bv
            .{ .len = dim * dim, .fill = .random, .scale = random_scale }, // wo
            .{ .len = dim, .fill = .zeros, .scale = 0.0 }, // bo
            .{ .len = dim, .fill = .ones, .scale = 0.0 }, // ln1_gamma
            .{ .len = dim, .fill = .zeros, .scale = 0.0 }, // ln1_beta
            .{ .len = dim * mlp, .fill = .random, .scale = random_scale }, // w1
            .{ .len = mlp, .fill = .zeros, .scale = 0.0 }, // b1
            .{ .len = mlp * dim, .fill = .random, .scale = random_scale }, // w2
            .{ .len = dim, .fill = .zeros, .scale = 0.0 }, // b2
            .{ .len = dim, .fill = .ones, .scale = 0.0 }, // ln2_gamma
            .{ .len = dim, .fill = .zeros, .scale = 0.0 }, // ln2_beta
        };
        var params: [layer_param_count]Param = undefined;
        var built: usize = 0;
        errdefer for (params[0..built]) |*p| p.deinit(allocator);
        for (specs, 0..) |spec, i| {
            params[i] = try Param.init(allocator, spec.len, rng, spec.fill, spec.scale);
            built += 1;
        }
        return .{ .params = params };
    }

    fn deinit(self: *Layer, allocator: std.mem.Allocator) void {
        self.clearQkvCache(allocator);
        for (&self.params) |*p| p.deinit(allocator);
    }

    fn clearQkvCache(self: *Layer, allocator: std.mem.Allocator) void {
        if (self.qkv_cache) |c| {
            allocator.free(c.i8);
            allocator.free(c.scales);
            self.qkv_cache = null;
        }
    }

    fn buildQkvCache(self: *Layer, allocator: std.mem.Allocator, dim: usize) !bool {
        const vq = int8View(&self.params[P.wq]) orelse return false;
        const vk = int8View(&self.params[P.wk]) orelse return false;
        const vv = int8View(&self.params[P.wv]) orelse return false;
        if (vq.kind != vk.kind or vq.kind != vv.kind) return false;
        if (vq.cols != dim or vk.cols != dim or vv.cols != dim) return false;
        if (vq.rows != dim or vk.rows != dim or vv.rows != dim) return false;
        // Reuse the combined QKV cache when it is still valid. Rebuilding it
        // for every forward call would copy the packed Q/K/V rows (and free
        // the previous copy) on every layer pass, which is a large serving
        // slowdown for long contexts.
        if (self.qkv_cache) |c| {
            if (c.dim == dim and c.kind == vq.kind) return true;
        }
        self.clearQkvCache(allocator);
        const combined_i8 = try allocator.alloc(i8, 3 * dim * dim);
        errdefer allocator.free(combined_i8);
        const scales = try allocator.alloc(f64, 3 * dim);
        errdefer allocator.free(scales);
        for (0..dim) |r| {
            @memcpy(combined_i8[r * dim .. (r + 1) * dim], vq.rows_i8[r * dim .. (r + 1) * dim]);
            scales[r] = vq.scales[r];
        }
        for (0..dim) |r| {
            @memcpy(combined_i8[(dim + r) * dim .. (dim + r + 1) * dim], vk.rows_i8[r * dim .. (r + 1) * dim]);
            scales[dim + r] = vk.scales[r];
        }
        for (0..dim) |r| {
            @memcpy(combined_i8[(2 * dim + r) * dim .. (2 * dim + r + 1) * dim], vv.rows_i8[r * dim .. (r + 1) * dim]);
            scales[2 * dim + r] = vv.scales[r];
        }
        self.qkv_cache = .{ .i8 = combined_i8, .scales = scales, .kind = vq.kind, .dim = dim };
        return true;
    }

    fn data(self: *const Layer, index: usize) []const f64 {
        return self.params[index].data;
    }

    fn weight(self: *const Layer, index: usize) *const Param {
        return &self.params[index];
    }

    fn grad(self: *Layer, index: usize) []f64 {
        return self.params[index].grad;
    }
};

const LayerAct = struct {
    ln1: []f64,
    ln1_xhat: []f64,
    ln1_inv: []f64,
    q: []f64,
    k: []f64,
    v: []f64,
    attn_probs: []f64,
    attn_ctx: []f64,
    x1: []f64,
    ln2: []f64,
    ln2_xhat: []f64,
    ln2_inv: []f64,
    mlp_pre: []f64,
    mlp_act: []f64,
    x2: []f64,
};

const ForwardResult = struct {
    acts: []LayerAct,
    lnf_xhat: []f64,
    lnf_inv: []f64,
    lnf_out: []f64,
    logits: []f64,
};

const save_tag_v1 = "GXLMv1\x00\x00";
const save_header_len_v1 = save_tag_v1.len + 6 * @sizeOf(u32);
const save_tag_v2 = "GXLMv2\x00\x00";
const save_header_len_v2 = save_tag_v2.len + 8 * @sizeOf(u32);
const flag_has_adam: u32 = 1;
// Optional trailing f64 learning rate (written for checkpoints with Adam state).
const flag_has_lr: u32 = 2;
// Bits 2..4 store the training precision mode so loads restore it.
const flag_precision_shift: u5 = 2;
const flag_precision_mask: u32 = 0x7 << flag_precision_shift;

/// Training precision mode stored in model headers.
pub const PrecisionMode = enum(u3) {
    unknown = 0,
    float = 1,
    octal = 2,
    mixed = 3,
    trinary = 4,
    binary = 5,
};
// Ternary (1.58-bit) packed weights: {-1,0,+1} per weight + f32 scale per param.
// Much smaller than f32; loads back into f64 for the existing engine.
const save_tag_t1 = "GXLMt1\x00\x00";
const save_header_len_t1 = save_tag_t1.len + 8 * @sizeOf(u32);
// t2: block-scaled ternary (better quality). per block of 64 weights: f32 scale + 2-bit codes.
const save_tag_t2 = "GXLMt2\x00\x00";
const save_header_len_t2 = save_tag_t2.len + 8 * @sizeOf(u32);
const ternary_block: usize = 64;
const save_tag_t3 = "GXLMt3\x00\x00";
const save_header_len_t3 = save_tag_t3.len + 8 * @sizeOf(u32);

const ParamStorage = enum(u8) { f32_full = 0, ternary_out = 1, octal_out = 2 };

const StorageSpec = struct { kind: ParamStorage, out_dim: usize };

fn paramStorageForIndex(index: usize, cfg: Config, mixed: bool) StorageSpec {
    // 0 tok_emb,1 pos_emb,2 lnf_gamma,3 lnf_beta,4 w_out,5 b_out, then per-layer 16
    if (index == 4) return .{
        .kind = if (mixed) .octal_out else .ternary_out,
        .out_dim = cfg.vocab_size,
    };
    if (index < 6) return .{ .kind = .f32_full, .out_dim = 0 };
    const li = index - 6;
    const p = li % layer_param_count;
    if (mixed) {
        return switch (p) {
            P.wq, P.wk, P.wv, P.wo => .{ .kind = .octal_out, .out_dim = cfg.embed_dim },
            P.w1 => .{ .kind = .ternary_out, .out_dim = cfg.mlp_dim },
            P.w2 => .{ .kind = .ternary_out, .out_dim = cfg.embed_dim },
            else => .{ .kind = .f32_full, .out_dim = 0 },
        };
    }
    return switch (p) {
        P.wq, P.wk, P.wv, P.wo => .{ .kind = .ternary_out, .out_dim = cfg.embed_dim },
        P.w1 => .{ .kind = .ternary_out, .out_dim = cfg.mlp_dim },
        P.w2 => .{ .kind = .ternary_out, .out_dim = cfg.embed_dim },
        else => .{ .kind = .f32_full, .out_dim = 0 },
    };
}
const max_model_file_bytes = 1024 * 1024 * 1024;

/// A small decoder-only transformer language model.
pub const LanguageModel = struct {
    allocator: std.mem.Allocator,
    config: Config,
    tok_emb: Param,
    pos_emb: Param,
    lnf_gamma: Param,
    lnf_beta: Param,
    w_out: Param,
    b_out: Param,
    layers: []Layer,
    step_count: usize = 0,
    /// Logical parameter count, independent of whether weight data has been
    /// freed for packed/inference-only models.
    param_count: usize = 0,
    // Read-only mmap of the source file, when loaded via mmap. Kept alive for
    // the model's lifetime so zero-copied weights stay valid. Null otherwise.
    mmap_data: ?[]align(std.heap.page_size_min) const u8 = null,
    /// Straight-through trinary weight training (QAT). When on, dense layers
    /// use ternary quantized weights in forward and for input gradients in
    /// backward; Adam still updates the full precision master weights.
    trinary_training: bool = false,
    /// Straight-through octal weight training (QAT).
    octal_training: bool = false,
    /// Straight-through binary (2-level) weight training (QAT).
    binary_training: bool = false,
    /// Mixed QAT: trinary MLP weights inside an octal attention/output base.
    mixed_training: bool = false,
    /// Training precision mode of the loaded/saved model. Unknown means a
    /// legacy file that did not store this field.
    precision_mode: PrecisionMode = .float,
    /// True when the QAT quantized weight cache is stale after an update.
    qat_cache_dirty: bool = true,
    /// True when inference caches are already built and weight data has been
    /// freed (packed/mmap models). enable*Inference becomes a no-op.
    inference_locked: bool = false,

    /// Quantized KV cache mode for long-context inference.
    kv_quant: KvQuant = .none,
    /// Optional quantized KV cache (allocated by enableKvCache).
    kv_cache: ?KvCache = null,
    /// Tokens currently represented in kv_cache (for incremental reuse).
    kv_cached_tokens: ?[]u16 = null,

    pub fn init(allocator: std.mem.Allocator, config: Config, rng: std.Random) !LanguageModel {
        try config.validate();
        const dim = config.embed_dim;
        const vocab = config.vocab_size;
        const random_scale = 0.1;

        var tok_emb = try Param.init(allocator, vocab * dim, rng, .random, random_scale);
        errdefer tok_emb.deinit(allocator);
        var pos_emb = try Param.init(allocator, config.context_len * dim, rng, .random, random_scale);
        errdefer pos_emb.deinit(allocator);
        var lnf_gamma = try Param.init(allocator, dim, rng, .ones, 0.0);
        errdefer lnf_gamma.deinit(allocator);
        var lnf_beta = try Param.init(allocator, dim, rng, .zeros, 0.0);
        errdefer lnf_beta.deinit(allocator);
        var w_out = try Param.init(allocator, dim * vocab, rng, .random, random_scale);
        errdefer w_out.deinit(allocator);
        var b_out = try Param.init(allocator, vocab, rng, .zeros, 0.0);
        errdefer b_out.deinit(allocator);

        const layers = try allocator.alloc(Layer, config.n_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*layer| layer.deinit(allocator);
            allocator.free(layers);
        }
        for (0..config.n_layers) |i| {
            layers[i] = try Layer.init(allocator, config, rng);
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = config,
            .trinary_training = false,
            .octal_training = false,
            .binary_training = false,
            .mixed_training = false,
            .tok_emb = tok_emb,
            .pos_emb = pos_emb,
            .lnf_gamma = lnf_gamma,
            .lnf_beta = lnf_beta,
            .w_out = w_out,
            .b_out = b_out,
            .layers = layers,
            .param_count = paramCountForConfig(config) catch 0,
        };
    }

    pub fn deinit(self: *LanguageModel) void {
        self.tok_emb.deinit(self.allocator);
        self.pos_emb.deinit(self.allocator);
        self.lnf_gamma.deinit(self.allocator);
        self.lnf_beta.deinit(self.allocator);
        self.w_out.deinit(self.allocator);
        self.b_out.deinit(self.allocator);
        for (self.layers) |*layer| layer.deinit(self.allocator);
        self.allocator.free(self.layers);
        if (self.kv_cache) |*c| c.deinit();
        self.kv_cache = null;
        if (self.kv_cached_tokens) |t| self.allocator.free(t);
        self.kv_cached_tokens = null;
        if (self.mmap_data) |m| unmapFile(m);
        self.mmap_data = null;
    }

    /// Build ternary caches for weight matrices (Rule 1 speed: add/sub matmul).
    pub fn buildTernaryCaches(self: *LanguageModel) !void {
        // Freed (mmap-packed) models are inference-only; do not read freed data.
        if (self.w_out.data_freed or self.w_out.data.len == 0) return;
        // Output projection
        try self.w_out.buildTernaryCache(self.allocator);
        // Transformer weight matrices
        for (self.layers) |*layer| {
            try layer.params[P.wq].buildTernaryCache(self.allocator);
            try layer.params[P.wk].buildTernaryCache(self.allocator);
            try layer.params[P.wv].buildTernaryCache(self.allocator);
            try layer.params[P.wo].buildTernaryCache(self.allocator);
            try layer.params[P.w1].buildTernaryCache(self.allocator);
            try layer.params[P.w2].buildTernaryCache(self.allocator);
        }
    }

    /// Opt-in inference path: run dense layers on the virtual trinary machine
    /// (ternary bit-plane weights with int8 activations, popcount math). Default
    /// float path stays unchanged until this is called. Use for inference
    /// (generate/evaluate/nextLogits) only.
    pub fn enableTrinaryInference(self: *LanguageModel) !void {
        if (self.inference_locked) return;
        const cfg = self.config;
        const dim = cfg.embed_dim;
        self.w_out.clearInferenceCaches(self.allocator);
        try self.w_out.buildTrit(self.allocator, dim, cfg.vocab_size);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
            try layer.params[P.wq].buildTrit(self.allocator, dim, dim);
            try layer.params[P.wk].buildTrit(self.allocator, dim, dim);
            try layer.params[P.wv].buildTrit(self.allocator, dim, dim);
            try layer.params[P.wo].buildTrit(self.allocator, dim, dim);
            try layer.params[P.w1].buildTrit(self.allocator, dim, cfg.mlp_dim);
            try layer.params[P.w2].buildTrit(self.allocator, cfg.mlp_dim, dim);
        }
    }

    /// Drop the trinary inference caches and return to the float path.
    pub fn disableTrinaryInference(self: *LanguageModel) void {
        if (self.inference_locked or self.w_out.data_freed) return;
        self.w_out.clearInferenceCaches(self.allocator);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
        }
    }

    /// Opt-in inference path: run dense layers with 8-level octal weights and
    /// int8 activations on the vectorized row-major i8 path.
    pub fn enableOctalInference(self: *LanguageModel) !void {
        if (self.inference_locked) return;
        const cfg = self.config;
        const dim = cfg.embed_dim;
        self.w_out.clearInferenceCaches(self.allocator);
        try self.w_out.buildOct(self.allocator, dim, cfg.vocab_size);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
            try layer.params[P.wq].buildOct(self.allocator, dim, dim);
            try layer.params[P.wk].buildOct(self.allocator, dim, dim);
            try layer.params[P.wv].buildOct(self.allocator, dim, dim);
            try layer.params[P.wo].buildOct(self.allocator, dim, dim);
            try layer.params[P.w1].buildOct(self.allocator, dim, cfg.mlp_dim);
            try layer.params[P.w2].buildOct(self.allocator, cfg.mlp_dim, dim);
        }
    }

    /// Drop the octal inference caches and return to the float path.
    pub fn disableOctalInference(self: *LanguageModel) void {
        if (self.inference_locked or self.w_out.data_freed) return;
        self.w_out.clearInferenceCaches(self.allocator);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
        }
    }

    /// Opt-in inference path: run dense layers with 2-level binary weights
    /// (sign with mean-abs row scale) and int8 activations.
    pub fn enableBinaryInference(self: *LanguageModel) !void {
        if (self.inference_locked) return;
        const cfg = self.config;
        const dim = cfg.embed_dim;
        self.w_out.clearInferenceCaches(self.allocator);
        try self.w_out.buildBin(self.allocator, dim, cfg.vocab_size);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
            try layer.params[P.wq].buildBin(self.allocator, dim, dim);
            try layer.params[P.wk].buildBin(self.allocator, dim, dim);
            try layer.params[P.wv].buildBin(self.allocator, dim, dim);
            try layer.params[P.wo].buildBin(self.allocator, dim, dim);
            try layer.params[P.w1].buildBin(self.allocator, dim, cfg.mlp_dim);
            try layer.params[P.w2].buildBin(self.allocator, cfg.mlp_dim, dim);
        }
    }

    /// Drop the binary inference caches and return to the float path.
    pub fn disableBinaryInference(self: *LanguageModel) void {
        if (self.inference_locked or self.w_out.data_freed) return;
        self.w_out.clearInferenceCaches(self.allocator);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
        }
    }

    /// Opt-in inference path: 2-bit I2_S-style packed ternary rows with on-the-fly
    /// bit-shift unpacking (block scales). Uses int8 activations internally.
    pub fn enablePackedTritInference(self: *LanguageModel, block_size: usize) !void {
        if (self.inference_locked) return;
        const cfg = self.config;
        const dim = cfg.embed_dim;
        const bs = if (block_size == 0) 32 else block_size;
        self.w_out.clearInferenceCaches(self.allocator);
        try self.w_out.buildPackedTrit(self.allocator, dim, cfg.vocab_size, bs);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
            try layer.params[P.wq].buildPackedTrit(self.allocator, dim, dim, bs);
            try layer.params[P.wk].buildPackedTrit(self.allocator, dim, dim, bs);
            try layer.params[P.wv].buildPackedTrit(self.allocator, dim, dim, bs);
            try layer.params[P.wo].buildPackedTrit(self.allocator, dim, dim, bs);
            try layer.params[P.w1].buildPackedTrit(self.allocator, dim, cfg.mlp_dim, bs);
            try layer.params[P.w2].buildPackedTrit(self.allocator, cfg.mlp_dim, dim, bs);
        }
    }

    /// Drop the packed-trit inference caches and return to the float path.
    pub fn disablePackedTritInference(self: *LanguageModel) void {
        if (self.inference_locked or self.w_out.data_freed) return;
        self.w_out.clearInferenceCaches(self.allocator);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
        }
    }

    /// Copy a read-only weight slice (for example V1 weights zero-copied from
    /// a read-only mmap) into an owned heap buffer so training can update it.
    fn copyParamIfReadOnly(self: *LanguageModel, p: *Param) !void {
        if (p.data_owned or p.data_freed) return;
        const copy = try self.allocator.alloc(f64, p.data.len);
        @memcpy(copy, p.data);
        p.data = copy;
        p.data_owned = true;
    }

    /// Reconstruct f64 weight data from a freed/packed inference-only model
    /// or a read-only zero-copy model so training can resume.
    pub fn inflateForTraining(self: *LanguageModel) !void {
        const cfg = self.config;
        const dim = cfg.embed_dim;
        const mlp = cfg.mlp_dim;
        const vocab = cfg.vocab_size;

        if (self.w_out.data_freed) {
            try self.inflateParam(&self.w_out, dim, vocab);
            for (self.layers) |*layer| {
                try self.inflateParam(&layer.params[P.wq], dim, dim);
                try self.inflateParam(&layer.params[P.wk], dim, dim);
                try self.inflateParam(&layer.params[P.wv], dim, dim);
                try self.inflateParam(&layer.params[P.wo], dim, dim);
                try self.inflateParam(&layer.params[P.w1], dim, mlp);
                try self.inflateParam(&layer.params[P.w2], mlp, dim);
            }
        }
        // V1 weights can come from a read-only mmap (data_owned == false).
        try self.copyParamIfReadOnly(&self.tok_emb);
        try self.copyParamIfReadOnly(&self.pos_emb);
        try self.copyParamIfReadOnly(&self.lnf_gamma);
        try self.copyParamIfReadOnly(&self.lnf_beta);
        try self.copyParamIfReadOnly(&self.w_out);
        try self.copyParamIfReadOnly(&self.b_out);
        for (self.layers) |*layer| {
            for (&layer.params) |*p| try self.copyParamIfReadOnly(p);
        }
        self.inference_locked = false;
        self.disableKvCache();
    }

    fn inflateParam(self: *LanguageModel, p: *Param, in_dim: usize, out_dim: usize) !void {
        if (!p.data_freed) return;
        const numel = in_dim * out_dim;
        const data = try self.allocator.alloc(f64, numel);
        errdefer self.allocator.free(data);
        @memset(data, 0.0);

        if (p.packed_trit) |pt| {
            const bs = pt.block_size;
            const bpr = pt.blocks_per_row;
            const bytes_per_block = (bs + 3) / 4;
            for (0..pt.rows) |r| {
                for (0..pt.cols) |c| {
                    const block = c / bs;
                    const block_idx = r * bpr + block;
                    const scale = pt.scales[block_idx];
                    const local = c % bs;
                    const byte_i = block_idx * bytes_per_block + (local / 4);
                    const shift: u3 = @intCast((local % 4) * 2);
                    const code: u8 = (pt.data[byte_i] >> shift) & 3;
                    data[r * pt.cols + c] = switch (code) {
                        1 => @as(f64, scale),
                        2 => -@as(f64, scale),
                        else => 0.0,
                    };
                }
            }
        } else if (p.packed_bytes) |pb| {
            var off: usize = 0;
            switch (p.packed_kind) {
                .ternary_single => {
                    if (pb.len < 4) return error.InvalidFile;
                    const scale: f64 = @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, pb[0..4], .little))));
                    const code_bytes = (numel + 3) / 4;
                    if (pb.len < 4 + code_bytes) return error.InvalidFile;
                    for (0..numel) |idx| {
                        const byte = pb[4 + idx / 4];
                        const code: u8 = (byte >> @intCast((idx % 4) * 2)) & 3;
                        data[idx] = switch (code) {
                            1 => scale,
                            2 => -scale,
                            else => 0.0,
                        };
                    }
                },
                .ternary_out => try readTernaryParamOut(pb, &off, data),
                .octal_out => try readOctalParamOut(pb, &off, data),
                .ternary_block => try readTernaryParamT2(pb, &off, data),
                .none => return error.CannotInflate,
            }
        } else {
            return error.CannotInflate;
        }

        // Free inference caches.
        p.clearInferenceCaches(self.allocator);
        if (p.ternary_i8) |t| {
            self.allocator.free(t);
            p.ternary_i8 = null;
        }
        if (p.quant) |q| {
            self.allocator.free(q);
            p.quant = null;
        }
        if (p.packed_trit) |*t| {
            t.deinit(self.allocator);
            p.packed_trit = null;
        }

        if (p.data_owned and p.data.len > 0) self.allocator.free(p.data);
        p.data = data;
        p.data_owned = true;
        p.data_freed = false;
        p.packed_bytes = null;
        p.packed_kind = .none;
    }

    /// Enable a quantized KV cache for long-context inference.
    /// `mode` is .f16 or .int8; `capacity` is the max sequence length.
    pub fn enableKvCache(self: *LanguageModel, mode: KvQuant, capacity: usize) !void {
        if (mode == .none) return;
        if (self.kv_cache) |*c| c.deinit();
        self.kv_cache = null;
        if (self.kv_cached_tokens) |t| self.allocator.free(t);
        self.kv_cached_tokens = null;
        const cap = if (capacity == 0) self.config.context_len else capacity;
        self.kv_quant = mode;
        self.kv_cache = try KvCache.init(self.allocator, mode, self.layers.len, cap, self.config.embed_dim);
    }

    /// Disable and free the quantized KV cache.
    pub fn disableKvCache(self: *LanguageModel) void {
        if (self.kv_cache) |*c| c.deinit();
        self.kv_cache = null;
        if (self.kv_cached_tokens) |t| self.allocator.free(t);
        self.kv_cached_tokens = null;
        self.kv_quant = .none;
    }

    /// Reset the KV cache length counters (keep buffers).
    pub fn clearKvCache(self: *LanguageModel) void {
        if (self.kv_cache) |*c| c.reset();
        if (self.kv_cached_tokens) |t| self.allocator.free(t);
        self.kv_cached_tokens = null;
    }

    /// Opt-in inference path: octal attention and output with trinary MLP
    /// weights inside each transformer block.
    pub fn enableMixedInference(self: *LanguageModel) !void {
        if (self.inference_locked) return;
        const cfg = self.config;
        const dim = cfg.embed_dim;
        self.w_out.clearInferenceCaches(self.allocator);
        try self.w_out.buildOct(self.allocator, dim, cfg.vocab_size);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
            try layer.params[P.wq].buildOct(self.allocator, dim, dim);
            try layer.params[P.wk].buildOct(self.allocator, dim, dim);
            try layer.params[P.wv].buildOct(self.allocator, dim, dim);
            try layer.params[P.wo].buildOct(self.allocator, dim, dim);
            try layer.params[P.w1].buildTrit(self.allocator, dim, cfg.mlp_dim);
            try layer.params[P.w2].buildTrit(self.allocator, cfg.mlp_dim, dim);
        }
    }

    /// Drop the mixed inference caches and return to the float path.
    pub fn disableMixedInference(self: *LanguageModel) void {
        if (self.inference_locked or self.w_out.data_freed) return;
        self.w_out.clearInferenceCaches(self.allocator);
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
            for (&layer.params) |*p| p.clearInferenceCaches(self.allocator);
        }
    }

    /// Enable or disable straight-through trinary weight training (QAT).
    pub fn setTrinaryTraining(self: *LanguageModel, enabled: bool) void {
        if (self.w_out.data_freed or self.w_out.data.len == 0) return; // freed models are inference-only
        self.trinary_training = enabled;
        if (enabled) {
            self.precision_mode = .trinary;
            self.octal_training = false;
            self.binary_training = false;
            self.mixed_training = false;
            self.qat_cache_dirty = true;
        }
    }

    /// Return true while straight-through trinary weight training is on.
    pub fn trinaryTraining(self: *const LanguageModel) bool {
        return self.trinary_training;
    }

    /// Enable or disable straight-through octal weight training (QAT).
    pub fn setOctalTraining(self: *LanguageModel, enabled: bool) void {
        if (self.w_out.data_freed or self.w_out.data.len == 0) return; // freed models are inference-only
        self.octal_training = enabled;
        if (enabled) {
            self.precision_mode = .octal;
            self.trinary_training = false;
            self.binary_training = false;
            self.mixed_training = false;
            self.qat_cache_dirty = true;
        }
    }

    /// Return true while straight-through octal weight training is on.
    pub fn octalTraining(self: *const LanguageModel) bool {
        return self.octal_training;
    }

    /// Enable or disable straight-through binary (2-level) weight training (QAT).
    pub fn setBinaryTraining(self: *LanguageModel, enabled: bool) void {
        if (self.w_out.data_freed or self.w_out.data.len == 0) return; // freed models are inference-only
        self.binary_training = enabled;
        if (enabled) {
            self.precision_mode = .binary;
            self.trinary_training = false;
            self.octal_training = false;
            self.mixed_training = false;
            self.qat_cache_dirty = true;
        }
    }

    /// Return true while straight-through binary weight training is on.
    pub fn binaryTraining(self: *const LanguageModel) bool {
        return self.binary_training;
    }

    /// Enable or disable mixed QAT (trinary MLP inside octal attention/output).
    pub fn setMixedTraining(self: *LanguageModel, enabled: bool) void {
        if (self.w_out.data_freed or self.w_out.data.len == 0) return; // freed models are inference-only
        self.mixed_training = enabled;
        if (enabled) {
            self.precision_mode = .mixed;
            self.trinary_training = false;
            self.octal_training = false;
            self.binary_training = false;
            self.qat_cache_dirty = true;
        }
    }

    /// Return true while mixed octal/trinary training is on.
    pub fn mixedTraining(self: *const LanguageModel) bool {
        return self.mixed_training;
    }

    fn qatActive(self: *const LanguageModel) bool {
        return self.binary_training or self.trinary_training or self.octal_training or self.mixed_training;
    }

    /// True when the quantized KV cache is safe to use for this pass.
    /// Disabled during training (QAT) and on freed/packed (inference-locked) models,
    /// because the cache path stores empty K/V slices in LayerAct that backward
    /// would dereference.
    fn kvCacheActive(self: *const LanguageModel) bool {
        if (self.kv_cache == null) return false;
        if (self.qatActive()) return false;
        if (self.w_out.data_freed) return false;
        if (self.inference_locked) return false;
        return true;
    }

    const QatFormat = enum { trinary, octal, binary };

    fn refreshQatParamAs(self: *LanguageModel, p: *Param, in_dim: usize, out_dim: usize, format: QatFormat) !void {
        switch (format) {
            .binary => try p.refreshQuantBinary(self.allocator, in_dim, out_dim),
            .octal => try p.refreshQuantOctal(self.allocator, in_dim, out_dim),
            .trinary => try p.refreshQuant(self.allocator, in_dim, out_dim),
        }
    }

    /// Rebuild the straight-through quantized weight copies used in QAT forward.
    /// The cache is rebuilt only after an optimizer update, not on every call.
    fn refreshTrinaryTrainingWeights(self: *LanguageModel) !void {
        if (self.w_out.data_freed or self.w_out.data.len == 0) return;
        if (!self.qat_cache_dirty) return;
        const cfg = self.config;
        const dim = cfg.embed_dim;
        const attn_format: QatFormat = if (self.binary_training)
            .binary
        else if (self.trinary_training)
            .trinary
        else
            .octal;
        const mlp_format: QatFormat = if (self.binary_training)
            .binary
        else if (self.trinary_training or self.mixed_training)
            .trinary
        else
            .octal;
        try self.refreshQatParamAs(&self.w_out, dim, cfg.vocab_size, attn_format);
        for (self.layers) |*layer| {
            try self.refreshQatParamAs(&layer.params[P.wq], dim, dim, attn_format);
            try self.refreshQatParamAs(&layer.params[P.wk], dim, dim, attn_format);
            try self.refreshQatParamAs(&layer.params[P.wv], dim, dim, attn_format);
            try self.refreshQatParamAs(&layer.params[P.wo], dim, dim, attn_format);
            try self.refreshQatParamAs(&layer.params[P.w1], dim, cfg.mlp_dim, mlp_format);
            try self.refreshQatParamAs(&layer.params[P.w2], cfg.mlp_dim, dim, mlp_format);
        }
        // The refresh replaced the quantized weight storage, so any combined
        // QKV cache built from the old storage is stale.
        for (self.layers) |*layer| {
            layer.clearQkvCache(self.allocator);
        }
        self.qat_cache_dirty = false;
    }

    /// Quantize all dense weight matrices now (useful before evaluate in QAT).
    pub fn quantizeForTrinaryTraining(self: *LanguageModel) !void {
        try self.refreshTrinaryTrainingWeights();
    }

    pub fn parameterCount(self: *const LanguageModel) usize {
        if (self.param_count != 0) return self.param_count;
        var total: usize = 0;
        if (!self.tok_emb.data_freed) total += self.tok_emb.data.len;
        if (!self.pos_emb.data_freed) total += self.pos_emb.data.len;
        if (!self.lnf_gamma.data_freed) total += self.lnf_gamma.data.len;
        if (!self.lnf_beta.data_freed) total += self.lnf_beta.data.len;
        if (!self.w_out.data_freed) total += self.w_out.data.len;
        if (!self.b_out.data_freed) total += self.b_out.data.len;
        for (self.layers) |layer| {
            for (layer.params) |p| if (!p.data_freed) {
                total += p.data.len;
            };
        }
        return total;
    }

    fn collectParams(self: *LanguageModel, arena: std.mem.Allocator) ![]*Param {
        const list = try arena.alloc(*Param, 6 + self.layers.len * layer_param_count);
        list[0] = &self.tok_emb;
        list[1] = &self.pos_emb;
        list[2] = &self.lnf_gamma;
        list[3] = &self.lnf_beta;
        list[4] = &self.w_out;
        list[5] = &self.b_out;
        var index: usize = 6;
        for (self.layers) |*layer| {
            for (&layer.params) |*p| {
                list[index] = p;
                index += 1;
            }
        }
        return list;
    }

    fn collectParamsConst(self: *const LanguageModel, arena: std.mem.Allocator) ![]*const Param {
        const list = try arena.alloc(*const Param, 6 + self.layers.len * layer_param_count);
        list[0] = &self.tok_emb;
        list[1] = &self.pos_emb;
        list[2] = &self.lnf_gamma;
        list[3] = &self.lnf_beta;
        list[4] = &self.w_out;
        list[5] = &self.b_out;
        var index: usize = 6;
        for (self.layers) |*layer| {
            for (&layer.params) |*p| {
                list[index] = p;
                index += 1;
            }
        }
        return list;
    }

    fn zeroGrad(self: *LanguageModel) void {
        self.tok_emb.zeroGrad();
        self.pos_emb.zeroGrad();
        self.lnf_gamma.zeroGrad();
        self.lnf_beta.zeroGrad();
        self.w_out.zeroGrad();
        self.b_out.zeroGrad();
        for (self.layers) |*layer| {
            for (&layer.params) |*p| p.zeroGrad();
        }
    }

    fn adamStep(self: *LanguageModel) void {
        self.tok_emb.adamStep(self.config, self.step_count);
        self.pos_emb.adamStep(self.config, self.step_count);
        self.lnf_gamma.adamStep(self.config, self.step_count);
        self.lnf_beta.adamStep(self.config, self.step_count);
        self.w_out.adamStep(self.config, self.step_count);
        self.b_out.adamStep(self.config, self.step_count);
        for (self.layers) |*layer| {
            for (&layer.params) |*p| p.adamStep(self.config, self.step_count);
        }
        self.qat_cache_dirty = true;
    }

    /// One training step: predict `targets` from `inputs`, backprop, Adam update.
    /// `inputs` and `targets` must have the same length, from 1 to `context_len`.
    /// Returns the cross-entropy loss before the update.
    pub fn trainStep(self: *LanguageModel, inputs: []const u16, targets: []const u16) !f64 {
        self.beginBatch();
        const loss = try self.accumulateStep(inputs, targets);
        self.finishBatch(0);
        return loss;
    }

    /// Zero the gradients before a batch of `accumulateStep` calls.
    pub fn beginBatch(self: *LanguageModel) void {
        self.zeroGrad();
    }

    /// Forward + backward for one sample, accumulating gradients (no update).
    pub fn accumulateStep(self: *LanguageModel, inputs: []const u16, targets: []const u16) !f64 {
        // Freed (mmap-packed) or read-only zero-copy models are inference-only;
        // never read freed weights or write into read-only mmap memory.
        if (self.w_out.data_freed or !self.w_out.data_owned or self.w_out.data.len == 0)
            return error.InferenceOnlyModel;
        if (inputs.len == 0 or inputs.len != targets.len or inputs.len > self.config.context_len)
            return error.InvalidSequence;

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        if (self.qatActive()) try self.refreshTrinaryTrainingWeights();
        const fwd = try self.forward(arena, inputs, false);
        return self.backward(arena, inputs, targets, fwd);
    }

    /// Clip gradients by global norm (no-op for clip <= 0).
    pub fn clipGradients(self: *LanguageModel, max_norm: f64) void {
        if (!(max_norm > 0)) return;
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const params = self.collectParams(arena_state.allocator()) catch return;
        var total: f64 = 0;
        for (params) |p| {
            for (p.grad) |g| total += g * g;
        }
        const norm = @sqrt(total);
        if (norm <= max_norm or norm == 0) return;
        const scale = max_norm / (norm + 1e-12);
        for (params) |p| {
            for (p.grad) |*g| g.* *= scale;
        }
    }

    /// Scale all accumulated gradients by `factor` (e.g. `1.0 / accum`).
    pub fn scaleGradients(self: *LanguageModel, factor: f64) void {
        if (factor == 1.0) return;
        self.scaleParam(&self.tok_emb, factor);
        self.scaleParam(&self.pos_emb, factor);
        self.scaleParam(&self.lnf_gamma, factor);
        self.scaleParam(&self.lnf_beta, factor);
        self.scaleParam(&self.w_out, factor);
        self.scaleParam(&self.b_out, factor);
        for (self.layers) |*layer| {
            for (&layer.params) |*p| self.scaleParam(p, factor);
        }
    }

    fn scaleParam(_: *LanguageModel, p: *Param, factor: f64) void {
        for (p.grad) |*g| g.* *= factor;
    }

    /// Apply the accumulated gradients (average over `accum` if > 1, clip, Adam update).
    pub fn finishBatch(self: *LanguageModel, grad_clip: f64) void {
        self.finishBatchScaled(grad_clip, 1);
    }

    /// Apply gradients accumulated over `accum` micro-batches.
    pub fn finishBatchScaled(self: *LanguageModel, grad_clip: f64, accum: usize) void {
        if (accum > 1) self.scaleGradients(1.0 / @as(f64, @floatFromInt(accum)));
        self.clipGradients(grad_clip);
        self.step_count += 1;
        self.adamStep();
    }

    /// Cross-entropy loss without changing the weights.
    pub fn evaluate(self: *LanguageModel, allocator: std.mem.Allocator, inputs: []const u16, targets: []const u16) !f64 {
        if (inputs.len == 0 or inputs.len != targets.len or inputs.len > self.config.context_len)
            return error.InvalidSequence;
        if (self.qatActive()) try self.refreshTrinaryTrainingWeights();
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const fwd = try self.forward(arena_state.allocator(), inputs, false);
        return lossFromLogits(fwd.logits, targets, self.config.vocab_size, inputs.len);
    }

    /// Logits for the next token after `tokens` (last position only).
    /// The caller owns the returned slice of length `vocab_size`.
    pub fn nextLogits(self: *LanguageModel, allocator: std.mem.Allocator, tokens: []const u16) ![]f64 {
        if (tokens.len == 0 or tokens.len > self.config.context_len) return error.InvalidSequence;
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const fwd = try self.forward(arena_state.allocator(), tokens, true);
        const vocab = self.config.vocab_size;
        const result = try allocator.alloc(f64, vocab);
        @memcpy(result, fwd.logits[0..vocab]);
        return result;
    }

    /// Like nextLogits but reuses the quantized KV cache across calls when active.
    /// Falls back to nextLogits when the cache is inactive.
    pub fn nextLogitsCached(self: *LanguageModel, allocator: std.mem.Allocator, tokens: []const u16) ![]f64 {
        if (tokens.len == 0 or tokens.len > self.config.context_len) return error.InvalidSequence;
        if (!self.kvCacheActive()) return self.nextLogits(allocator, tokens);

        const cached = self.kv_cached_tokens;
        const cached_len: usize = if (cached) |c| c.len else 0;

        // Determine whether we can reuse a cached prefix.
        var prefix_ok = false;
        if (cached) |c| {
            if (tokens.len >= c.len and c.len > 0) {
                var ok = true;
                for (0..c.len) |i| {
                    if (tokens[i] != c[i]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) prefix_ok = true;
            }
        }

        if (!prefix_ok or cached_len == 0) {
            // Prefill: reset cache and run a full forward over `tokens`.
            self.clearKvCache();
            var arena_state = std.heap.ArenaAllocator.init(allocator);
            defer arena_state.deinit();
            const fwd = try self.forward(arena_state.allocator(), tokens, true);
            const vocab = self.config.vocab_size;
            const result = try allocator.alloc(f64, vocab);
            errdefer allocator.free(result);
            @memcpy(result, fwd.logits[0..vocab]);
            // Record cached tokens with the model allocator so every free uses
            // the same allocator, even when the caller passed a different one.
            const dup = try self.allocator.alloc(u16, tokens.len);
            @memcpy(dup, tokens);
            self.kv_cached_tokens = dup;
            return result;
        }

        if (tokens.len == cached_len + 1) {
            // Incremental: process only the new last token.
            const new_token = tokens[cached_len];
            const pos = cached_len;
            var arena_state = std.heap.ArenaAllocator.init(allocator);
            defer arena_state.deinit();
            const logits = try self.forwardStep(arena_state.allocator(), new_token, pos);
            const vocab = self.config.vocab_size;
            const result = try allocator.alloc(f64, vocab);
            errdefer allocator.free(result);
            @memcpy(result, logits[0..vocab]);
            // Append to cached tokens.
            const new_cached = try self.allocator.alloc(u16, tokens.len);
            @memcpy(new_cached[0..cached_len], self.kv_cached_tokens.?);
            new_cached[cached_len] = new_token;
            if (self.kv_cached_tokens) |t| self.allocator.free(t);
            self.kv_cached_tokens = new_cached;
            return result;
        }

        // Same sequence as the cached prefix: recompute via a full prefill.
        if (tokens.len == cached_len) {
            self.clearKvCache();
            var arena_state = std.heap.ArenaAllocator.init(allocator);
            defer arena_state.deinit();
            const fwd = try self.forward(arena_state.allocator(), tokens, true);
            const vocab = self.config.vocab_size;
            const result = try allocator.alloc(f64, vocab);
            errdefer allocator.free(result);
            @memcpy(result, fwd.logits[0..vocab]);
            const dup = try self.allocator.alloc(u16, tokens.len);
            @memcpy(dup, tokens);
            self.kv_cached_tokens = dup;
            return result;
        }

        // tokens.len > cached_len+1 but the cached prefix matches: process
        // only the missing suffix with single-token steps. This reuses the
        // existing KV entries instead of prefilling the whole window again.
        if (tokens.len > self.config.context_len) return error.InvalidSequence;
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const vocab = self.config.vocab_size;
        const result = try allocator.alloc(f64, vocab);
        errdefer allocator.free(result);
        for (cached_len..tokens.len) |pos| {
            const logits = try self.forwardStep(arena_state.allocator(), tokens[pos], pos);
            @memcpy(result[0..vocab], logits[0..vocab]);
        }
        // Extend the cached token prefix to the full requested sequence.
        const new_cached = try self.allocator.alloc(u16, tokens.len);
        @memcpy(new_cached[0..cached_len], self.kv_cached_tokens.?);
        @memcpy(new_cached[cached_len..], tokens[cached_len..]);
        if (self.kv_cached_tokens) |t| self.allocator.free(t);
        self.kv_cached_tokens = new_cached;
        return result;
    }

    /// Append `max_new` tokens after `prompt`.
    /// `temperature` 0 means pick the most likely token (greedy).
    /// The caller owns the returned token slice, which includes the prompt.
    pub fn generate(
        self: *LanguageModel,
        allocator: std.mem.Allocator,
        prompt: []const u16,
        max_new: usize,
        temperature: f64,
        rng: std.Random,
    ) ![]u16 {
        if (prompt.len == 0) return error.EmptyPrompt;
        for (prompt) |token| {
            if (token >= self.config.vocab_size) return error.InvalidToken;
        }
        // QAT generation reuses one quantized weight snapshot for all tokens.
        if (self.qatActive()) try self.refreshTrinaryTrainingWeights();

        var tokens: std.ArrayList(u16) = .empty;
        defer tokens.deinit(allocator);
        const prompt_start = if (prompt.len > self.config.context_len)
            prompt.len - self.config.context_len
        else
            0;
        try tokens.appendSlice(allocator, prompt[prompt_start..]);

        for (0..max_new) |_| {
            const window_start = if (tokens.items.len > self.config.context_len)
                tokens.items.len - self.config.context_len
            else
                0;
            const logits = try self.nextLogitsCached(allocator, tokens.items[window_start..]);
            defer allocator.free(logits);

            // Light repetition penalty to reduce loops/gibberish.
            const penalty: f64 = 1.15;
            const hist_start = if (tokens.items.len > 64) tokens.items.len - 64 else 0;
            for (tokens.items[hist_start..]) |tok| {
                if (tok >= logits.len) continue;
                if (logits[tok] > 0) logits[tok] /= penalty else logits[tok] *= penalty;
            }

            try tokens.append(allocator, sampleToken(logits, temperature, rng));
        }
        return tokens.toOwnedSlice(allocator);
    }

    /// Encode `prompt` text, generate tokens, and decode them back to text.
    /// The caller owns the returned text.
    pub fn generateText(
        self: *LanguageModel,
        allocator: std.mem.Allocator,
        prompt: []const u8,
        max_new: usize,
        temperature: f64,
        rng: std.Random,
    ) ![]u8 {
        const prompt_tokens = try tokenizer.ByteTokenizer.encode(allocator, prompt);
        defer allocator.free(prompt_tokens);
        const out_tokens = try self.generate(allocator, prompt_tokens, max_new, temperature, rng);
        defer allocator.free(out_tokens);
        return tokenizer.ByteTokenizer.decode(allocator, out_tokens);
    }

    /// Save architecture and compact f32 weights to a binary file (GXLMv2).
    pub fn save(self: *const LanguageModel, io: std.Io, path: []const u8) !void {
        return self.saveFile(io, path, false);
    }

    /// Save architecture, f32 weights, step count, and Adam state (GXLMv2 checkpoint).
    pub fn saveCheckpoint(self: *const LanguageModel, io: std.Io, path: []const u8) !void {
        return self.saveFile(io, path, true);
    }

    fn ternaryCode(v: f64, scale: f64) u8 {
        if (scale <= 0) return 0;
        const t = v / scale;
        if (t > 0.33) return 1; // +1
        if (t < -0.33) return 2; // -1
        return 0; // 0
    }

    fn ternaryDecode(code: u8, scale: f64) f64 {
        return switch (code & 3) {
            1 => scale,
            2 => -scale,
            else => 0.0,
        };
    }

    fn writeTernaryParam(writer: *std.Io.Writer, data: []const f64) !void {
        var max_abs: f64 = 0.0;
        for (data) |v| {
            const a = @abs(v);
            if (a > max_abs) max_abs = a;
        }
        const scale: f32 = @floatCast(max_abs);
        try writeF32(writer, scale);
        // pack 4 values per byte
        var i: usize = 0;
        while (i < data.len) {
            var byte: u8 = 0;
            var k: usize = 0;
            while (k < 4 and i < data.len) : (k += 1) {
                const code: u8 = ternaryCode(data[i], max_abs);
                byte |= @as(u8, code & 3) << @intCast(k * 2);
                i += 1;
            }
            try writer.writeByte(byte);
        }
    }

    fn writeTernaryParamT2(writer: *std.Io.Writer, data: []const f64) !void {
        const n_blocks = (data.len + ternary_block - 1) / ternary_block;
        // per-block scales
        for (0..n_blocks) |b| {
            const start = b * ternary_block;
            const end = @min(start + ternary_block, data.len);
            var max_abs: f64 = 0.0;
            for (data[start..end]) |v| {
                const a = @abs(v);
                if (a > max_abs) max_abs = a;
            }
            try writeF32(writer, @floatCast(max_abs));
        }
        // packed codes
        var i: usize = 0;
        while (i < data.len) {
            var byte: u8 = 0;
            var k: usize = 0;
            while (k < 4 and i < data.len) : (k += 1) {
                const b = i / ternary_block;
                const start = b * ternary_block;
                const end = @min(start + ternary_block, data.len);
                var max_abs: f64 = 0.0;
                for (data[start..end]) |v| {
                    const a = @abs(v);
                    if (a > max_abs) max_abs = a;
                }
                const t = if (max_abs <= 0) 0.0 else data[i] / max_abs;
                const code: u8 = if (t > 0.33) 1 else if (t < -0.33) 2 else 0;
                byte |= @as(u8, code & 3) << @intCast(k * 2);
                i += 1;
            }
            try writer.writeByte(byte);
        }
    }

    fn writeTernaryParamOut(allocator: std.mem.Allocator, writer: *std.Io.Writer, data: []const f64, out_dim: usize) !void {
        const in_dim = data.len / out_dim;
        if (in_dim == 0 or out_dim == 0 or data.len != in_dim * out_dim) return error.InvalidConfig;
        try writer.writeInt(u32, @intCast(out_dim), .little);
        const scales = try allocator.alloc(f32, out_dim);
        defer allocator.free(scales);
        for (0..out_dim) |o| {
            var max_abs: f64 = 0.0;
            for (0..in_dim) |i| {
                const a = @abs(data[i * out_dim + o]);
                if (a > max_abs) max_abs = a;
            }
            scales[o] = @floatCast(max_abs);
            try writeF32(writer, scales[o]);
        }
        // packed codes
        var i: usize = 0;
        while (i < data.len) {
            var byte: u8 = 0;
            var k: usize = 0;
            while (k < 4 and i < data.len) : (k += 1) {
                const o = i % out_dim;
                const s: f64 = @floatCast(scales[o]);
                const t = if (s <= 0) 0.0 else data[i] / s;
                const code: u8 = if (t > 0.33) 1 else if (t < -0.33) 2 else 0;
                byte |= @as(u8, code & 3) << @intCast(k * 2);
                i += 1;
            }
            try writer.writeByte(byte);
        }
    }

    fn readTernaryParamOut(data: []const u8, offset: *usize, out: []f64) !void {
        const rem = remainingBytes(data, offset.*) orelse return error.InvalidFile;
        if (rem < 4) return error.InvalidFile;
        const out_dim: usize = std.mem.readInt(u32, data[offset.*..][0..4], .little);
        offset.* += 4;
        if (out_dim == 0 or out.len % out_dim != 0) return error.InvalidFile;
        const scale_bytes = std.math.mul(usize, out_dim, @sizeOf(f32)) catch return error.InvalidFile;
        const rem_scales = remainingBytes(data, offset.*) orelse return error.InvalidFile;
        if (rem_scales < scale_bytes) return error.InvalidFile;
        const scales_start = offset.*;
        offset.* += scale_bytes;
        var i: usize = 0;
        while (i < out.len) {
            if (offset.* >= data.len) return error.InvalidFile;
            const byte = data[offset.*];
            offset.* += 1;
            var k: usize = 0;
            while (k < 4 and i < out.len) : (k += 1) {
                const code: u8 = (byte >> @intCast(k * 2)) & 3;
                const o = i % out_dim;
                const scale_bits = std.mem.readInt(u32, data[scales_start + o * @sizeOf(f32) ..][0..4], .little);
                const scale: f64 = @floatCast(@as(f32, @bitCast(scale_bits)));
                out[i] = switch (code) {
                    1 => scale,
                    2 => -scale,
                    else => 0.0,
                };
                i += 1;
            }
        }
    }

    fn writeOctalParamOut(allocator: std.mem.Allocator, writer: *std.Io.Writer, data: []const f64, out_dim: usize) !void {
        const in_dim = data.len / out_dim;
        if (in_dim == 0 or out_dim == 0 or data.len != in_dim * out_dim) return error.InvalidConfig;
        try writer.writeInt(u32, @intCast(out_dim), .little);
        const scales = try allocator.alloc(f32, out_dim);
        defer allocator.free(scales);
        for (0..out_dim) |o| {
            var max_abs: f64 = 0.0;
            for (0..in_dim) |i| {
                const a = @abs(data[i * out_dim + o]);
                if (a > max_abs) max_abs = a;
            }
            scales[o] = @floatCast(max_abs / 4.0);
            try writeF32(writer, scales[o]);
        }
        // pack 3-bit codes, 8 weights per 3 bytes
        var bitbuf: u64 = 0;
        var nbits: u6 = 0;
        for (0..data.len) |idx| {
            const o = idx % out_dim;
            const scale: f64 = @floatCast(scales[o]);
            const v = data[idx];
            var q: i8 = 0;
            if (scale > 0) {
                const t = v / scale;
                q = @intFromFloat(@round(t));
                if (q < -4) q = -4;
                if (q > 3) q = 3;
            }
            const code: u8 = @intCast(@as(i16, q) + 4); // 0..7
            bitbuf |= @as(u64, code) << nbits;
            nbits += 3;
            while (nbits >= 8) {
                try writer.writeByte(@intCast(bitbuf & 0xFF));
                bitbuf >>= 8;
                nbits -= 8;
            }
        }
        if (nbits > 0) try writer.writeByte(@intCast(bitbuf & 0xFF));
    }

    fn readOctalParamOut(data: []const u8, offset: *usize, out: []f64) !void {
        const rem = remainingBytes(data, offset.*) orelse return error.InvalidFile;
        if (rem < 4) return error.InvalidFile;
        const out_dim: usize = std.mem.readInt(u32, data[offset.*..][0..4], .little);
        offset.* += 4;
        if (out_dim == 0 or out.len % out_dim != 0) return error.InvalidFile;
        const scale_bytes = std.math.mul(usize, out_dim, @sizeOf(f32)) catch return error.InvalidFile;
        const rem_scales = remainingBytes(data, offset.*) orelse return error.InvalidFile;
        if (rem_scales < scale_bytes) return error.InvalidFile;
        const scales_start = offset.*;
        offset.* += scale_bytes;
        const bits_start = offset.*;
        // advance offset to end of packed bits (ceil(out.len*3/8))
        const total_bits = std.math.mul(usize, out.len, 3) catch return error.InvalidFile;
        const packed_bytes = (std.math.add(usize, total_bits, 7) catch return error.InvalidFile) / 8;
        const rem_bits = remainingBytes(data, offset.*) orelse return error.InvalidFile;
        if (rem_bits < packed_bytes) return error.InvalidFile;
        // bit reader
        var bitpos: usize = 0;
        for (0..out.len) |i| {
            // read 3 bits
            var code: u8 = 0;
            var shift: u3 = 0;
            while (shift < 3) {
                const byte_idx = bits_start + (bitpos / 8);
                const bit_idx = bitpos % 8;
                const avail = 8 - bit_idx;
                const take = @min(avail, 3 - shift);
                const mask = (@as(u8, 1) << @intCast(take)) - 1;
                const bits = (data[byte_idx] >> @intCast(bit_idx)) & mask;
                code |= bits << @intCast(shift);
                bitpos += take;
                shift += @intCast(take);
            }
            const o = i % out_dim;
            const scale_bits = std.mem.readInt(u32, data[scales_start + o * @sizeOf(f32) ..][0..4], .little);
            const scale: f64 = @floatCast(@as(f32, @bitCast(scale_bits)));
            const q: i8 = @as(i8, @intCast(code)) - 4;
            out[i] = @as(f64, @floatFromInt(q)) * scale;
        }
        offset.* = bits_start + packed_bytes;
    }

    fn writeF32Param(writer: *std.Io.Writer, data: []const f64) !void {
        for (data) |v| try writeF32(writer, @floatCast(v));
    }

    fn readF32Param(data: []const u8, offset: *usize, out: []f64) !void {
        const need = std.math.mul(usize, out.len, @sizeOf(f32)) catch return error.InvalidFile;
        const rem = remainingBytes(data, offset.*) orelse return error.InvalidFile;
        if (rem < need) return error.InvalidFile;
        for (out) |*v| v.* = readF32(data, offset);
    }

    fn readTernaryParamT2(data: []const u8, offset: *usize, out: []f64) !void {
        const n_blocks = out.len / ternary_block + @as(usize, if (out.len % ternary_block != 0) 1 else 0);
        const scale_bytes = std.math.mul(usize, n_blocks, @sizeOf(f32)) catch return error.InvalidFile;
        const rem_scales = remainingBytes(data, offset.*) orelse return error.InvalidFile;
        if (rem_scales < scale_bytes) return error.InvalidFile;
        const scales_start = offset.*;
        offset.* += scale_bytes;
        var i: usize = 0;
        while (i < out.len) {
            if (offset.* >= data.len) return error.InvalidFile;
            const byte = data[offset.*];
            offset.* += 1;
            var k: usize = 0;
            while (k < 4 and i < out.len) : (k += 1) {
                const code: u8 = (byte >> @intCast(k * 2)) & 3;
                const b = i / ternary_block;
                const scale_bits = std.mem.readInt(u32, data[scales_start + b * @sizeOf(f32) ..][0..4], .little);
                const scale: f64 = @floatCast(@as(f32, @bitCast(scale_bits)));
                out[i] = switch (code) {
                    1 => scale,
                    2 => -scale,
                    else => 0.0,
                };
                i += 1;
            }
        }
    }

    fn readTernaryParam(data: []const u8, offset: *usize, out: []f64) !void {
        const rem = remainingBytes(data, offset.*) orelse return error.InvalidFile;
        if (rem < @sizeOf(f32)) return error.InvalidFile;
        const scale: f64 = readF32(data, offset);
        var i: usize = 0;
        while (i < out.len) {
            if (offset.* >= data.len) return error.InvalidFile;
            const byte = data[offset.*];
            offset.* += 1;
            var k: usize = 0;
            while (k < 4 and i < out.len) : (k += 1) {
                const code: u8 = (byte >> @intCast(k * 2)) & 3;
                out[i] = ternaryDecode(code, scale);
                i += 1;
            }
        }
    }

    /// Save as ternary-quantized weights (GXLMt1): 2 bits per weight + f32 scale per param.
    /// Much smaller than f32; loads back into the same engine (rule 1: memory efficiency).
    pub fn saveTernary(self: *const LanguageModel, io: std.Io, path: []const u8) !void {
        var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
        defer file.close(io);
        var buffer: [8192]u8 = undefined;
        var file_writer = file.writer(io, &buffer);
        try self.saveTernaryToWriter(&file_writer.interface);
        try file_writer.interface.flush();
    }

    pub const QuantPlan = struct {
        /// per param: true = keep f32, false = ternary
        keep_f32: []bool,
        budget_bytes: usize,
        total_bytes: usize,
        objective: f64,

        pub fn deinit(self: *QuantPlan, allocator: std.mem.Allocator) void {
            allocator.free(self.keep_f32);
        }
    };

    /// Use LP to decide which params stay f32 vs ternary under a size budget.
    /// All params start as ternary; the LP upgrades params to f32 (maximizing
    /// total sensitivity gain) subject to the size budget. The plan always
    /// satisfies total_bytes <= budget_bytes unless even the all-ternary
    /// plan exceeds the budget (error.BudgetTooSmall).
    pub fn planQuantization(self: *const LanguageModel, allocator: std.mem.Allocator, budget_bytes: usize) !QuantPlan {
        const lp = @import("lp.zig");
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const params = try self.collectParamsConst(arena_state.allocator());
        const n = params.len;

        const keep_f32 = try allocator.alloc(bool, n);
        errdefer allocator.free(keep_f32);
        @memset(keep_f32, false);

        // Per-param byte costs (f32 vs ternary) and sensitivity gains.
        const bytes_f32_arr = try arena_state.allocator().alloc(f64, n);
        const bytes_t_arr = try arena_state.allocator().alloc(f64, n);
        const gain_arr = try arena_state.allocator().alloc(f64, n);
        const extra_arr = try arena_state.allocator().alloc(f64, n); // bytes_f32 - bytes_t

        for (params, 0..) |p, i| {
            const len = p.data.len;
            bytes_f32_arr[i] = 1.0 + @as(f64, @floatFromInt(len)) * 4.0;
            const spec = paramStorageForIndex(i, self.config, false);
            const out_dim: usize = if (spec.kind == .ternary_out) spec.out_dim else 1;
            if (out_dim > 1 and len % out_dim != 0) return error.InvalidFile;
            bytes_t_arr[i] = 1.0 + 4.0 + @as(f64, @floatFromInt(out_dim)) * 4.0 + @as(f64, @floatFromInt((len + 3) / 4));
            // f32 keeps values exactly (zero quantization error); the gain
            // of keeping a param f32 is the ternary error it avoids.
            const sens_t = quantizationMse(p.data, out_dim);
            gain_arr[i] = sens_t;
            extra_arr[i] = bytes_f32_arr[i] - bytes_t_arr[i];
        }

        // Start with all params ternary; total = sum of ternary sizes.
        var total: f64 = 0;
        for (0..n) |i| total += bytes_t_arr[i];
        const budget_f: f64 = @floatFromInt(budget_bytes);
        if (total > budget_f) return error.BudgetTooSmall;

        // Params where the ternary form is not smaller must stay f32.
        for (0..n) |i| {
            if (extra_arr[i] <= 0) keep_f32[i] = true;
        }
        total = 0;
        for (0..n) |i| total += if (keep_f32[i]) bytes_f32_arr[i] else bytes_t_arr[i];
        if (total > budget_f) return error.BudgetTooSmall;

        // LP: maximize sum gain_i*y_i  s.t. sum extra_i*y_i <= slack, y_i <= 1.
        // y_i = 1 upgrades param i from ternary to f32.
        const slack: f64 = budget_f - total;
        if (slack > 0) {
            const m = 1 + n;
            const a = try arena_state.allocator().alloc(f64, m * n);
            const bvec = try arena_state.allocator().alloc(f64, m);
            const c = try arena_state.allocator().alloc(f64, n);
            @memset(a, 0.0);
            for (0..n) |i| {
                a[0 * n + i] = if (extra_arr[i] > 0) extra_arr[i] else 0.0;
                a[(1 + i) * n + i] = 1.0;
                c[i] = gain_arr[i];
            }
            bvec[0] = slack;
            for (0..n) |i| bvec[1 + i] = 1.0;
            const res = try lp.maximize(allocator, a, m, n, bvec, c);
            defer allocator.free(res.x);
            for (0..n) |i| {
                if (extra_arr[i] > 0 and res.x[i] >= 0.5) keep_f32[i] = true;
            }
        }

        // Recompute total from the choices and enforce the budget exactly
        // (fractional LP solutions can round past the budget).
        total = 0;
        for (0..n) |i| total += if (keep_f32[i]) bytes_f32_arr[i] else bytes_t_arr[i];
        while (total > budget_f + 1e-6) {
            // unkeep the upgradable param with the smallest gain (loss)
            var worst: ?usize = null;
            for (0..n) |i| {
                if (keep_f32[i] and extra_arr[i] > 0) {
                    if (worst == null or gain_arr[i] < gain_arr[worst.?]) worst = i;
                }
            }
            if (worst == null) break;
            keep_f32[worst.?] = false;
            total -= extra_arr[worst.?];
        }

        // Greedy fill: use the remaining budget by upgrading params with
        // the highest gain (error reduction) first.
        while (true) {
            var best: ?usize = null;
            for (0..n) |i| {
                if (keep_f32[i] or extra_arr[i] <= 0) continue;
                if (total + extra_arr[i] > budget_f + 1e-6) continue;
                if (best == null or gain_arr[i] > gain_arr[best.?]) best = i;
            }
            if (best == null) break;
            keep_f32[best.?] = true;
            total += extra_arr[best.?];
        }

        // Final total and objective.
        var objective: f64 = 0.0;
        total = 0;
        for (0..n) |i| {
            if (keep_f32[i]) {
                total += bytes_f32_arr[i];
                objective += gain_arr[i];
            } else {
                total += bytes_t_arr[i];
            }
        }
        return .{ .keep_f32 = keep_f32, .budget_bytes = budget_bytes, .total_bytes = @intFromFloat(total), .objective = objective };
    }

    fn quantizationMse(data: []const f64, out_dim: usize) f64 {
        if (data.len == 0) return 0;
        var mse: f64 = 0.0;
        if (out_dim > 0 and data.len % out_dim == 0) {
            const in_dim = data.len / out_dim;
            for (0..out_dim) |o| {
                var max_abs: f64 = 0.0;
                for (0..in_dim) |i| {
                    const a = @abs(data[i * out_dim + o]);
                    if (a > max_abs) max_abs = a;
                }
                const scale = max_abs;
                for (0..in_dim) |i| {
                    const v = data[i * out_dim + o];
                    const t = if (scale <= 0) 0.0 else v / scale;
                    const q: f64 = if (t > 0.33) scale else if (t < -0.33) -scale else 0.0;
                    const d = v - q;
                    mse += d * d;
                }
            }
        } else {
            var max_abs: f64 = 0.0;
            for (data) |v| {
                const a = @abs(v);
                if (a > max_abs) max_abs = a;
            }
            for (data) |v| {
                const t = if (max_abs <= 0) 0.0 else v / max_abs;
                const q: f64 = if (t > 0.33) max_abs else if (t < -0.33) -max_abs else 0.0;
                const d = v - q;
                mse += d * d;
            }
        }
        return mse / @as(f64, @floatFromInt(data.len));
    }

    pub fn saveTernaryPlanned(self: *const LanguageModel, io: std.Io, path: []const u8, plan: *const QuantPlan) !void {
        var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
        defer file.close(io);
        var buffer: [8192]u8 = undefined;
        var file_writer = file.writer(io, &buffer);
        try self.saveTernaryPlannedToWriter(&file_writer.interface, plan);
        try file_writer.interface.flush();
    }

    pub fn saveTernaryPlannedToWriter(self: *const LanguageModel, writer: *std.Io.Writer, plan: *const QuantPlan) !void {
        // t3 mixed format, but per-param kind chosen by LP plan
        var header: [save_header_len_t3]u8 = undefined;
        @memcpy(header[0..save_tag_t3.len], save_tag_t3);
        std.mem.writeInt(u32, header[8..12], @intCast(self.config.vocab_size), .little);
        std.mem.writeInt(u32, header[12..16], @intCast(self.config.context_len), .little);
        std.mem.writeInt(u32, header[16..20], @intCast(self.config.embed_dim), .little);
        std.mem.writeInt(u32, header[20..24], @intCast(self.config.n_heads), .little);
        std.mem.writeInt(u32, header[24..28], @intCast(self.config.n_layers), .little);
        std.mem.writeInt(u32, header[28..32], @intCast(self.config.mlp_dim), .little);
        const step_u32: u32 = std.math.cast(u32, self.step_count) orelse std.math.maxInt(u32);
        std.mem.writeInt(u32, header[32..36], step_u32, .little);
        std.mem.writeInt(u32, header[36..40], 0, .little);
        try writer.writeAll(&header);

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const params = try self.collectParamsConst(arena_state.allocator());
        for (params, 0..) |p, idx| {
            if (plan.keep_f32[idx]) {
                try writer.writeByte(@backingInt(ParamStorage.f32_full));
                try writeF32Param(writer, p.data);
            } else {
                const spec = paramStorageForIndex(idx, self.config, false);
                const out_dim: usize = if (spec.kind == .ternary_out) spec.out_dim else 1;
                try writer.writeByte(@backingInt(ParamStorage.ternary_out));
                try writeTernaryParamOut(self.allocator, writer, p.data, out_dim);
            }
        }
    }

    pub fn saveTernaryToWriter(self: *const LanguageModel, writer: *std.Io.Writer) !void {
        if (self.w_out.data_freed or self.w_out.data.len == 0) return error.CannotSaveFreedModel;
        return self.savePackedToWriter(writer, false);
    }

    /// Save as packed mixed weights (GXLMm1): octal attention/output + trinary MLP.
    pub fn saveMixed(self: *const LanguageModel, io: std.Io, path: []const u8) !void {
        var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
        defer file.close(io);
        var buffer: [8192]u8 = undefined;
        var file_writer = file.writer(io, &buffer);
        try self.saveMixedToWriter(&file_writer.interface);
        try file_writer.interface.flush();
    }

    pub fn saveMixedToWriter(self: *const LanguageModel, writer: *std.Io.Writer) !void {
        if (self.w_out.data_freed or self.w_out.data.len == 0) return error.CannotSaveFreedModel;
        return self.savePackedToWriter(writer, true);
    }

    fn savePackedToWriter(self: *const LanguageModel, writer: *std.Io.Writer, mixed: bool) !void {
        if (self.config.vocab_size > std.math.maxInt(u32) or
            self.config.context_len > std.math.maxInt(u32) or
            self.config.embed_dim > std.math.maxInt(u32) or
            self.config.n_heads > std.math.maxInt(u32) or
            self.config.n_layers > std.math.maxInt(u32) or
            self.config.mlp_dim > std.math.maxInt(u32))
            return error.ModelTooLarge;
        var header: [save_header_len_t3]u8 = undefined;
        @memcpy(header[0..save_tag_t3.len], save_tag_t3);
        std.mem.writeInt(u32, header[8..12], @intCast(self.config.vocab_size), .little);
        std.mem.writeInt(u32, header[12..16], @intCast(self.config.context_len), .little);
        std.mem.writeInt(u32, header[16..20], @intCast(self.config.embed_dim), .little);
        std.mem.writeInt(u32, header[20..24], @intCast(self.config.n_heads), .little);
        std.mem.writeInt(u32, header[24..28], @intCast(self.config.n_layers), .little);
        std.mem.writeInt(u32, header[28..32], @intCast(self.config.mlp_dim), .little);
        const step_u32: u32 = std.math.cast(u32, self.step_count) orelse std.math.maxInt(u32);
        std.mem.writeInt(u32, header[32..36], step_u32, .little);
        const packed_prec: u32 = @backingInt(if (mixed) PrecisionMode.mixed else PrecisionMode.trinary);
        std.mem.writeInt(u32, header[36..40], packed_prec << flag_precision_shift, .little);
        try writer.writeAll(&header);

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const params = try self.collectParamsConst(arena_state.allocator());
        for (params, 0..) |p, idx| {
            const spec = paramStorageForIndex(idx, self.config, mixed);
            try writer.writeByte(@backingInt(spec.kind));
            switch (spec.kind) {
                .f32_full => try writeF32Param(writer, p.data),
                .ternary_out => try writeTernaryParamOut(self.allocator, writer, p.data, spec.out_dim),
                .octal_out => try writeOctalParamOut(self.allocator, writer, p.data, spec.out_dim),
            }
        }
    }

    fn saveFile(self: *const LanguageModel, io: std.Io, path: []const u8, include_adam: bool) !void {
        var tmp_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const tmp_path = try std.fmt.bufPrint(&tmp_buf, "{s}.saving", .{path});
        errdefer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        {
            var file = try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
            defer file.close(io);
            var buffer: [8192]u8 = undefined;
            var file_writer = file.writer(io, &buffer);
            try self.saveToWriter(&file_writer.interface, include_adam);
            try file_writer.interface.flush();
        }
        try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
    }

    /// Serialize model as compact GXLMv2 (f32 weights, optional f32 Adam state + step_count).
    pub fn saveToWriter(self: *const LanguageModel, writer: *std.Io.Writer, include_adam: bool) !void {
        if (self.w_out.data_freed or self.w_out.data.len == 0) return error.CannotSaveFreedModel;
        if (self.config.vocab_size > std.math.maxInt(u32) or
            self.config.context_len > std.math.maxInt(u32) or
            self.config.embed_dim > std.math.maxInt(u32) or
            self.config.n_heads > std.math.maxInt(u32) or
            self.config.n_layers > std.math.maxInt(u32) or
            self.config.mlp_dim > std.math.maxInt(u32))
            return error.ModelTooLarge;

        var header: [save_header_len_v2]u8 = undefined;
        @memcpy(header[0..save_tag_v2.len], save_tag_v2);
        std.mem.writeInt(u32, header[8..12], @intCast(self.config.vocab_size), .little);
        std.mem.writeInt(u32, header[12..16], @intCast(self.config.context_len), .little);
        std.mem.writeInt(u32, header[16..20], @intCast(self.config.embed_dim), .little);
        std.mem.writeInt(u32, header[20..24], @intCast(self.config.n_heads), .little);
        std.mem.writeInt(u32, header[24..28], @intCast(self.config.n_layers), .little);
        std.mem.writeInt(u32, header[28..32], @intCast(self.config.mlp_dim), .little);
        const step_u32: u32 = std.math.cast(u32, self.step_count) orelse std.math.maxInt(u32);
        std.mem.writeInt(u32, header[32..36], step_u32, .little);
        const flags: u32 = (if (include_adam) flag_has_adam else 0) | (if (include_adam) flag_has_lr else 0) |
            (@as(u32, @backingInt(self.precision_mode)) << flag_precision_shift);
        std.mem.writeInt(u32, header[36..40], flags, .little);
        try writer.writeAll(&header);

        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const params = try self.collectParamsConst(arena_state.allocator());
        for (params) |p| {
            for (p.data) |value| try writeF32(writer, @floatCast(value));
        }
        if (include_adam) {
            for (params) |p| {
                for (p.m) |value| try writeF32(writer, @floatCast(value));
                for (p.v) |value| try writeF32(writer, @floatCast(value));
            }
            // Persist the current learning rate so resumed runs continue from it
            // instead of jumping back to a fresh base rate.
            try writeF64(writer, self.config.learning_rate);
        }
    }

    /// Load a model from a file written by `save` / `saveCheckpoint` (supports GXLMv1 and GXLMv2).
    /// The caller owns the returned model and must call `deinit`.
    pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !LanguageModel {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size == 0) return error.InvalidFile;
        const mapped = try mapFileReadOnly(io, file, @intCast(stat.size));
        errdefer unmapFile(mapped);
        var model = try loadFromBytesBacked(allocator, mapped, mapped, true);
        model.mmap_data = mapped;
        return model;
    }

    /// Map a file read-only. On Windows, fall back to a page-aligned heap read
    /// because std.posix.mmap is not available there.
    fn mapFileReadOnly(io: std.Io, file: std.Io.File, size: usize) ![]align(std.heap.page_size_min) const u8 {
        if (builtin.os.tag == .windows) {
            const buf = try std.heap.page_allocator.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(std.heap.page_size_min), size);
            errdefer std.heap.page_allocator.free(buf);
            const n = try file.readPositionalAll(io, buf, 0);
            if (n != size) return error.UnexpectedEndOfFile;
            return buf;
        }
        return try std.posix.mmap(
            null,
            size,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            file.handle,
            0,
        );
    }

    fn unmapFile(memory: []align(std.heap.page_size_min) const u8) void {
        if (builtin.os.tag == .windows) {
            std.heap.page_allocator.free(memory);
        } else {
            std.posix.munmap(memory);
        }
    }

    /// Load a model directly from memory (supports GXLMv1 f64, GXLMv2 f32, GXLMt1 ternary).
    /// Weights are copied into heap-owned buffers; steady-state RAM equals the
    /// full model size. mmap-backed loading only reduces peak load RAM.
    pub fn loadFromBytes(allocator: std.mem.Allocator, data: []const u8) !LanguageModel {
        return loadFromBytesImpl(allocator, data, null, false);
    }

    /// Load a model directly from memory, optionally zero-copying V1 (f64) weights
    /// into `backing` (e.g. a read-only mmap). When zero-copy is used, the
    /// returned model's weight data points into `backing` and is NOT freed by
    /// deinit; `backing` must outlive the model. grad/m/v stay heap-allocated.
    /// Inference-only: writing to weight data (training/optimizer step) on a
    /// zero-copied model faults. Other formats fall back to copying.
    /// When `auto_inference` is true and the format is packed, the matching
    /// inference mode is enabled at load (building caches) and, if `backing`
    /// is provided, the f64 weight data is freed to cut steady-state RAM.
    pub fn loadFromBytesBacked(allocator: std.mem.Allocator, data: []const u8, backing: ?[]const u8, auto_inference: bool) !LanguageModel {
        return loadFromBytesImpl(allocator, data, backing, auto_inference);
    }

    fn loadFromBytesImpl(allocator: std.mem.Allocator, data: []const u8, backing: ?[]const u8, auto_inference: bool) !LanguageModel {
        if (data.len < save_header_len_v1) return error.InvalidFile;
        const is_t3 = data.len >= save_header_len_t3 and std.mem.eql(u8, data[0..save_tag_t3.len], save_tag_t3);
        const is_t2 = !is_t3 and data.len >= save_header_len_t2 and std.mem.eql(u8, data[0..save_tag_t2.len], save_tag_t2);
        const is_t1 = !is_t3 and !is_t2 and data.len >= save_header_len_t1 and std.mem.eql(u8, data[0..save_tag_t1.len], save_tag_t1);
        const is_v2 = !is_t3 and !is_t2 and !is_t1 and data.len >= save_header_len_v2 and std.mem.eql(u8, data[0..save_tag_v2.len], save_tag_v2);
        const is_v1 = !is_t3 and !is_t2 and !is_t1 and std.mem.eql(u8, data[0..save_tag_v1.len], save_tag_v1);
        if (!is_t3 and !is_t2 and !is_t1 and !is_v2 and !is_v1) return error.InvalidFile;
        var saw_octal: bool = false;

        const cfg = Config{
            .vocab_size = std.mem.readInt(u32, data[8..12], .little),
            .context_len = std.mem.readInt(u32, data[12..16], .little),
            .embed_dim = std.mem.readInt(u32, data[16..20], .little),
            .n_heads = std.mem.readInt(u32, data[20..24], .little),
            .n_layers = std.mem.readInt(u32, data[24..28], .little),
            .mlp_dim = std.mem.readInt(u32, data[28..32], .little),
        };
        cfg.validate() catch return error.InvalidFile;

        const header_len: usize = if (is_v2 or is_t1 or is_t2 or is_t3) save_header_len_v2 else save_header_len_v1;
        const step_count: usize = if (is_v2 or is_t1 or is_t2 or is_t3) std.mem.readInt(u32, data[32..36], .little) else 0;
        const flags: u32 = if (is_v2 or is_t3) std.mem.readInt(u32, data[36..40], .little) else 0;
        const has_adam = is_v2 and (flags & flag_has_adam) != 0;
        const has_lr = is_v2 and (flags & flag_has_lr) != 0;
        const is_packed = is_t1 or is_t2 or is_t3;
        const value_count = paramCountForConfig(cfg) catch return error.InvalidFile;

        // Validate the payload size before allocating the model so malformed
        // headers cannot trigger huge allocations.
        if (is_packed) {
            const payload_len = data.len - header_len;
            // Every packed weight uses at least 2 bits (4 weights per byte).
            const max_weights = std.math.mul(usize, payload_len, 4) catch return error.InvalidFile;
            if (value_count > max_weights) return error.InvalidFile;
        } else {
            const scalar_size: usize = if (is_v2) @sizeOf(f32) else @sizeOf(f64);
            const mult: usize = if (has_adam) 3 else 1;
            const total_values = std.math.mul(usize, value_count, mult) catch return error.InvalidFile;
            const value_bytes = std.math.mul(usize, total_values, scalar_size) catch return error.InvalidFile;
            const lr_bytes: usize = if (has_lr) @sizeOf(f64) else 0;
            const payload_bytes = std.math.add(usize, value_bytes, lr_bytes) catch return error.InvalidFile;
            const expected_len = std.math.add(usize, header_len, payload_bytes) catch return error.InvalidFile;
            if (data.len != expected_len) return error.InvalidFile;
        }

        var prng = std.Random.DefaultPrng.init(0);
        var model = try LanguageModel.init(allocator, cfg, prng.random());
        errdefer model.deinit();
        model.step_count = step_count;
        const precision_bits: u32 = (flags & flag_precision_mask) >> flag_precision_shift;
        model.precision_mode = switch (precision_bits) {
            1 => .float,
            2 => .octal,
            3 => .mixed,
            4 => .trinary,
            5 => .binary,
            else => .unknown,
        };
        if (is_t1 or is_t2) model.precision_mode = .trinary;

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const params = try model.collectParams(arena_state.allocator());
        var offset: usize = header_len;
        if (is_t3) {
            for (params) |p| {
                if (offset >= data.len) return error.InvalidFile;
                const kind: ParamStorage = switch (data[offset]) {
                    0 => .f32_full,
                    1 => .ternary_out,
                    2 => .octal_out,
                    else => return error.InvalidFile,
                };
                offset += 1;
                const start = offset;
                switch (kind) {
                    .f32_full => try readF32Param(data, &offset, p.data),
                    .ternary_out => {
                        try readTernaryParamOut(data, &offset, p.data);
                        if (backing != null) {
                            p.packed_kind = .ternary_out;
                            p.packed_bytes = data[start..offset];
                        }
                    },
                    .octal_out => {
                        try readOctalParamOut(data, &offset, p.data);
                        if (backing != null) {
                            p.packed_kind = .octal_out;
                            p.packed_bytes = data[start..offset];
                        }
                    },
                }
                if (kind == .octal_out) saw_octal = true;
            }
            if (offset != data.len) return error.InvalidFile;
            if (model.precision_mode == .unknown) {
                model.precision_mode = if (saw_octal) .mixed else .trinary;
            }
            if (backing == null) try model.buildTernaryCaches();
        } else if (is_t2) {
            for (params) |p| {
                const start = offset;
                try readTernaryParamT2(data, &offset, p.data);
                if (backing != null) {
                    p.packed_kind = .ternary_block;
                    p.packed_bytes = data[start..offset];
                }
            }
            if (offset != data.len) return error.InvalidFile;
            if (backing == null) try model.buildTernaryCaches();
        } else if (is_t1) {
            for (params) |p| {
                const start = offset;
                try readTernaryParam(data, &offset, p.data);
                if (backing != null) {
                    p.packed_kind = .ternary_single;
                    p.packed_bytes = data[start..offset];
                }
            }
            if (offset != data.len) return error.InvalidFile;
            if (backing == null) try model.buildTernaryCaches();
        } else {
            if (is_v2) {
                for (params) |p| {
                    for (p.data) |*value| value.* = readF32(data, &offset);
                }
                if (has_adam) {
                    for (params) |p| {
                        for (p.m) |*value| value.* = readF32(data, &offset);
                        for (p.v) |*value| value.* = readF32(data, &offset);
                    }
                }
                if (has_lr) model.config.learning_rate = readF64(data, &offset);
            } else {
                // V1 stores raw f64 weights. When a backing buffer is provided
                // and aligned, point params directly into it (zero-copy, read-only).
                const src = if (backing) |b| b else data;
                const aligned = (@intFromPtr(src.ptr) % @alignOf(f64) == 0) and src.len == data.len;
                if (backing != null and aligned) {
                    var off: usize = header_len;
                    for (params) |p| {
                        const n = p.data.len;
                        const slice_ptr: [*]f64 = @ptrCast(@alignCast(@constCast(src[off..].ptr)));
                        allocator.free(p.data);
                        p.data = slice_ptr[0..n];
                        p.data_owned = false;
                        off += n * @sizeOf(f64);
                    }
                    if (off != data.len) return error.InvalidFile;
                } else {
                    for (params) |p| {
                        for (p.data) |*value| {
                            const bits = std.mem.readInt(u64, data[offset..][0..@sizeOf(f64)], .little);
                            value.* = @bitCast(bits);
                            offset += @sizeOf(f64);
                        }
                    }
                }
            }
        }

        // Auto-enable inference for packed formats so caches are built and
        // (for mmap-backed models) the f64 weight data can be freed.
        if (auto_inference and (is_t1 or is_t2 or is_t3)) {
            const is_mixed = is_t3 and (saw_octal or model.precision_mode == .mixed);
            // For mmap-backed (zero-copy) packed models, skip building decoded
            // caches; inference reads directly from the packed bytes. For
            // heap-loaded models, build caches as before.
            if (backing == null) {
                if (is_mixed) {
                    try model.enableMixedInference();
                } else if (saw_octal) {
                    try model.enableOctalInference();
                } else {
                    try model.enableTrinaryInference();
                }
            }
            if (backing != null) {
                // Free the f64 master weights for packed params; the inference
                // caches (trit/oct/ternary_i8) now hold the weights. tok_emb,
                // pos_emb, lnf_gamma/beta and b_out stay (needed by forward).
                if (model.w_out.data_owned and !model.w_out.data_freed) {
                    model.allocator.free(model.w_out.data);
                    model.w_out.data = &[_]f64{};
                }
                model.w_out.data_owned = false;
                model.w_out.data_freed = true;
                for (model.layers) |*layer| {
                    for (&layer.params) |*p| {
                        if (p.trit != null or p.oct != null or p.ternary_i8 != null or p.packed_bytes != null) {
                            if (p.data_owned and !p.data_freed) {
                                model.allocator.free(p.data);
                                p.data = &[_]f64{};
                            }
                            p.data_owned = false;
                            p.data_freed = true;
                        }
                    }
                }
                model.inference_locked = true;
                // Ensure zero-copy models never carry (possibly stale) qkv caches.
                for (model.layers) |*layer| layer.qkv_cache = null;
            }
        }

        return model;
    }

    fn forward(self: *LanguageModel, arena: std.mem.Allocator, tokens: []const u16, last_only: bool) !ForwardResult {
        const cfg = self.config;
        if (tokens.len == 0 or tokens.len > cfg.context_len) return error.InvalidSequence;
        for (tokens) |token| {
            if (token >= cfg.vocab_size) return error.InvalidToken;
        }
        const t_count = tokens.len;
        const dim = cfg.embed_dim;
        const heads = cfg.n_heads;
        const head_dim = dim / heads;
        const mlp = cfg.mlp_dim;

        var x = try arena.alloc(f64, t_count * dim);
        for (0..t_count) |t| {
            const token: usize = tokens[t];
            for (0..dim) |d| {
                x[t * dim + d] = self.tok_emb.data[token * dim + d] + self.pos_emb.data[t * dim + d];
            }
        }

        // A full forward overwrites the KV cache, so the old cached token
        // list is no longer valid.
        if (self.kv_cached_tokens) |t| {
            self.allocator.free(t);
            self.kv_cached_tokens = null;
        }

        // Grow quantized KV cache if needed, then reset length counters for this pass.
        if (self.kvCacheActive()) {
            const kc = &self.kv_cache.?;
            if (kc.capacity < t_count) {
                const mode = kc.mode;
                kc.deinit();
                self.kv_cache = null;
                self.kv_cache = try KvCache.init(self.allocator, mode, self.layers.len, t_count, dim);
            }
            self.kv_cache.?.reset();
        }

        const acts = try arena.alloc(LayerAct, self.layers.len);
        for (self.layers, 0..) |*layer, li| {
            const ln1 = try arena.alloc(f64, t_count * dim);
            const ln1_xhat = try arena.alloc(f64, t_count * dim);
            const ln1_inv = try arena.alloc(f64, t_count);
            for (0..t_count) |t| {
                layerNormForward(
                    x[t * dim .. (t + 1) * dim],
                    layer.data(P.ln1_gamma),
                    layer.data(P.ln1_beta),
                    ln1[t * dim .. (t + 1) * dim],
                    ln1_xhat[t * dim .. (t + 1) * dim],
                    &ln1_inv[t],
                );
            }

            const q = try arena.alloc(f64, t_count * dim);
            const wq = layer.weight(P.wq);
            const wk = layer.weight(P.wk);
            const wv = layer.weight(P.wv);
            const bq = layer.data(P.bq);
            const bk = layer.data(P.bk);
            const bv = layer.data(P.bv);

            // Optional full f64 K/V arrays (only when no quantized KV cache).
            var k: ?[]f64 = null;
            var v: ?[]f64 = null;
            if (!self.kvCacheActive()) {
                k = try arena.alloc(f64, t_count * dim);
                v = try arena.alloc(f64, t_count * dim);
                if (!fusedQKVInt8(self.allocator, arena, layer, ln1, bq, bk, bv, q, k.?, v.?, t_count, dim)) {
                    try linearForward(ln1, wq, bq, q, t_count, dim, dim, self.qatActive());
                    try linearForward(ln1, wk, bk, k.?, t_count, dim, dim, self.qatActive());
                    try linearForward(ln1, wv, bv, v.?, t_count, dim, dim, self.qatActive());
                }
            } else {
                // Project Q, K, V in batch (fused when available), then store K/V
                // into the quantized cache for future incremental steps. Keep the
                // full-precision K/V arrays for this pass's attention to avoid
                // per-token dequantization.
                k = try arena.alloc(f64, t_count * dim);
                v = try arena.alloc(f64, t_count * dim);
                if (!fusedQKVInt8(self.allocator, arena, layer, ln1, bq, bk, bv, q, k.?, v.?, t_count, dim)) {
                    try linearForward(ln1, wq, bq, q, t_count, dim, dim, self.qatActive());
                    try linearForward(ln1, wk, bk, k.?, t_count, dim, dim, self.qatActive());
                    try linearForward(ln1, wv, bv, v.?, t_count, dim, dim, self.qatActive());
                }
                const kc = &self.kv_cache.?;
                const kbuf = try arena.alloc(f64, dim);
                const vbuf = try arena.alloc(f64, dim);
                for (0..t_count) |tt| {
                    @memcpy(kbuf, k.?[tt * dim .. (tt + 1) * dim]);
                    @memcpy(vbuf, v.?[tt * dim .. (tt + 1) * dim]);
                    kc.store(li, tt, kbuf, vbuf);
                }
                // Dequantize all cached tokens once for attention (exact match
                // with the incremental path, no per-(head,query) dequant).
            }

            // Full-precision K/V for attention: in the cache path these are the
            // dequantized cache contents (exact match with incremental path).
            var k_all: []f64 = undefined;
            var v_all: []f64 = undefined;
            if (self.kvCacheActive()) {
                k_all = try arena.alloc(f64, t_count * dim);
                v_all = try arena.alloc(f64, t_count * dim);
                const kc = &self.kv_cache.?;
                for (0..t_count) |tt| {
                    kc.dequantK(li, tt, k_all[tt * dim .. (tt + 1) * dim]);
                    kc.dequantV(li, tt, v_all[tt * dim .. (tt + 1) * dim]);
                }
            } else {
                k_all = k.?;
                v_all = v.?;
            }
            const attn_probs = try arena.alloc(f64, heads * t_count * t_count);
            @memset(attn_probs, 0.0);
            const attn_ctx = try arena.alloc(f64, t_count * dim);
            const inv_sqrt = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
            for (0..heads) |h| {
                const h_off = h * head_dim;
                const h_base = h * t_count * t_count;
                for (0..t_count) |t| {
                    var max_score: f64 = -1e308;
                    const q_row = q[t * dim + h_off ..][0..head_dim];
                    for (0..t + 1) |u| {
                        const k_row = k_all[u * dim + h_off ..][0..head_dim];
                        const score = dotF64(q_row, k_row) * inv_sqrt;
                        attn_probs[h_base + t * t_count + u] = score;
                        if (score > max_score) max_score = score;
                    }
                    var sum_exp: f64 = 0.0;
                    for (0..t + 1) |u| {
                        const e = @exp(attn_probs[h_base + t * t_count + u] - max_score);
                        attn_probs[h_base + t * t_count + u] = e;
                        sum_exp += e;
                    }
                    for (0..t + 1) |u| {
                        attn_probs[h_base + t * t_count + u] /= sum_exp;
                    }
                    const ctx_row = attn_ctx[t * dim + h_off ..][0..head_dim];
                    @memset(ctx_row, 0.0);
                    for (0..t + 1) |u| {
                        const prob = attn_probs[h_base + t * t_count + u];
                        const v_row = v_all[u * dim + h_off ..][0..head_dim];
                        axpy(ctx_row, prob, v_row);
                    }
                }
            }

            const attn_out = try arena.alloc(f64, t_count * dim);
            try linearForward(attn_ctx, layer.weight(P.wo), layer.data(P.bo), attn_out, t_count, dim, dim, self.qatActive());
            const x1 = try arena.alloc(f64, t_count * dim);
            for (0..t_count * dim) |i| x1[i] = x[i] + attn_out[i];

            const ln2 = try arena.alloc(f64, t_count * dim);
            const ln2_xhat = try arena.alloc(f64, t_count * dim);
            const ln2_inv = try arena.alloc(f64, t_count);
            for (0..t_count) |t| {
                layerNormForward(
                    x1[t * dim .. (t + 1) * dim],
                    layer.data(P.ln2_gamma),
                    layer.data(P.ln2_beta),
                    ln2[t * dim .. (t + 1) * dim],
                    ln2_xhat[t * dim .. (t + 1) * dim],
                    &ln2_inv[t],
                );
            }

            const mlp_pre = try arena.alloc(f64, t_count * mlp);
            const mlp_act = try arena.alloc(f64, t_count * mlp);
            try linearForward(ln2, layer.weight(P.w1), layer.data(P.b1), mlp_pre, t_count, dim, mlp, self.qatActive());
            for (mlp_pre, 0..) |z, i| mlp_act[i] = if (z > 0.0) z else 0.0;

            const mlp_out = try arena.alloc(f64, t_count * dim);
            try linearForward(mlp_act, layer.weight(P.w2), layer.data(P.b2), mlp_out, t_count, mlp, dim, self.qatActive());
            const x2 = try arena.alloc(f64, t_count * dim);
            for (0..t_count * dim) |i| x2[i] = x1[i] + mlp_out[i];

            acts[li] = .{
                .ln1 = ln1,
                .ln1_xhat = ln1_xhat,
                .ln1_inv = ln1_inv,
                .q = q,
                .k = k orelse &.{},
                .v = v orelse &.{},
                .attn_probs = attn_probs,
                .attn_ctx = attn_ctx,
                .x1 = x1,
                .ln2 = ln2,
                .ln2_xhat = ln2_xhat,
                .ln2_inv = ln2_inv,
                .mlp_pre = mlp_pre,
                .mlp_act = mlp_act,
                .x2 = x2,
            };
            x = x2;
        }

        const lnf_xhat = try arena.alloc(f64, t_count * dim);
        const lnf_inv = try arena.alloc(f64, t_count);
        const lnf_out = try arena.alloc(f64, t_count * dim);
        const last_t: usize = t_count - 1;
        if (last_only) {
            layerNormForward(
                x[last_t * dim .. (last_t + 1) * dim],
                self.lnf_gamma.data,
                self.lnf_beta.data,
                lnf_out[last_t * dim .. (last_t + 1) * dim],
                lnf_xhat[last_t * dim .. (last_t + 1) * dim],
                &lnf_inv[last_t],
            );
        } else {
            for (0..t_count) |t| {
                layerNormForward(
                    x[t * dim .. (t + 1) * dim],
                    self.lnf_gamma.data,
                    self.lnf_beta.data,
                    lnf_out[t * dim .. (t + 1) * dim],
                    lnf_xhat[t * dim .. (t + 1) * dim],
                    &lnf_inv[t],
                );
            }
        }
        const logits_count: usize = if (last_only) 1 else t_count;
        const logits = try arena.alloc(f64, logits_count * cfg.vocab_size);
        if (last_only) {
            const last_ln = lnf_out[(t_count - 1) * dim .. t_count * dim];
            try linearForward(last_ln, &self.w_out, self.b_out.data, logits, 1, dim, cfg.vocab_size, self.qatActive());
        } else {
            try linearForward(lnf_out, &self.w_out, self.b_out.data, logits, t_count, dim, cfg.vocab_size, self.qatActive());
        }

        return .{
            .acts = acts,
            .lnf_xhat = lnf_xhat,
            .lnf_inv = lnf_inv,
            .lnf_out = lnf_out,
            .logits = logits,
        };
    }

    /// Single-token forward that appends to the quantized KV cache at position `pos`.
    /// Returns logits for the new token (arena-owned, length vocab_size).
    fn forwardStep(self: *LanguageModel, arena: std.mem.Allocator, token: u16, pos: usize) ![]f64 {
        const cfg = self.config;
        if (token >= cfg.vocab_size) return error.InvalidToken;
        if (pos >= cfg.context_len) return error.InvalidSequence;
        const dim = cfg.embed_dim;
        const heads = cfg.n_heads;
        const head_dim = dim / heads;
        const mlp = cfg.mlp_dim;
        const vocab = cfg.vocab_size;
        const inv_sqrt = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));

        const kc = &self.kv_cache.?; // must be active

        // Reusable per-token buffers (allocated once, reused across layers).
        const cur_x = try arena.alloc(f64, dim);
        for (0..dim) |d| cur_x[d] = self.tok_emb.data[token * dim + d] + self.pos_emb.data[pos * dim + d];

        const ln1 = try arena.alloc(f64, dim);
        const ln1_xhat = try arena.alloc(f64, dim);
        const q = try arena.alloc(f64, dim);
        const k = try arena.alloc(f64, dim);
        const v = try arena.alloc(f64, dim);
        const attn_ctx = try arena.alloc(f64, dim);
        const attn_out = try arena.alloc(f64, dim);
        const x1 = try arena.alloc(f64, dim);
        const ln2 = try arena.alloc(f64, dim);
        const ln2_xhat = try arena.alloc(f64, dim);
        const mlp_pre = try arena.alloc(f64, mlp);
        const mlp_act = try arena.alloc(f64, mlp);
        const mlp_out = try arena.alloc(f64, dim);
        const x2 = try arena.alloc(f64, dim);
        const scores = try arena.alloc(f64, pos + 1);
        const lnf_out = try arena.alloc(f64, dim);
        const lnf_xhat = try arena.alloc(f64, dim);

        for (self.layers, 0..) |*layer, li| {
            var ln1_inv: f64 = 0;
            layerNormForward(cur_x, layer.data(P.ln1_gamma), layer.data(P.ln1_beta), ln1, ln1_xhat, &ln1_inv);

            const wq = layer.weight(P.wq);
            const wk = layer.weight(P.wk);
            const wv = layer.weight(P.wv);
            const bq = layer.data(P.bq);
            const bk = layer.data(P.bk);
            const bv = layer.data(P.bv);
            if (!fusedQKVInt8(self.allocator, arena, layer, ln1, bq, bk, bv, q, k, v, 1, dim)) {
                try linearForward(ln1, wq, bq, q, 1, dim, dim, self.qatActive());
                try linearForward(ln1, wk, bk, k, 1, dim, dim, self.qatActive());
                try linearForward(ln1, wv, bv, v, 1, dim, dim, self.qatActive());
            }

            kc.store(li, pos, k, v);

            // Dequantize all cached K/V for this layer once (not per head).
            const Kall = try arena.alloc(f64, (pos + 1) * dim);
            const Vall = try arena.alloc(f64, (pos + 1) * dim);
            for (0..pos + 1) |u| {
                kc.dequantK(li, u, Kall[u * dim .. (u + 1) * dim]);
                kc.dequantV(li, u, Vall[u * dim .. (u + 1) * dim]);
            }
            @memset(attn_ctx, 0.0);
            for (0..heads) |h| {
                const h_off = h * head_dim;
                var max_score: f64 = -1e308;
                const q_head = q[h_off..][0..head_dim];
                for (0..pos + 1) |u| {
                    const k_row = Kall[u * dim + h_off ..][0..head_dim];
                    const score = dotF64(q_head, k_row) * inv_sqrt;
                    scores[u] = score;
                    if (score > max_score) max_score = score;
                }
                var sum_exp: f64 = 0.0;
                for (0..pos + 1) |u| {
                    const e = @exp(scores[u] - max_score);
                    scores[u] = e;
                    sum_exp += e;
                }
                for (0..pos + 1) |u| scores[u] /= sum_exp;

                const ctx_head = attn_ctx[h_off..][0..head_dim];
                @memset(ctx_head, 0.0);
                for (0..pos + 1) |u| {
                    const prob = scores[u];
                    const v_row = Vall[u * dim + h_off ..][0..head_dim];
                    axpy(ctx_head, prob, v_row);
                }
            }

            try linearForward(attn_ctx, layer.weight(P.wo), layer.data(P.bo), attn_out, 1, dim, dim, self.qatActive());
            for (0..dim) |d| x1[d] = cur_x[d] + attn_out[d];

            var ln2_inv: f64 = 0;
            layerNormForward(x1, layer.data(P.ln2_gamma), layer.data(P.ln2_beta), ln2, ln2_xhat, &ln2_inv);

            try linearForward(ln2, layer.weight(P.w1), layer.data(P.b1), mlp_pre, 1, dim, mlp, self.qatActive());
            for (0..mlp) |i| mlp_act[i] = if (mlp_pre[i] > 0.0) mlp_pre[i] else 0.0;
            try linearForward(mlp_act, layer.weight(P.w2), layer.data(P.b2), mlp_out, 1, mlp, dim, self.qatActive());

            for (0..dim) |d| x2[d] = x1[d] + mlp_out[d];
            // swap cur_x <-> x2 by copy
            for (0..dim) |d| cur_x[d] = x2[d];
        }

        var lnf_inv: f64 = 0;
        layerNormForward(cur_x, self.lnf_gamma.data, self.lnf_beta.data, lnf_out, lnf_xhat, &lnf_inv);

        const logits = try arena.alloc(f64, vocab);
        try linearForward(lnf_out, &self.w_out, self.b_out.data, logits, 1, dim, vocab, self.qatActive());
        return logits;
    }

    // Backprop through the output layer, every transformer layer, and embeddings.
    // Adds into parameter `.grad` buffers and returns the cross-entropy loss.
    fn backward(
        self: *LanguageModel,
        arena: std.mem.Allocator,
        tokens: []const u16,
        targets: []const u16,
        fwd: ForwardResult,
    ) !f64 {
        const cfg = self.config;
        const t_count = tokens.len;
        const dim = cfg.embed_dim;
        const vocab = cfg.vocab_size;
        const mlp = cfg.mlp_dim;
        const heads = cfg.n_heads;
        const head_dim = dim / heads;

        const dlogits = try arena.alloc(f64, t_count * vocab);
        const scale = 1.0 / @as(f64, @floatFromInt(t_count));
        var loss: f64 = 0.0;
        for (0..t_count) |t| {
            const target: usize = targets[t];
            if (target >= vocab) return error.InvalidToken;
            const row = fwd.logits[t * vocab .. (t + 1) * vocab];
            var max_v = row[0];
            for (row[1..]) |value| {
                if (value > max_v) max_v = value;
            }
            var sum_exp: f64 = 0.0;
            const drow = dlogits[t * vocab .. (t + 1) * vocab];
            for (row, 0..) |value, vi| {
                const e = @exp(value - max_v);
                drow[vi] = e;
                sum_exp += e;
            }
            loss += -((row[target] - max_v) - @log(sum_exp)) * scale;
            for (0..vocab) |vi| {
                const probability = drow[vi] / sum_exp;
                const one: f64 = if (vi == target) 1.0 else 0.0;
                drow[vi] = (probability - one) * scale;
            }
        }

        const dxf = try arena.alloc(f64, t_count * dim);
        linearBackward(fwd.lnf_out, dxWeight(&self.w_out, self.qatActive()), dlogits, dxf, self.w_out.grad, self.b_out.grad, t_count, dim, vocab);

        var d_x = try arena.alloc(f64, t_count * dim);
        for (0..t_count) |t| {
            layerNormBackward(
                dxf[t * dim .. (t + 1) * dim],
                self.lnf_gamma.data,
                fwd.lnf_xhat[t * dim .. (t + 1) * dim],
                fwd.lnf_inv[t],
                self.lnf_gamma.grad,
                self.lnf_beta.grad,
                d_x[t * dim .. (t + 1) * dim],
            );
        }

        // Work from the last layer back to the first.
        for (0..self.layers.len) |rev| {
            const li = self.layers.len - 1 - rev;
            const layer = &self.layers[li];
            const act = fwd.acts[li];

            // MLP block: x2 = x1 + W2 * relu(W1 * LN2(x1) + b1) + b2
            const d_mlp_act = try arena.alloc(f64, t_count * mlp);
            linearBackward(act.mlp_act, dxWeight(layer.weight(P.w2), self.qatActive()), d_x, d_mlp_act, layer.grad(P.w2), layer.grad(P.b2), t_count, mlp, dim);

            const d_mlp_pre = try arena.alloc(f64, t_count * mlp);
            for (0..t_count * mlp) |i| {
                d_mlp_pre[i] = if (act.mlp_pre[i] > 0.0) d_mlp_act[i] else 0.0;
            }

            const d_ln2 = try arena.alloc(f64, t_count * dim);
            linearBackward(act.ln2, dxWeight(layer.weight(P.w1), self.qatActive()), d_mlp_pre, d_ln2, layer.grad(P.w1), layer.grad(P.b1), t_count, dim, mlp);

            const d_ln2_in = try arena.alloc(f64, t_count * dim);
            for (0..t_count) |t| {
                layerNormBackward(
                    d_ln2[t * dim .. (t + 1) * dim],
                    layer.data(P.ln2_gamma),
                    act.ln2_xhat[t * dim .. (t + 1) * dim],
                    act.ln2_inv[t],
                    layer.grad(P.ln2_gamma),
                    layer.grad(P.ln2_beta),
                    d_ln2_in[t * dim .. (t + 1) * dim],
                );
            }

            const d_x1 = try arena.alloc(f64, t_count * dim);
            for (0..t_count * dim) |i| d_x1[i] = d_x[i] + d_ln2_in[i];

            // Attention block: x1 = x + Wo * attention(Q, K, V) + bo
            const d_attn_ctx = try arena.alloc(f64, t_count * dim);
            linearBackward(act.attn_ctx, dxWeight(layer.weight(P.wo), self.qatActive()), d_x1, d_attn_ctx, layer.grad(P.wo), layer.grad(P.bo), t_count, dim, dim);

            const dq = try arena.alloc(f64, t_count * dim);
            const dk = try arena.alloc(f64, t_count * dim);
            const dv = try arena.alloc(f64, t_count * dim);
            try attentionBackward(arena, t_count, dim, heads, head_dim, act.q, act.k, act.v, act.attn_probs, d_attn_ctx, dq, dk, dv);

            const d_ln1 = try arena.alloc(f64, t_count * dim);
            @memset(d_ln1, 0.0);
            const d_ln1_tmp = try arena.alloc(f64, t_count * dim);

            linearBackward(act.ln1, dxWeight(layer.weight(P.wq), self.qatActive()), dq, d_ln1_tmp, layer.grad(P.wq), layer.grad(P.bq), t_count, dim, dim);
            for (0..t_count * dim) |i| d_ln1[i] += d_ln1_tmp[i];
            linearBackward(act.ln1, dxWeight(layer.weight(P.wk), self.qatActive()), dk, d_ln1_tmp, layer.grad(P.wk), layer.grad(P.bk), t_count, dim, dim);
            for (0..t_count * dim) |i| d_ln1[i] += d_ln1_tmp[i];
            linearBackward(act.ln1, dxWeight(layer.weight(P.wv), self.qatActive()), dv, d_ln1_tmp, layer.grad(P.wv), layer.grad(P.bv), t_count, dim, dim);
            for (0..t_count * dim) |i| d_ln1[i] += d_ln1_tmp[i];

            const d_ln1_in = try arena.alloc(f64, t_count * dim);
            for (0..t_count) |t| {
                layerNormBackward(
                    d_ln1[t * dim .. (t + 1) * dim],
                    layer.data(P.ln1_gamma),
                    act.ln1_xhat[t * dim .. (t + 1) * dim],
                    act.ln1_inv[t],
                    layer.grad(P.ln1_gamma),
                    layer.grad(P.ln1_beta),
                    d_ln1_in[t * dim .. (t + 1) * dim],
                );
            }

            const d_x_prev = try arena.alloc(f64, t_count * dim);
            for (0..t_count * dim) |i| d_x_prev[i] = d_x1[i] + d_ln1_in[i];
            d_x = d_x_prev;
        }

        for (0..t_count) |t| {
            const token: usize = tokens[t];
            for (0..dim) |d| {
                self.tok_emb.grad[token * dim + d] += d_x[t * dim + d];
                self.pos_emb.grad[t * dim + d] += d_x[t * dim + d];
            }
        }
        return loss;
    }
};

fn lossFromLogits(logits: []const f64, targets: []const u16, vocab: usize, t_count: usize) !f64 {
    var loss: f64 = 0.0;
    const scale = 1.0 / @as(f64, @floatFromInt(t_count));
    for (0..t_count) |t| {
        const target: usize = targets[t];
        if (target >= vocab) return error.InvalidToken;
        const row = logits[t * vocab .. (t + 1) * vocab];
        var max_v = row[0];
        for (row[1..]) |value| {
            if (value > max_v) max_v = value;
        }
        var sum_exp: f64 = 0.0;
        for (row) |value| sum_exp += @exp(value - max_v);
        loss += -((row[target] - max_v) - @log(sum_exp)) * scale;
    }
    return loss;
}

fn writeF32(writer: *std.Io.Writer, value: f32) !void {
    var bytes: [@sizeOf(f32)]u8 = undefined;
    std.mem.writeInt(u32, &bytes, @bitCast(value), .little);
    try writer.writeAll(&bytes);
}

fn remainingBytes(data: []const u8, offset: usize) ?usize {
    if (offset > data.len) return null;
    return data.len - offset;
}

fn readF32(data: []const u8, offset: *usize) f64 {
    const bits = std.mem.readInt(u32, data[offset.*..][0..@sizeOf(f32)], .little);
    offset.* += @sizeOf(f32);
    const v: f32 = @bitCast(bits);
    return @floatCast(v);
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

fn sampleToken(logits: []const f64, temperature: f64, rng: std.Random) u16 {
    if (logits.len == 0) return 0;
    if (temperature <= 0.0 or !std.math.isFinite(temperature)) {
        var best: usize = 0;
        var best_v: f64 = -std.math.inf(f64);
        for (logits, 0..) |value, i| {
            if (std.math.isFinite(value) and value > best_v) {
                best_v = value;
                best = i;
            }
        }
        return @intCast(best);
    }
    var max_v: f64 = -std.math.inf(f64);
    for (logits) |value| {
        if (std.math.isFinite(value) and value > max_v) max_v = value;
    }
    if (!std.math.isFinite(max_v)) return 0;
    var sum: f64 = 0.0;
    for (logits) |value| {
        if (!std.math.isFinite(value)) continue;
        sum += @exp((value - max_v) / temperature);
    }
    if (!(sum > 0.0) or !std.math.isFinite(sum)) return 0;
    var pick = rng.float(f64) * sum;
    var last_valid: usize = 0;
    for (logits, 0..) |value, i| {
        if (!std.math.isFinite(value)) continue;
        last_valid = i;
        pick -= @exp((value - max_v) / temperature);
        if (pick <= 0.0) return @intCast(i);
    }
    return @intCast(last_valid);
}

const LinearFwdCtx = struct {
    x: []const f64,
    w: *const Param,
    b: ?[]const f64,
    out: []f64,
    in_dim: usize,
    out_dim: usize,
    trinary_training: bool,
};

/// Run one row through the opt-in trinary bit-plane kernel when available.
fn quantizeActivationInt8(x_row: []const f64, xq: []i8) f64 {
    var max_abs: f64 = 0.0;
    for (x_row) |v| max_abs = @max(max_abs, @abs(v));
    const inv: f64 = if (max_abs == 0) 0.0 else 127.0 / max_abs;
    const x_scale: f64 = if (max_abs == 0) 1.0 else max_abs / 127.0;
    for (x_row, 0..) |v, i| {
        xq[i] = @intFromFloat(@round(std.math.clamp(v * inv, -127.0, 127.0)));
    }
    return x_scale;
}

const simd_lanes: usize = 4;
const VecF64 = @Vector(simd_lanes, f64);
/// Token rows held in vector registers per weight load in dense matmul tiles.
const matmul_token_tile: usize = 8;

/// Vectorized dot product with scalar tail for arbitrary lengths.
fn dotF64(a: []const f64, b: []const f64) f64 {
    std.debug.assert(a.len == b.len);
    var i: usize = 0;
    var acc: VecF64 = @splat(0.0);
    while (i + simd_lanes <= a.len) : (i += simd_lanes) {
        const av: VecF64 = a[i..][0..simd_lanes].*;
        const bv: VecF64 = b[i..][0..simd_lanes].*;
        acc += av * bv;
    }
    var sum: f64 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// Vectorized sum with scalar tail.
fn sumF64(a: []const f64) f64 {
    var i: usize = 0;
    var acc: VecF64 = @splat(0.0);
    while (i + simd_lanes <= a.len) : (i += simd_lanes) {
        const av: VecF64 = a[i..][0..simd_lanes].*;
        acc += av;
    }
    var sum: f64 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i];
    return sum;
}

/// dst += alpha * src, vectorized over contiguous rows.
fn axpy(dst: []f64, alpha: f64, src: []const f64) void {
    std.debug.assert(dst.len == src.len);
    if (alpha == 0.0) return;
    const av: VecF64 = @splat(alpha);
    var i: usize = 0;
    while (i + simd_lanes <= dst.len) : (i += simd_lanes) {
        const sv: VecF64 = src[i..][0..simd_lanes].*;
        var dv: VecF64 = dst[i..][0..simd_lanes].*;
        dv += av * sv;
        dst[i..][0..simd_lanes].* = dv;
    }
    while (i < dst.len) : (i += 1) dst[i] += alpha * src[i];
}

/// Dense float forward: out[o] = sum_i x[i] * w[i][o] + b[o].
/// Accumulates across output features with SIMD while streaming rows of w.
fn linearForwardFloat(wdata: []const f64, x_row: []const f64, b: ?[]const f64, out_row: []f64, in_dim: usize, out_dim: usize) void {
    if (b) |bb| {
        @memcpy(out_row, bb);
    } else {
        @memset(out_row, 0.0);
    }
    for (0..in_dim) |i| {
        const xi = x_row[i];
        if (xi == 0.0) continue;
        const w_row = wdata[i * out_dim .. (i + 1) * out_dim];
        const xv: VecF64 = @splat(xi);
        var o: usize = 0;
        while (o + simd_lanes <= out_dim) : (o += simd_lanes) {
            const wv: VecF64 = w_row[o..][0..simd_lanes].*;
            var dv: VecF64 = out_row[o..][0..simd_lanes].*;
            dv += xv * wv;
            out_row[o..][0..simd_lanes].* = dv;
        }
        while (o < out_dim) : (o += 1) out_row[o] += xi * w_row[o];
    }
}

/// True when a parameter uses the plain dense f64 path (no packed/quantized cache).
fn isDenseFloatParam(w: *const Param) bool {
    return !w.data_freed and
        w.packed_bytes == null and w.bin == null and w.oct == null and w.trit == null and
        w.ternary_i8 == null and w.ternary_codes == null and w.packed_trit == null;
}

/// Batched dense float matmul with output-stationary vector blocks.
/// Keeps `matmul_token_tile` output rows in registers per weight load, so the
/// weight matrix is streamed once per tile instead of once per token. This is
/// the main training speedup: arithmetic intensity rises with the tile size.
fn linearForwardFloatRange(
    wdata: []const f64,
    x: []const f64,
    b: ?[]const f64,
    out: []f64,
    in_dim: usize,
    out_dim: usize,
    token_start: usize,
    token_end: usize,
) void {
    if (out_dim == 0 or in_dim == 0 or token_start >= token_end) return;
    const vec_out = out_dim - (out_dim % simd_lanes);
    var t = token_start;
    while (t + matmul_token_tile <= token_end) : (t += matmul_token_tile) {
        var o: usize = 0;
        while (o < vec_out) : (o += simd_lanes) {
            var acc: [matmul_token_tile]VecF64 = undefined;
            if (b) |bb| {
                const bv: VecF64 = bb[o..][0..simd_lanes].*;
                inline for (0..matmul_token_tile) |j| acc[j] = bv;
            } else {
                inline for (0..matmul_token_tile) |j| acc[j] = @splat(0.0);
            }
            for (0..in_dim) |i| {
                const wv: VecF64 = wdata[i * out_dim + o ..][0..simd_lanes].*;
                inline for (0..matmul_token_tile) |j| {
                    const xv: VecF64 = @splat(x[(t + j) * in_dim + i]);
                    acc[j] += xv * wv;
                }
            }
            inline for (0..matmul_token_tile) |j| {
                out[(t + j) * out_dim + o ..][0..simd_lanes].* = acc[j];
            }
        }
        while (o < out_dim) : (o += 1) {
            inline for (0..matmul_token_tile) |j| {
                var acc = if (b) |bb| bb[o] else 0.0;
                for (0..in_dim) |i| acc += x[(t + j) * in_dim + i] * wdata[i * out_dim + o];
                out[(t + j) * out_dim + o] = acc;
            }
        }
    }
    while (t < token_end) : (t += 1) {
        const x_row = x[t * in_dim .. (t + 1) * in_dim];
        const out_row = out[t * out_dim .. (t + 1) * out_dim];
        linearForwardFloat(wdata, x_row, b, out_row, in_dim, out_dim);
    }
}

/// Ternary weights multiply int8 activations (symmetric per-row scale) for
/// better quality than rounding activations to trits.
/// Returns false when no trinary cache is built or the matrix is too large.
fn linearForwardTrit(w: *const Param, x_row: []const f64, out_row: []f64, b: ?[]const f64) bool {
    const tm = if (w.trit) |*t| t else return false;
    const in_dim = x_row.len;
    if (tm.cols != in_dim or tm.rows != out_row.len) return false;
    if (in_dim > trinary.TritMat.max_int8_cols) return false;
    var xq_buf: [trinary.TritMat.max_int8_cols]i8 = undefined;
    const xq = xq_buf[0..in_dim];
    const x_scale = quantizeActivationInt8(x_row, xq);
    tm.matvecInt8(xq, x_scale, out_row);
    if (b) |bb| {
        for (out_row, bb) |*dst, bv| dst.* += bv;
    }
    return true;
}

/// Binary weights with int8 activations on the vectorized row-major path.
/// Returns false when no binary cache is built or the matrix is too large.
fn linearForwardPacked(w: *const Param, x_row: []const f64, out_row: []f64, b: ?[]const f64, in_dim: usize, out_dim: usize) bool {
    const pb = w.packed_bytes orelse return false;
    // zero output
    for (out_row) |*v| v.* = 0.0;
    const n = in_dim * out_dim;
    switch (w.packed_kind) {
        .ternary_single => {
            if (pb.len < 4) return false;
            const scale: f64 = @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, pb[0..4], .little))));
            const code_bytes = (n + 3) / 4;
            if (pb.len < 4 + code_bytes) return false;
            for (0..in_dim) |i| {
                const xi = x_row[i];
                if (xi == 0.0) continue;
                for (0..out_dim) |o| {
                    const idx = i * out_dim + o;
                    const byte = pb[4 + idx / 4];
                    const code: u8 = (byte >> @intCast((idx % 4) * 2)) & 3;
                    const weight: f64 = switch (code) {
                        1 => scale,
                        2 => -scale,
                        else => 0.0,
                    };
                    out_row[o] += xi * weight;
                }
            }
        },
        .ternary_out => {
            if (pb.len < 4) return false;
            const od = std.mem.readInt(u32, pb[0..4], .little);
            if (od != out_dim) return false;
            const scales_start: usize = 4;
            const scales_bytes = out_dim * 4;
            if (pb.len < scales_start + scales_bytes) return false;
            const codes_start = scales_start + scales_bytes;
            const code_bytes = (n + 3) / 4;
            if (pb.len < codes_start + code_bytes) return false;
            for (0..in_dim) |i| {
                const xi = x_row[i];
                if (xi == 0.0) continue;
                for (0..out_dim) |o| {
                    const idx = i * out_dim + o;
                    const byte = pb[codes_start + idx / 4];
                    const code: u8 = (byte >> @intCast((idx % 4) * 2)) & 3;
                    const scale_bits = std.mem.readInt(u32, pb[scales_start + o * 4 ..][0..4], .little);
                    const scale: f64 = @floatCast(@as(f32, @bitCast(scale_bits)));
                    const weight: f64 = switch (code) {
                        1 => scale,
                        2 => -scale,
                        else => 0.0,
                    };
                    out_row[o] += xi * weight;
                }
            }
        },
        .ternary_block => {
            if (n == 0) return false;
            const n_blocks = (n + ternary_block - 1) / ternary_block;
            const scales_bytes = n_blocks * 4;
            if (pb.len < scales_bytes) return false;
            const codes_start = scales_bytes;
            const code_bytes = (n + 3) / 4;
            if (pb.len < codes_start + code_bytes) return false;
            for (0..in_dim) |i| {
                const xi = x_row[i];
                if (xi == 0.0) continue;
                for (0..out_dim) |o| {
                    const idx = i * out_dim + o;
                    const byte = pb[codes_start + idx / 4];
                    const code: u8 = (byte >> @intCast((idx % 4) * 2)) & 3;
                    const blk = idx / ternary_block;
                    const scale_bits = std.mem.readInt(u32, pb[blk * 4 ..][0..4], .little);
                    const scale: f64 = @floatCast(@as(f32, @bitCast(scale_bits)));
                    const weight: f64 = switch (code) {
                        1 => scale,
                        2 => -scale,
                        else => 0.0,
                    };
                    out_row[o] += xi * weight;
                }
            }
        },
        .octal_out => {
            if (pb.len < 4) return false;
            const od = std.mem.readInt(u32, pb[0..4], .little);
            if (od != out_dim) return false;
            const scales_start: usize = 4;
            const scales_bytes = out_dim * 4;
            if (pb.len < scales_start + scales_bytes) return false;
            const codes_start = scales_start + scales_bytes;
            const packed_bytes_count = (n * 3 + 7) / 8;
            if (pb.len < codes_start + packed_bytes_count) return false;
            // precompute codes into a temp? do on the fly per (i,o)
            for (0..in_dim) |i| {
                const xi = x_row[i];
                if (xi == 0.0) continue;
                for (0..out_dim) |o| {
                    const idx = i * out_dim + o;
                    // Three codes are packed consecutively, so each weight
                    // spans at most two bytes. A byte-by-byte bit loop is
                    // much slower than one 16-bit read for every weight.
                    const bitpos = idx * 3;
                    const byte_idx = codes_start + bitpos / 8;
                    const bit_in_byte: u8 = @intCast(bitpos % 8);
                    const next_byte: u8 = if (byte_idx + 1 < pb.len) pb[byte_idx + 1] else 0;
                    const word: u16 = pb[byte_idx] | (@as(u16, next_byte) << 8);
                    const shift_amount: u3 = @intCast(bit_in_byte);
                    const code: u8 = @intCast((word >> shift_amount) & 7);
                    const scale_bits = std.mem.readInt(u32, pb[scales_start + o * 4 ..][0..4], .little);
                    const scale: f64 = @floatCast(@as(f32, @bitCast(scale_bits)));
                    const q: i8 = @as(i8, @intCast(code)) - 4;
                    const weight = @as(f64, @floatFromInt(q)) * scale;
                    out_row[o] += xi * weight;
                }
            }
        },
        .none => return false,
    }
    if (b) |bb| {
        for (out_row, bb) |*dst, bv| dst.* += bv;
    }
    return true;
}

fn linearForwardBin(w: *const Param, x_row: []const f64, out_row: []f64, b: ?[]const f64) bool {
    const bm = if (w.bin) |*v| v else return false;
    const in_dim = x_row.len;
    if (bm.cols != in_dim or bm.rows != out_row.len) return false;
    if (in_dim > trinary.TritMat.max_int8_cols) return false;
    var xq_buf: [trinary.TritMat.max_int8_cols]i8 = undefined;
    const xq = xq_buf[0..in_dim];
    const x_scale = quantizeActivationInt8(x_row, xq);
    bm.matvecInt8(xq, x_scale, out_row);
    if (b) |bb| {
        for (out_row, bb) |*dst, bv| dst.* += bv;
    }
    return true;
}

/// Octal weights with int8 activations on the vectorized row-major path.
/// Returns false when no octal cache is built or the matrix is too large.
fn linearForwardOct(w: *const Param, x_row: []const f64, out_row: []f64, b: ?[]const f64) bool {
    const om = if (w.oct) |*o| o else return false;
    const in_dim = x_row.len;
    if (om.cols != in_dim or om.rows != out_row.len) return false;
    if (in_dim > trinary.TritMat.max_int8_cols) return false;
    var xq_buf: [trinary.TritMat.max_int8_cols]i8 = undefined;
    const xq = xq_buf[0..in_dim];
    const x_scale = quantizeActivationInt8(x_row, xq);
    om.matvecInt8(xq, x_scale, out_row);
    if (b) |bb| {
        for (out_row, bb) |*dst, bv| dst.* += bv;
    }
    return true;
}

/// Fused Q/K/V projection on the int8 cache path. Returns true if handled.
const Int8Kind = enum { oct, trit, bin };

const Int8View = struct {
    kind: Int8Kind,
    rows_i8: []i8,
    scales: []f64,
    rows: usize,
    cols: usize,
};

fn int8View(w: *const Param) ?Int8View {
    if (w.oct) |*o| return .{ .kind = .oct, .rows_i8 = o.rows_i8, .scales = o.scales, .rows = o.rows, .cols = o.cols };
    if (w.trit) |*t| return .{ .kind = .trit, .rows_i8 = t.rows_i8, .scales = t.scales, .rows = t.rows, .cols = t.cols };
    if (w.bin) |*b| return .{ .kind = .bin, .rows_i8 = b.rows_i8, .scales = b.scales, .rows = b.rows, .cols = b.cols };
    return null;
}

fn fusedQKVInt8(
    model_alloc: std.mem.Allocator,
    arena: std.mem.Allocator,
    layer: *Layer,
    ln1: []const f64,
    bq: ?[]const f64,
    bk: ?[]const f64,
    bv: ?[]const f64,
    q: []f64,
    k: []f64,
    v: []f64,
    t_count: usize,
    dim: usize,
) bool {
    const max_cols = trinary.TritMat.max_int8_cols;
    if (dim > max_cols) return false;
    // Packed (zero-copy) or freed models have no int8 QKV cache; fall back to per-matrix path.
    if (layer.params[P.wq].packed_bytes != null or layer.params[P.wq].data_freed) return false;

    // Build or reuse the cached combined QKV weights (long-lived).
    if (!(layer.buildQkvCache(model_alloc, dim) catch return false)) return false;
    const cache = layer.qkv_cache.?;

    var xq_buf: [trinary.TritMat.max_int8_cols]i8 = undefined;
    const out_qkv = arena.alloc(f64, 3 * dim) catch return false;
    for (0..t_count) |t| {
        const x_row = ln1[t * dim .. (t + 1) * dim];
        const x_scale = quantizeActivationInt8(x_row, xq_buf[0..dim]);
        trinary.matvecI8Rows(cache.i8, cache.scales, xq_buf[0..dim], x_scale, out_qkv, 3 * dim, dim);
        for (0..dim) |d| {
            q[t * dim + d] = out_qkv[d];
            k[t * dim + d] = out_qkv[dim + d];
            v[t * dim + d] = out_qkv[2 * dim + d];
        }
        if (bq) |bb| for (0..dim) |d| {
            q[t * dim + d] += bb[d];
        };
        if (bk) |bb| for (0..dim) |d| {
            k[t * dim + d] += bb[d];
        };
        if (bv) |bb| for (0..dim) |d| {
            v[t * dim + d] += bb[d];
        };
    }
    return true;
}

fn linearForwardRange(ctx: LinearFwdCtx, start: usize, end: usize) void {
    // Partition by token rows for contiguous row-major reads/writes.
    if (isDenseFloatParam(ctx.w)) {
        const wdata = if (ctx.trinary_training) (ctx.w.quant orelse ctx.w.data) else ctx.w.data;
        linearForwardFloatRange(wdata, ctx.x, ctx.b, ctx.out, ctx.in_dim, ctx.out_dim, start, end);
        return;
    }
    for (start..end) |t| {
        const x_row = ctx.x[t * ctx.in_dim .. (t + 1) * ctx.in_dim];
        const out_row = ctx.out[t * ctx.out_dim .. (t + 1) * ctx.out_dim];
        if (linearForwardPacked(ctx.w, x_row, out_row, ctx.b, ctx.in_dim, ctx.out_dim)) continue;
        if (linearForwardBin(ctx.w, x_row, out_row, ctx.b)) continue;
        if (linearForwardOct(ctx.w, x_row, out_row, ctx.b)) continue;
        if (linearForwardTrit(ctx.w, x_row, out_row, ctx.b)) continue;
        if (ctx.w.ternary_i8) |w_i8| {
            // Rule 1: int8-quantized activations + ternary weights (-1/0/1) => int32 add/sub accum.
            const scale_w = ctx.w.ternary_scale;
            var max_abs: f64 = 0.0;
            for (x_row) |v| {
                const a = @abs(v);
                if (a > max_abs) max_abs = a;
            }
            const inv_sx: f64 = if (max_abs == 0) 0.0 else 127.0 / max_abs;
            const scale_x: f64 = if (max_abs == 0) 1.0 else max_abs / 127.0;
            var xq_buf: [2048]i8 = undefined;
            var acc_buf: [2048]i32 = undefined;
            if (ctx.in_dim <= xq_buf.len and ctx.out_dim <= acc_buf.len) {
                const xq = xq_buf[0..ctx.in_dim];
                for (x_row, 0..) |v, i| {
                    xq[i] = @intFromFloat(@round(std.math.clamp(v * inv_sx, -127.0, 127.0)));
                }
                const acc = acc_buf[0..ctx.out_dim];
                @memset(acc, 0);
                // Integer accumulation over outputs (contiguous). Ternary weight => add/sub/skip.
                // Vectorized (SSE/AVX-friendly) with scalar tail.
                const V = 8;
                const Vi32 = @Vector(V, i32);
                for (0..ctx.in_dim) |i| {
                    const xqi: i32 = xq[i];
                    if (xqi == 0) continue;
                    const base = i * ctx.out_dim;
                    const row_w = w_i8[base .. base + ctx.out_dim];
                    var o: usize = 0;
                    if (xqi == 1) {
                        while (o + V <= ctx.out_dim) : (o += V) {
                            var av: Vi32 = acc[o..][0..V].*;
                            const w8: @Vector(V, i8) = row_w[o..][0..V].*;
                            av += @as(Vi32, @intCast(w8));
                            acc[o..][0..V].* = av;
                        }
                        while (o < ctx.out_dim) : (o += 1) acc[o] += @as(i32, row_w[o]);
                    } else if (xqi == -1) {
                        while (o + V <= ctx.out_dim) : (o += V) {
                            var av: Vi32 = acc[o..][0..V].*;
                            const w8: @Vector(V, i8) = row_w[o..][0..V].*;
                            av -= @as(Vi32, @intCast(w8));
                            acc[o..][0..V].* = av;
                        }
                        while (o < ctx.out_dim) : (o += 1) acc[o] -= @as(i32, row_w[o]);
                    } else {
                        const xqv: Vi32 = @splat(xqi);
                        while (o + V <= ctx.out_dim) : (o += V) {
                            var av: Vi32 = acc[o..][0..V].*;
                            const w8: @Vector(V, i8) = row_w[o..][0..V].*;
                            av += @as(Vi32, @intCast(w8)) * xqv;
                            acc[o..][0..V].* = av;
                        }
                        while (o < ctx.out_dim) : (o += 1) acc[o] += @as(i32, row_w[o]) * xqi;
                    }
                }
                const combined = scale_x * scale_w;
                if (ctx.b) |bb| {
                    for (out_row, acc, bb) |*dst, a, bv| {
                        dst.* = @as(f64, @floatFromInt(a)) * combined + bv;
                    }
                } else {
                    for (out_row, acc) |*dst, a| {
                        dst.* = @as(f64, @floatFromInt(a)) * combined;
                    }
                }
            } else {
                // fallback: float ternary path for very large dims
                @memset(out_row, 0.0);
                for (0..ctx.in_dim) |i| {
                    const xi = x_row[i];
                    const base = i * ctx.out_dim;
                    const row_w = w_i8[base .. base + ctx.out_dim];
                    for (out_row, row_w) |*dst, wi| {
                        if (wi == 1) dst.* += xi else if (wi == -1) dst.* -= xi;
                    }
                }
                if (scale_w != 1.0) {
                    for (out_row) |*dst| {
                        dst.* *= scale_w;
                    }
                }
                if (ctx.b) |bb| {
                    for (out_row, bb) |*dst, bv| dst.* += bv;
                }
            }
        } else if (ctx.w.ternary_codes) |codes| {
            // Fallback: packed ternary (add/sub, no per-weight multiply).
            const scale = ctx.w.ternary_scale;
            @memset(out_row, 0.0);
            for (0..ctx.in_dim) |i| {
                const xi = x_row[i];
                const base = i * ctx.out_dim;
                for (out_row, 0..) |*dst, o| {
                    const idx = base + o;
                    const code: u8 = (codes[idx / 4] >> @intCast((idx % 4) * 2)) & 3;
                    if (code == 1) dst.* += xi else if (code == 2) dst.* -= xi;
                }
            }
            if (scale != 1.0) {
                for (out_row) |*dst| dst.* *= scale;
            }
            if (ctx.b) |bb| {
                for (out_row, bb) |*dst, bv| dst.* += bv;
            }
        } else {
            const wdata = if (ctx.trinary_training) (ctx.w.quant orelse ctx.w.data) else ctx.w.data;
            linearForwardFloat(wdata, x_row, ctx.b, out_row, ctx.in_dim, ctx.out_dim);
        }
    }
}

// out[t][o] = sum_i x[t][i] * w[i][o] + b[o]
fn linearForward(
    x: []const f64,
    w: *const Param,
    b: ?[]const f64,
    out: []f64,
    tokens: usize,
    in_dim: usize,
    out_dim: usize,
    trinary_training: bool,
) !void {
    // Guard: freed packed models must use their caches; reading empty data
    // would crash or yield zeros.
    if ((w.data_freed or w.data.len == 0) and w.trit == null and w.oct == null and w.bin == null and w.ternary_i8 == null and w.packed_bytes == null) {
        return error.MissingWeights;
    }
    if (tokens >= 2 and isDenseFloatParam(w)) {
        const wdata = if (trinary_training) (w.quant orelse w.data) else w.data;
        if (train_threads > 1 and tokens * in_dim * out_dim >= parallel_work_threshold) {
            runRange(LinearFwdCtx, LinearFwdCtx{ .x = x, .w = w, .b = b, .out = out, .in_dim = in_dim, .out_dim = out_dim, .trinary_training = trinary_training }, linearForwardRange, tokens);
            return;
        }
        linearForwardFloatRange(wdata, x, b, out, in_dim, out_dim, 0, tokens);
        return;
    }
    const total = tokens * out_dim;
    // Ternary path is per-output-row; parallelize when useful.
    if (train_threads > 1 and tokens >= 2 and total * in_dim >= parallel_work_threshold) {
        runRange(LinearFwdCtx, LinearFwdCtx{ .x = x, .w = w, .b = b, .out = out, .in_dim = in_dim, .out_dim = out_dim, .trinary_training = trinary_training }, linearForwardRange, tokens);
        return;
    }
    for (0..tokens) |t| {
        const x_row = x[t * in_dim .. (t + 1) * in_dim];
        const out_row = out[t * out_dim .. (t + 1) * out_dim];
        if (linearForwardPacked(w, x_row, out_row, b, in_dim, out_dim)) continue;
        if (linearForwardBin(w, x_row, out_row, b)) continue;
        if (linearForwardOct(w, x_row, out_row, b)) continue;
        if (linearForwardTrit(w, x_row, out_row, b)) continue;
        if (w.ternary_i8) |w_i8| {
            // Rule 1: int8-quantized activations + ternary weights (-1/0/1) => int32 add/sub accum.
            const scale_w = w.ternary_scale;
            var max_abs: f64 = 0.0;
            for (x_row) |v| {
                const a = @abs(v);
                if (a > max_abs) max_abs = a;
            }
            const inv_sx: f64 = if (max_abs == 0) 0.0 else 127.0 / max_abs;
            const scale_x: f64 = if (max_abs == 0) 1.0 else max_abs / 127.0;
            var xq_buf: [2048]i8 = undefined;
            var acc_buf: [2048]i32 = undefined;
            if (in_dim <= xq_buf.len and out_dim <= acc_buf.len) {
                const xq = xq_buf[0..in_dim];
                for (x_row, 0..) |v, i| {
                    xq[i] = @intFromFloat(@round(std.math.clamp(v * inv_sx, -127.0, 127.0)));
                }
                const acc = acc_buf[0..out_dim];
                @memset(acc, 0);
                // Integer accumulation (contiguous). Ternary weight => add/sub/skip.
                for (0..in_dim) |i| {
                    const xqi: i32 = xq[i];
                    if (xqi == 0) continue;
                    const base = i * out_dim;
                    const row_w = w_i8[base .. base + out_dim];
                    if (xqi == 1) {
                        for (acc, row_w) |*a, wi| {
                            a.* += @as(i32, wi);
                        }
                    } else if (xqi == -1) {
                        for (acc, row_w) |*a, wi| {
                            a.* -= @as(i32, wi);
                        }
                    } else {
                        for (acc, row_w) |*a, wi| {
                            a.* += @as(i32, wi) * xqi;
                        }
                    }
                }
                const combined = scale_x * scale_w;
                if (b) |bb| {
                    for (out_row, acc, bb) |*dst, a, bv| {
                        dst.* = @as(f64, @floatFromInt(a)) * combined + bv;
                    }
                } else {
                    for (out_row, acc) |*dst, a| {
                        dst.* = @as(f64, @floatFromInt(a)) * combined;
                    }
                }
            } else {
                @memset(out_row, 0.0);
                for (0..in_dim) |i| {
                    const xi = x_row[i];
                    const base = i * out_dim;
                    const row_w = w_i8[base .. base + out_dim];
                    for (out_row, row_w) |*dst, wi| {
                        if (wi == 1) dst.* += xi else if (wi == -1) dst.* -= xi;
                    }
                }
                if (scale_w != 1.0) {
                    for (out_row) |*dst| {
                        dst.* *= scale_w;
                    }
                }
                if (b) |bb| {
                    for (out_row, bb) |*dst, bv| dst.* += bv;
                }
            }
        } else if (w.packed_trit) |pt| {
            // I2_S-style 2-bit packed ternary with on-the-fly bit-shift unpacking.
            var max_abs: f64 = 0.0;
            for (x_row) |v| {
                const a = @abs(v);
                if (a > max_abs) max_abs = a;
            }
            const inv_sx: f64 = if (max_abs == 0) 0.0 else 127.0 / max_abs;
            const scale_x: f64 = if (max_abs == 0) 1.0 else max_abs / 127.0;
            var xq_buf: [2048]i8 = undefined;
            if (in_dim <= xq_buf.len and out_dim <= 2048) {
                const xq = xq_buf[0..in_dim];
                for (x_row, 0..) |v, i| {
                    xq[i] = @intFromFloat(@round(std.math.clamp(v * inv_sx, -127.0, 127.0)));
                }
                @memset(out_row, 0.0);
                pt.matvecInt8(xq, scale_x, out_row);
            } else {
                @memset(out_row, 0.0);
                pt.matvec(x_row, out_row);
            }
            if (b) |bb| {
                for (out_row, bb) |*dst, bv| dst.* += bv;
            }
        } else if (w.ternary_codes) |codes| {
            // Fallback: packed ternary (add/sub).
            const scale = w.ternary_scale;
            @memset(out_row, 0.0);
            for (0..in_dim) |i| {
                const xi = x_row[i];
                const base = i * out_dim;
                for (out_row, 0..) |*dst, o| {
                    const idx = base + o;
                    const code: u8 = (codes[idx / 4] >> @intCast((idx % 4) * 2)) & 3;
                    if (code == 1) dst.* += xi else if (code == 2) dst.* -= xi;
                }
            }
            if (scale != 1.0) {
                for (out_row) |*dst| dst.* *= scale;
            }
            if (b) |bb| {
                for (out_row, bb) |*dst, bv| dst.* += bv;
            }
        } else {
            const wdata = if (trinary_training) (w.quant orelse w.data) else w.data;
            linearForwardFloat(wdata, x_row, b, out_row, in_dim, out_dim);
        }
    }
}

/// Weight used for input gradients in backward. In QAT the forward pass used
/// ternary quantized weights, so dx must use the same quantized weights; the
/// weight gradient keeps the straight-through form (it does not depend on w).
fn dxWeight(p: *const Param, trinary_training: bool) []const f64 {
    if (trinary_training) {
        if (p.quant) |q| return q;
    }
    return p.data;
}

const LinearBwdWeightCtx = struct {
    x: []const f64,
    dout: []const f64,
    dw: []f64,
    db: ?[]f64,
    tokens: usize,
    in_dim: usize,
    out_dim: usize,
};

fn linearBackwardWeightRange(ctx: LinearBwdWeightCtx, start: usize, end: usize) void {
    // Partition by contiguous output feature slice so dw/db writes are race-free and cache-friendly.
    if (start >= end) return;
    if (ctx.db) |bb| {
        var j = start;
        while (j + simd_lanes <= end) : (j += simd_lanes) {
            var acc: VecF64 = bb[j..][0..simd_lanes].*;
            for (0..ctx.tokens) |t| {
                const gv: VecF64 = ctx.dout[t * ctx.out_dim + j ..][0..simd_lanes].*;
                acc += gv;
            }
            bb[j..][0..simd_lanes].* = acc;
        }
        while (j < end) : (j += 1) {
            var acc = bb[j];
            for (0..ctx.tokens) |t| acc += ctx.dout[t * ctx.out_dim + j];
            bb[j] = acc;
        }
    }

    // Output-vector x 4-input-row blocking: each dout vector is loaded once and
    // reused for four weight rows; dw is touched once instead of once per token.
    var o = start;
    while (o + simd_lanes <= end) : (o += simd_lanes) {
        var i: usize = 0;
        while (i + 8 <= ctx.in_dim) : (i += 8) {
            var a0: VecF64 = ctx.dw[(i + 0) * ctx.out_dim + o ..][0..simd_lanes].*;
            var a1: VecF64 = ctx.dw[(i + 1) * ctx.out_dim + o ..][0..simd_lanes].*;
            var a2: VecF64 = ctx.dw[(i + 2) * ctx.out_dim + o ..][0..simd_lanes].*;
            var a3: VecF64 = ctx.dw[(i + 3) * ctx.out_dim + o ..][0..simd_lanes].*;
            var a4: VecF64 = ctx.dw[(i + 4) * ctx.out_dim + o ..][0..simd_lanes].*;
            var a5: VecF64 = ctx.dw[(i + 5) * ctx.out_dim + o ..][0..simd_lanes].*;
            var a6: VecF64 = ctx.dw[(i + 6) * ctx.out_dim + o ..][0..simd_lanes].*;
            var a7: VecF64 = ctx.dw[(i + 7) * ctx.out_dim + o ..][0..simd_lanes].*;
            for (0..ctx.tokens) |t| {
                const x_base = t * ctx.in_dim + i;
                const gv: VecF64 = ctx.dout[t * ctx.out_dim + o ..][0..simd_lanes].*;
                a0 += @as(VecF64, @splat(ctx.x[x_base + 0])) * gv;
                a1 += @as(VecF64, @splat(ctx.x[x_base + 1])) * gv;
                a2 += @as(VecF64, @splat(ctx.x[x_base + 2])) * gv;
                a3 += @as(VecF64, @splat(ctx.x[x_base + 3])) * gv;
                a4 += @as(VecF64, @splat(ctx.x[x_base + 4])) * gv;
                a5 += @as(VecF64, @splat(ctx.x[x_base + 5])) * gv;
                a6 += @as(VecF64, @splat(ctx.x[x_base + 6])) * gv;
                a7 += @as(VecF64, @splat(ctx.x[x_base + 7])) * gv;
            }
            ctx.dw[(i + 0) * ctx.out_dim + o ..][0..simd_lanes].* = a0;
            ctx.dw[(i + 1) * ctx.out_dim + o ..][0..simd_lanes].* = a1;
            ctx.dw[(i + 2) * ctx.out_dim + o ..][0..simd_lanes].* = a2;
            ctx.dw[(i + 3) * ctx.out_dim + o ..][0..simd_lanes].* = a3;
            ctx.dw[(i + 4) * ctx.out_dim + o ..][0..simd_lanes].* = a4;
            ctx.dw[(i + 5) * ctx.out_dim + o ..][0..simd_lanes].* = a5;
            ctx.dw[(i + 6) * ctx.out_dim + o ..][0..simd_lanes].* = a6;
            ctx.dw[(i + 7) * ctx.out_dim + o ..][0..simd_lanes].* = a7;
        }
        while (i < ctx.in_dim) : (i += 1) {
            var a: VecF64 = ctx.dw[i * ctx.out_dim + o ..][0..simd_lanes].*;
            for (0..ctx.tokens) |t| {
                const xv: VecF64 = @splat(ctx.x[t * ctx.in_dim + i]);
                const gv: VecF64 = ctx.dout[t * ctx.out_dim + o ..][0..simd_lanes].*;
                a += xv * gv;
            }
            ctx.dw[i * ctx.out_dim + o ..][0..simd_lanes].* = a;
        }
    }
    while (o < end) : (o += 1) {
        for (0..ctx.tokens) |t| {
            const x_row = ctx.x[t * ctx.in_dim .. (t + 1) * ctx.in_dim];
            const g = ctx.dout[t * ctx.out_dim + o];
            if (g == 0.0) continue;
            for (0..ctx.in_dim) |i| ctx.dw[i * ctx.out_dim + o] += x_row[i] * g;
        }
    }
}

const LinearBwdInputCtx = struct {
    w: []const f64,
    dout: []const f64,
    dx: []f64,
    in_dim: usize,
    out_dim: usize,
};

fn linearBackwardInputRange(ctx: LinearBwdInputCtx, token_start: usize, token_end: usize) void {
    if (token_start >= token_end) return;
    const vec_out = ctx.out_dim - (ctx.out_dim % simd_lanes);
    var t = token_start;
    while (t + matmul_token_tile <= token_end) : (t += matmul_token_tile) {
        for (0..ctx.in_dim) |i| {
            var acc: [matmul_token_tile]VecF64 = undefined;
            inline for (0..matmul_token_tile) |j| acc[j] = @splat(0.0);
            const w_base = i * ctx.out_dim;
            var o: usize = 0;
            while (o < vec_out) : (o += simd_lanes) {
                const wv: VecF64 = ctx.w[w_base + o ..][0..simd_lanes].*;
                inline for (0..matmul_token_tile) |j| {
                    const gv: VecF64 = ctx.dout[(t + j) * ctx.out_dim + o ..][0..simd_lanes].*;
                    acc[j] += wv * gv;
                }
            }
            inline for (0..matmul_token_tile) |j| {
                var sum: f64 = @reduce(.Add, acc[j]);
                var oo = vec_out;
                while (oo < ctx.out_dim) : (oo += 1) {
                    sum += ctx.w[w_base + oo] * ctx.dout[(t + j) * ctx.out_dim + oo];
                }
                ctx.dx[(t + j) * ctx.in_dim + i] = sum;
            }
        }
    }
    while (t < token_end) : (t += 1) {
        for (0..ctx.in_dim) |i| {
            const w_row = ctx.w[i * ctx.out_dim .. (i + 1) * ctx.out_dim];
            const dout_row = ctx.dout[t * ctx.out_dim .. (t + 1) * ctx.out_dim];
            ctx.dx[t * ctx.in_dim + i] = dotF64(w_row, dout_row);
        }
    }
}

// Accumulate dw/db and write dx (overwrites dx).
fn linearBackward(
    x: []const f64,
    w: []const f64,
    dout: []const f64,
    dx: []f64,
    dw: []f64,
    db: ?[]f64,
    tokens: usize,
    in_dim: usize,
    out_dim: usize,
) void {
    @memset(dx, 0.0);
    if (train_threads > 1 and tokens * in_dim * out_dim >= parallel_work_threshold) {
        // Split the two accumulator targets so threads never write the same element:
        // dw/db are partitioned by output feature, dx by token tile.
        runRange(LinearBwdWeightCtx, LinearBwdWeightCtx{ .x = x, .dout = dout, .dw = dw, .db = db, .tokens = tokens, .in_dim = in_dim, .out_dim = out_dim }, linearBackwardWeightRange, out_dim);
        runRange(LinearBwdInputCtx, LinearBwdInputCtx{ .w = w, .dout = dout, .dx = dx, .in_dim = in_dim, .out_dim = out_dim }, linearBackwardInputRange, tokens);
        return;
    }
    linearBackwardWeightRange(.{ .x = x, .dout = dout, .dw = dw, .db = db, .tokens = tokens, .in_dim = in_dim, .out_dim = out_dim }, 0, out_dim);
    linearBackwardInputRange(.{ .w = w, .dout = dout, .dx = dx, .in_dim = in_dim, .out_dim = out_dim }, 0, tokens);
}

fn layerNormForward(
    x_row: []const f64,
    gamma: []const f64,
    beta: []const f64,
    out_row: []f64,
    xhat_row: []f64,
    inv_std_out: *f64,
) void {
    const dim = x_row.len;
    const dim_f: f64 = @floatFromInt(dim);
    const mean = sumF64(x_row) / dim_f;
    const meanv: VecF64 = @splat(mean);
    var i: usize = 0;
    var var_acc: VecF64 = @splat(0.0);
    while (i + simd_lanes <= dim) : (i += simd_lanes) {
        const xv: VecF64 = x_row[i..][0..simd_lanes].*;
        const diff = xv - meanv;
        var_acc += diff * diff;
    }
    var variance: f64 = @reduce(.Add, var_acc);
    while (i < dim) : (i += 1) {
        const diff = x_row[i] - mean;
        variance += diff * diff;
    }
    variance /= dim_f;
    const inv_std = 1.0 / @sqrt(variance + 1e-5);
    inv_std_out.* = inv_std;
    const invv: VecF64 = @splat(inv_std);
    i = 0;
    while (i + simd_lanes <= dim) : (i += simd_lanes) {
        const xv: VecF64 = x_row[i..][0..simd_lanes].*;
        const gv: VecF64 = gamma[i..][0..simd_lanes].*;
        const bv: VecF64 = beta[i..][0..simd_lanes].*;
        const xhat = (xv - meanv) * invv;
        xhat_row[i..][0..simd_lanes].* = xhat;
        out_row[i..][0..simd_lanes].* = xhat * gv + bv;
    }
    while (i < dim) : (i += 1) {
        const xhat = (x_row[i] - mean) * inv_std;
        xhat_row[i] = xhat;
        out_row[i] = xhat * gamma[i] + beta[i];
    }
}

fn layerNormBackward(
    dy_row: []const f64,
    gamma: []const f64,
    xhat_row: []const f64,
    inv_std: f64,
    dgamma: []f64,
    dbeta: []f64,
    dx_row: []f64,
) void {
    const dim = dy_row.len;
    const inv_dim = 1.0 / @as(f64, @floatFromInt(dim));
    var i: usize = 0;
    var sum_dx_v: VecF64 = @splat(0.0);
    var sum_dxx_v: VecF64 = @splat(0.0);
    while (i + simd_lanes <= dim) : (i += simd_lanes) {
        const dy: VecF64 = dy_row[i..][0..simd_lanes].*;
        const xh: VecF64 = xhat_row[i..][0..simd_lanes].*;
        const g: VecF64 = gamma[i..][0..simd_lanes].*;
        var dg: VecF64 = dgamma[i..][0..simd_lanes].*;
        dg += dy * xh;
        dgamma[i..][0..simd_lanes].* = dg;
        var db: VecF64 = dbeta[i..][0..simd_lanes].*;
        db += dy;
        dbeta[i..][0..simd_lanes].* = db;
        const dxhat = dy * g;
        sum_dx_v += dxhat;
        sum_dxx_v += dxhat * xh;
    }
    var sum_dxhat: f64 = @reduce(.Add, sum_dx_v);
    var sum_dxhat_xhat: f64 = @reduce(.Add, sum_dxx_v);
    while (i < dim) : (i += 1) {
        dgamma[i] += dy_row[i] * xhat_row[i];
        dbeta[i] += dy_row[i];
        const dxhat = dy_row[i] * gamma[i];
        sum_dxhat += dxhat;
        sum_dxhat_xhat += dxhat * xhat_row[i];
    }
    const mean_coeff = sum_dxhat * inv_dim;
    const xhat_coeff = sum_dxhat_xhat * inv_dim;
    i = 0;
    while (i + simd_lanes <= dim) : (i += simd_lanes) {
        const dy: VecF64 = dy_row[i..][0..simd_lanes].*;
        const xh: VecF64 = xhat_row[i..][0..simd_lanes].*;
        const g: VecF64 = gamma[i..][0..simd_lanes].*;
        const dxhat = dy * g;
        const dx = dxhat - @as(VecF64, @splat(mean_coeff)) - xh * @as(VecF64, @splat(xhat_coeff));
        dx_row[i..][0..simd_lanes].* = dx * @as(VecF64, @splat(inv_std));
    }
    while (i < dim) : (i += 1) {
        const dxhat = dy_row[i] * gamma[i];
        dx_row[i] = inv_std * (dxhat - mean_coeff - xhat_row[i] * xhat_coeff);
    }
}

fn attentionBackward(
    arena: std.mem.Allocator,
    t_count: usize,
    dim: usize,
    heads: usize,
    head_dim: usize,
    q: []const f64,
    k: []const f64,
    v: []const f64,
    probs: []const f64,
    d_ctx_out: []const f64,
    dq: []f64,
    dk: []f64,
    dv: []f64,
) !void {
    @memset(dq, 0.0);
    @memset(dk, 0.0);
    @memset(dv, 0.0);
    const inv_sqrt = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const dp_row = try arena.alloc(f64, t_count);
    const ds_row = try arena.alloc(f64, t_count);

    for (0..heads) |h| {
        const h_off = h * head_dim;
        const h_base = h * t_count * t_count;
        for (0..t_count) |t| {
            const dctx_row = d_ctx_out[t * dim + h_off ..][0..head_dim];
            for (0..t + 1) |u| {
                const v_row = v[u * dim + h_off ..][0..head_dim];
                dp_row[u] = dotF64(dctx_row, v_row);
            }

            for (0..t + 1) |u| {
                const p = probs[h_base + t * t_count + u];
                const dv_row = dv[u * dim + h_off ..][0..head_dim];
                axpy(dv_row, p, dctx_row);
            }

            const dot = dotF64(probs[h_base + t * t_count ..][0 .. t + 1], dp_row[0 .. t + 1]);
            for (0..t + 1) |u| {
                const p = probs[h_base + t * t_count + u];
                ds_row[u] = p * (dp_row[u] - dot) * inv_sqrt;
            }

            const dq_row = dq[t * dim + h_off ..][0..head_dim];
            for (0..t + 1) |u| {
                const ds = ds_row[u];
                const k_row = k[u * dim + h_off ..][0..head_dim];
                axpy(dq_row, ds, k_row);
            }

            const q_row = q[t * dim + h_off ..][0..head_dim];
            for (0..t + 1) |u| {
                const ds = ds_row[u];
                const dk_row = dk[u * dim + h_off ..][0..head_dim];
                axpy(dk_row, ds, q_row);
            }
        }
    }
}

fn checkedMul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.InvalidConfig;
}

fn checkedAdd(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch error.InvalidConfig;
}

fn paramCountForConfig(cfg: Config) !usize {
    const dim = cfg.embed_dim;
    const vocab = cfg.vocab_size;
    const ctx = cfg.context_len;
    const mlp = cfg.mlp_dim;

    var global: usize = 0;
    global = try checkedAdd(global, try checkedMul(vocab, dim)); // tok_emb
    global = try checkedAdd(global, try checkedMul(ctx, dim)); // pos_emb
    global = try checkedAdd(global, dim); // lnf_gamma
    global = try checkedAdd(global, dim); // lnf_beta
    global = try checkedAdd(global, try checkedMul(dim, vocab)); // w_out
    global = try checkedAdd(global, vocab); // b_out

    var layer: usize = 0;
    layer = try checkedAdd(layer, try checkedMul(4 * dim, dim)); // wq, wk, wv, wo
    layer = try checkedAdd(layer, 4 * dim); // bq, bk, bv, bo
    layer = try checkedAdd(layer, 4 * dim); // ln1/ln2 gamma and beta
    layer = try checkedAdd(layer, try checkedMul(2 * dim, mlp)); // w1, w2
    layer = try checkedAdd(layer, mlp); // b1
    layer = try checkedAdd(layer, dim); // b2

    return checkedAdd(global, try checkedMul(cfg.n_layers, layer));
}

test "language model gradients match finite differences" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(123);
    const cfg = Config{
        .vocab_size = 4,
        .context_len = 4,
        .embed_dim = 4,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 8,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const inputs = [_]u16{ 0, 2, 1 };
    const targets = [_]u16{ 2, 1, 3 };

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    model.zeroGrad();
    const fwd = try model.forward(arena, &inputs, false);
    _ = try model.backward(arena, &inputs, &targets, fwd);

    const params = try model.collectParams(arena);
    for (params) |p| {
        const analytic = try arena.dupe(f64, p.grad);
        for (p.data, analytic) |*w, ag| {
            const original = w.*;
            const eps: f64 = 1e-6;
            w.* = original + eps;
            const plus_loss = try evalLoss(&model, allocator, &inputs, &targets);
            w.* = original - eps;
            const minus_loss = try evalLoss(&model, allocator, &inputs, &targets);
            w.* = original;

            const numeric = (plus_loss - minus_loss) / (2.0 * eps);
            const diff = @abs(numeric - ag);
            const tolerance = 1e-4 * @max(1.0, @max(@abs(numeric), @abs(ag)));
            try std.testing.expect(diff <= tolerance);
        }
    }
}

fn evalLoss(model: *LanguageModel, allocator: std.mem.Allocator, inputs: []const u16, targets: []const u16) !f64 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const fwd = try model.forward(arena, inputs, false);
    model.zeroGrad();
    return model.backward(arena, inputs, targets, fwd);
}

test "language model learns a repeating token pattern" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const cfg = Config{
        .vocab_size = 5,
        .context_len = 8,
        .embed_dim = 16,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 32,
        .learning_rate = 0.05,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const seq = [_]u16{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    var initial_loss: f64 = 0.0;
    var last_loss: f64 = 0.0;
    for (0..400) |step| {
        const start = step % 8;
        const loss = try model.trainStep(seq[start .. start + 8], seq[start + 1 .. start + 9]);
        if (step == 0) initial_loss = loss;
        last_loss = loss;
    }
    try std.testing.expect(last_loss < initial_loss * 0.05);

    const prompt = [_]u16{ 1, 2, 3 };
    const out = try model.generate(allocator, &prompt, 5, 0.0, prng.random());
    defer allocator.free(out);
    const want = [_]u16{ 1, 2, 3, 4, 1, 2, 3, 4 };
    try std.testing.expectEqualSlices(u16, &want, out);
}

test "save and load language model" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var prng = std.Random.DefaultPrng.init(7);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 2,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buffer);
    const path = try std.fmt.allocPrint(allocator, "{s}/model.bin", .{dir_buffer[0..dir_len]});
    defer allocator.free(path);

    try model.save(io, path);
    var loaded = try LanguageModel.load(allocator, io, path);
    defer loaded.deinit();

    try std.testing.expectEqual(model.parameterCount(), loaded.parameterCount());

    const tokens = [_]u16{ 1, 2, 3 };
    const before = try model.nextLogits(allocator, &tokens);
    defer allocator.free(before);
    const after = try loaded.nextLogits(allocator, &tokens);
    defer allocator.free(after);
    for (before, after) |b, a| try std.testing.expectApproxEqAbs(b, a, 1e-5);

    // Compact GXLMv2 checkpoint preserves step_count, Adam state, and learning rate.
    const seq = [_]u16{ 1, 2, 3 };
    const tgt = [_]u16{ 2, 3, 4 };
    _ = try model.trainStep(&seq, &tgt);
    model.config.learning_rate = 0.0007;
    const cp_path = try std.fmt.allocPrint(allocator, "{s}/ckpt.bin", .{dir_buffer[0..dir_len]});
    defer allocator.free(cp_path);
    try model.saveCheckpoint(io, cp_path);
    var loaded_cp = try LanguageModel.load(allocator, io, cp_path);
    defer loaded_cp.deinit();
    try std.testing.expectEqual(model.step_count, loaded_cp.step_count);
    try std.testing.expectApproxEqAbs(0.0007, loaded_cp.config.learning_rate, 1e-12);
    try std.testing.expectApproxEqAbs(model.tok_emb.m[0], loaded_cp.tok_emb.m[0], 1e-6);

    // Bad files must fail cleanly.
    const wrong_path = try std.fmt.allocPrint(allocator, "{s}/wrong.bin", .{dir_buffer[0..dir_len]});
    defer allocator.free(wrong_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = wrong_path, .data = "not a model\n" });
    try std.testing.expectError(error.InvalidFile, LanguageModel.load(allocator, io, wrong_path));

    const short_path = try std.fmt.allocPrint(allocator, "{s}/short.bin", .{dir_buffer[0..dir_len]});
    defer allocator.free(short_path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1024 * 1024));
    defer allocator.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = short_path, .data = bytes[0 .. bytes.len - 1] });
    try std.testing.expectError(error.InvalidFile, LanguageModel.load(allocator, io, short_path));
}

test "v1 mmap read-only weights reject direct training and inflate safely" {
    const allocator = std.testing.allocator;
    const cfg = Config{
        .vocab_size = 4,
        .context_len = 4,
        .embed_dim = 4,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 8,
    };
    const value_count = try paramCountForConfig(cfg);
    const byte_len = save_header_len_v1 + value_count * @sizeOf(f64);
    // Aligned storage so the loader takes the zero-copy V1 path.
    const storage = try allocator.alloc(f64, (byte_len + @sizeOf(f64) - 1) / @sizeOf(f64));
    defer allocator.free(storage);
    const buf = std.mem.sliceAsBytes(storage)[0..byte_len];
    @memset(buf, 0);
    @memcpy(buf[0..save_tag_v1.len], save_tag_v1);
    std.mem.writeInt(u32, buf[8..][0..4], @intCast(cfg.vocab_size), .little);
    std.mem.writeInt(u32, buf[12..][0..4], @intCast(cfg.context_len), .little);
    std.mem.writeInt(u32, buf[16..][0..4], @intCast(cfg.embed_dim), .little);
    std.mem.writeInt(u32, buf[20..][0..4], @intCast(cfg.n_heads), .little);
    std.mem.writeInt(u32, buf[24..][0..4], @intCast(cfg.n_layers), .little);
    std.mem.writeInt(u32, buf[28..][0..4], @intCast(cfg.mlp_dim), .little);
    var off: usize = save_header_len_v1;
    for (0..value_count) |i| {
        const v: f64 = (@as(f64, @floatFromInt(i % 7)) - 3.0) * 0.05;
        std.mem.writeInt(u64, buf[off..][0..8], @bitCast(v), .little);
        off += @sizeOf(f64);
    }
    try std.testing.expectEqual(byte_len, off);

    const before = try allocator.dupe(u8, buf);
    defer allocator.free(before);
    var model = try LanguageModel.loadFromBytesBacked(allocator, buf, buf, true);
    defer model.deinit();
    try std.testing.expect(!model.w_out.data_owned);

    const seq = [_]u16{1};
    const tgt = [_]u16{2};
    try std.testing.expectError(error.InferenceOnlyModel, model.trainStep(&seq, &tgt));

    try model.inflateForTraining();
    try std.testing.expect(model.w_out.data_owned);
    const loss = try model.trainStep(&seq, &tgt);
    try std.testing.expect(std.math.isFinite(loss));
    // Training must update owned copies, never the read-only backing bytes.
    try std.testing.expectEqualSlices(u8, before, buf);
}

test "trinary training quantization matches inference thresholds" {
    const allocator = std.testing.allocator;
    // Matrix is [in][out] = 2x3; each output column gets its own max/3 cutoff.
    var data = [_]f64{
        1.0,  0.2,  -0.5,
        -0.1, -0.9, 0.5,
    };
    var p = Param{ .data = &data, .grad = &.{}, .m = &.{}, .v = &.{} };
    try p.refreshQuant(allocator, 2, 3);
    defer p.clearQuant(allocator);
    const q = p.quant.?;
    const want = [_]f64{
        1.0, 0.0,  -0.5,
        0.0, -0.9, 0.5,
    };
    for (want, q) |w, g| try std.testing.expectApproxEqAbs(w, g, 1e-12);
}

test "trinary-aware training keeps master weights and produces finite loss" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(77);
    const cfg = Config{
        .vocab_size = 4,
        .context_len = 4,
        .embed_dim = 4,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 8,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    model.setTrinaryTraining(true);
    defer model.setTrinaryTraining(false);
    const seq = [_]u16{ 1, 2, 3, 1 };
    const tgt = [_]u16{ 2, 3, 1, 2 };
    const loss0 = try model.trainStep(&seq, &tgt);
    try std.testing.expect(std.math.isFinite(loss0));
    try std.testing.expect(model.w_out.quant != null);
    try std.testing.expect(model.layers[0].params[P.wq].quant != null);
    for (0..20) |_| _ = try model.trainStep(&seq, &tgt);
}

test "trinary inference is opt-in and returns to float when disabled" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const seq = [_]u16{ 1, 2, 3 };
    const tgt = [_]u16{ 2, 3, 4 };
    const float_before = try model.evaluate(allocator, &seq, &tgt);

    try model.enableTrinaryInference();
    const trit_loss = try model.evaluate(allocator, &seq, &tgt);
    try std.testing.expect(std.math.isFinite(trit_loss) and trit_loss > 0);

    model.disableTrinaryInference();
    const float_after = try model.evaluate(allocator, &seq, &tgt);
    try std.testing.expectApproxEqAbs(float_before, float_after, 1e-12);
}

test "packed-trit inference is opt-in and returns to float when disabled" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const seq = [_]u16{ 1, 2, 3 };
    const tgt = [_]u16{ 2, 3, 4 };
    const float_before = try model.evaluate(allocator, &seq, &tgt);

    try model.enablePackedTritInference(32);
    const packed_loss = try model.evaluate(allocator, &seq, &tgt);
    try std.testing.expect(std.math.isFinite(packed_loss) and packed_loss > 0);

    model.disablePackedTritInference();
    const float_after = try model.evaluate(allocator, &seq, &tgt);
    try std.testing.expectApproxEqAbs(float_before, float_after, 1e-12);
}

test "qkv cache is reused across forward passes" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(77);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 6,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    try model.enableOctalInference();
    try model.enableKvCache(.f16, cfg.context_len);

    const seq = [_]u16{ 1, 2, 3 };
    const first_logits = try model.nextLogitsCached(allocator, &seq);
    defer allocator.free(first_logits);
    const layer = &model.layers[0];
    const first = layer.qkv_cache orelse return error.MissingQkvCache;
    // A repeated call with the same sequence exercises another forward pass
    // but must not rebuild (and free) the combined QKV cache.
    const repeat_logits = try model.nextLogitsCached(allocator, &seq);
    defer allocator.free(repeat_logits);
    if (layer.qkv_cache) |c| {
        try std.testing.expectEqual(first.i8.ptr, c.i8.ptr);
        try std.testing.expectEqual(first.scales.ptr, c.scales.ptr);
    } else return error.MissingQkvCache;
}

test "kv cache reuses a cached prefix for a longer sequence" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(78);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 6,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    try model.enableKvCache(.f16, cfg.context_len);

    const short = [_]u16{ 1, 2, 3 };
    const short_logits = try model.nextLogitsCached(allocator, &short);
    defer allocator.free(short_logits);
    const long = [_]u16{ 1, 2, 3, 4, 5 };
    const long_logits = try model.nextLogitsCached(allocator, &long);
    defer allocator.free(long_logits);

    // Full prefill of the same sequence is the reference.
    model.clearKvCache();
    const full = try model.nextLogitsCached(allocator, &long);
    defer allocator.free(full);
    // The suffix-reuse call must match a full prefill of the same sequence.
    for (full, long_logits) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-9);
}

test "kv cache same-length sequence recomputes and changed sequence resets cache" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(79);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 6,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    try model.enableKvCache(.f16, cfg.context_len);

    const seq = [_]u16{ 1, 2, 3 };
    const first_logits = try model.nextLogitsCached(allocator, &seq);
    defer allocator.free(first_logits);

    // Same sequence again: tokens.len == cached_len, so it must recompute.
    const again_logits = try model.nextLogitsCached(allocator, &seq);
    defer allocator.free(again_logits);
    for (first_logits, again_logits) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-9);

    // Changed sequence of the same length: prefix mismatch -> prefill.
    const changed = [_]u16{ 1, 2, 4 };
    const changed_logits = try model.nextLogitsCached(allocator, &changed);
    defer allocator.free(changed_logits);
    const cached_now = model.kv_cached_tokens orelse return error.MissingCachedTokens;
    try std.testing.expectEqualSlices(u16, &changed, cached_now);
}

test "qkv cache is cleared when QAT weights are refreshed" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(80);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 6,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    try model.enableOctalInference();
    try model.enableKvCache(.f16, cfg.context_len);

    const seq = [_]u16{ 1, 2, 3 };
    const logits = try model.nextLogitsCached(allocator, &seq);
    defer allocator.free(logits);
    const layer = &model.layers[0];
    try std.testing.expect(layer.qkv_cache != null);

    model.qat_cache_dirty = true;
    try model.refreshTrinaryTrainingWeights();
    try std.testing.expect(layer.qkv_cache == null);
}

test "kv cache f16/int8 round-trip dequantizes" {
    const allocator = std.testing.allocator;
    const dim: usize = 8;
    const n_layers: usize = 2;
    const cap: usize = 4;
    // f16
    {
        var c = try KvCache.init(allocator, .f16, n_layers, cap, dim);
        defer c.deinit();
        const k = try allocator.alloc(f64, dim);
        defer allocator.free(k);
        const v = try allocator.alloc(f64, dim);
        defer allocator.free(v);
        for (0..dim) |d| {
            k[d] = @as(f64, @floatFromInt(d)) * 0.25 - 1.0;
            v[d] = @as(f64, @floatFromInt(d)) * -0.1 + 0.5;
        }
        c.store(1, 2, k, v);
        const ko = try allocator.alloc(f64, dim);
        defer allocator.free(ko);
        const vo = try allocator.alloc(f64, dim);
        defer allocator.free(vo);
        c.dequantK(1, 2, ko);
        c.dequantV(1, 2, vo);
        for (0..dim) |d| {
            try std.testing.expectApproxEqAbs(k[d], ko[d], 1e-3);
            try std.testing.expectApproxEqAbs(v[d], vo[d], 1e-3);
        }
    }
    // int8
    {
        var c = try KvCache.init(allocator, .int8, n_layers, cap, dim);
        defer c.deinit();
        const k = try allocator.alloc(f64, dim);
        defer allocator.free(k);
        const v = try allocator.alloc(f64, dim);
        defer allocator.free(v);
        for (0..dim) |d| {
            k[d] = @as(f64, @floatFromInt(d)) * 0.25 - 1.0;
            v[d] = @as(f64, @floatFromInt(d)) * -0.1 + 0.5;
        }
        c.store(0, 1, k, v);
        const ko = try allocator.alloc(f64, dim);
        defer allocator.free(ko);
        const vo = try allocator.alloc(f64, dim);
        defer allocator.free(vo);
        c.dequantK(0, 1, ko);
        c.dequantV(0, 1, vo);
        for (0..dim) |d| {
            try std.testing.expectApproxEqAbs(k[d], ko[d], 0.15);
            try std.testing.expectApproxEqAbs(v[d], vo[d], 0.15);
        }
    }
}

test "kv cache cached tokens use the model allocator" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(44);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 6,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    try model.enableKvCache(.f16, cfg.context_len);

    var caller_arena = std.heap.ArenaAllocator.init(allocator);
    defer caller_arena.deinit();
    const caller_alloc = caller_arena.allocator();

    const toks1 = [_]u16{ 1, 2, 3 };
    const l1 = try model.nextLogitsCached(caller_alloc, &toks1);
    try std.testing.expectEqual(cfg.vocab_size, l1.len);
    try std.testing.expect(model.kv_cached_tokens != null);

    const toks2 = [_]u16{ 1, 2, 3, 4 };
    const l2 = try model.nextLogitsCached(caller_alloc, &toks2);
    try std.testing.expectEqual(cfg.vocab_size, l2.len);
    try std.testing.expect(model.kv_cached_tokens != null);

    // Disabling frees the cached token list. This fails if it was allocated
    // with the caller allocator instead of the model allocator.
    model.disableKvCache();
    try std.testing.expect(model.kv_cached_tokens == null);
    try std.testing.expect(model.kv_cache == null);
}

test "forward clears stale kv cached tokens" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(55);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 6,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    try model.enableKvCache(.f16, cfg.context_len);

    const toks1 = [_]u16{ 1, 2, 3 };
    const l1 = try model.nextLogitsCached(allocator, &toks1);
    defer allocator.free(l1);
    try std.testing.expect(model.kv_cached_tokens != null);

    // A normal forward overwrites the KV cache and must drop cached tokens.
    const toks2 = [_]u16{ 2, 3 };
    const l2 = try model.nextLogits(allocator, &toks2);
    defer allocator.free(l2);
    try std.testing.expect(model.kv_cached_tokens == null);

    const l3 = try model.nextLogitsCached(allocator, &toks1);
    defer allocator.free(l3);
    try std.testing.expect(model.kv_cached_tokens != null);

    const tgt = [_]u16{ 3, 4 };
    const loss = try model.evaluate(allocator, &toks2, &tgt);
    try std.testing.expect(std.math.isFinite(loss));
    try std.testing.expect(model.kv_cached_tokens == null);

    // Re-prefilling after the invalidation matches the original logits.
    const again = try model.nextLogitsCached(allocator, &toks1);
    defer allocator.free(again);
    for (l1, again) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-9);
}

test "kv cache incremental matches full path" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(21);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 6,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    try model.enableKvCache(.f16, cfg.context_len);

    const toks1 = [_]u16{ 1, 2, 3 };
    const l1 = try model.nextLogitsCached(allocator, &toks1);
    defer allocator.free(l1);

    // Append a token: incremental path.
    const toks2 = [_]u16{ 1, 2, 3, 4 };
    const l2_cached = try model.nextLogitsCached(allocator, &toks2);
    defer allocator.free(l2_cached);

    // Full (cache) reference on the same model: reset and prefill whole window.
    model.clearKvCache();
    const full = try model.nextLogitsCached(allocator, &toks2);
    defer allocator.free(full);
    for (0..cfg.vocab_size) |i| {
        try std.testing.expectApproxEqAbs(full[i], l2_cached[i], 1e-9);
    }

    // Re-calling with same sequence should reuse and match.
    const l2_again = try model.nextLogitsCached(allocator, &toks2);
    defer allocator.free(l2_again);
    for (0..cfg.vocab_size) |i| {
        try std.testing.expectApproxEqAbs(l2_cached[i], l2_again[i], 1e-9);
    }
}

test "generate with kv cache matches generate without cache" {
    const allocator = std.testing.allocator;
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 6,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    // Model with cache enabled.
    var prng1 = std.Random.DefaultPrng.init(31);
    var m1 = try LanguageModel.init(allocator, cfg, prng1.random());
    defer m1.deinit();
    try m1.enableKvCache(.f16, cfg.context_len);
    const prompt = [_]u16{ 1, 2, 3 };
    var rng1 = std.Random.DefaultPrng.init(99);
    const out1 = try m1.generate(allocator, &prompt, 4, 0.0, rng1.random());
    defer allocator.free(out1);

    // Model without cache, identical weights.
    var prng2 = std.Random.DefaultPrng.init(31);
    var m2 = try LanguageModel.init(allocator, cfg, prng2.random());
    defer m2.deinit();
    var rng2 = std.Random.DefaultPrng.init(99);
    const out2 = try m2.generate(allocator, &prompt, 4, 0.0, rng2.random());
    defer allocator.free(out2);

    try std.testing.expectEqual(out1.len, out2.len);
    for (out1, out2) |a, b| try std.testing.expectEqual(a, b);
}

test "kv cache inference yields finite logits" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(11);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const toks = [_]u16{ 1, 2, 3 };
    const base = try model.nextLogits(allocator, &toks);
    defer allocator.free(base);
    try model.enableKvCache(.f16, cfg.context_len);
    const f16l = try model.nextLogits(allocator, &toks);
    defer allocator.free(f16l);
    for (f16l) |x| try std.testing.expect(std.math.isFinite(x));
    model.disableKvCache();

    try model.enableKvCache(.int8, cfg.context_len);
    const i8l = try model.nextLogits(allocator, &toks);
    defer allocator.free(i8l);
    for (i8l) |x| try std.testing.expect(std.math.isFinite(x));
    model.disableKvCache();
}

test "octal training quantization matches inference thresholds" {
    const allocator = std.testing.allocator;
    // Matrix is [in][out] = 2x3; each output column gets its own max/4 scale.
    var data = [_]f64{
        1.0,  0.2,  -0.5,
        -0.1, -0.9, 0.5,
    };
    var p = Param{ .data = &data, .grad = &.{}, .m = &.{}, .v = &.{} };
    try p.refreshQuantOctal(allocator, 2, 3);
    defer p.clearQuant(allocator);
    const q = p.quant.?;
    const want = [_]f64{
        0.75, 0.225, -0.5,
        0.0,  -0.9,  0.375,
    };
    for (want, q) |w, g| try std.testing.expectApproxEqAbs(w, g, 1e-12);
}

test "octal-aware training keeps master weights and produces finite loss" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(77);
    const cfg = Config{
        .vocab_size = 4,
        .context_len = 4,
        .embed_dim = 4,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 8,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    model.setOctalTraining(true);
    defer model.setOctalTraining(false);
    const seq = [_]u16{ 1, 2, 3, 1 };
    const tgt = [_]u16{ 2, 3, 1, 2 };
    const loss0 = try model.trainStep(&seq, &tgt);
    try std.testing.expect(std.math.isFinite(loss0));
    try std.testing.expect(model.w_out.quant != null);
    try std.testing.expect(model.layers[0].params[P.wq].quant != null);
    for (0..20) |_| _ = try model.trainStep(&seq, &tgt);
}

test "octal inference is opt-in and returns to float when disabled" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const seq = [_]u16{ 1, 2, 3 };
    const tgt = [_]u16{ 2, 3, 4 };
    const float_before = try model.evaluate(allocator, &seq, &tgt);

    try model.enableOctalInference();
    const oct_loss = try model.evaluate(allocator, &seq, &tgt);
    try std.testing.expect(std.math.isFinite(oct_loss) and oct_loss > 0);

    model.disableOctalInference();
    const float_after = try model.evaluate(allocator, &seq, &tgt);
    try std.testing.expectApproxEqAbs(float_before, float_after, 1e-12);
}

test "binary training quantization matches inference thresholds" {
    const allocator = std.testing.allocator;
    // Matrix is [in][out] = 2x3; each output column gets its own mean-abs scale.
    var data = [_]f64{
        1.0,  0.2,  -0.5,
        -0.1, -0.9, 0.5,
    };
    var p = Param{ .data = &data, .grad = &.{}, .m = &.{}, .v = &.{} };
    try p.refreshQuantBinary(allocator, 2, 3);
    defer p.clearQuant(allocator);
    const q = p.quant.?;
    const want = [_]f64{
        0.55,  0.55,  -0.5,
        -0.55, -0.55, 0.5,
    };
    for (want, q) |w, g| try std.testing.expectApproxEqAbs(w, g, 1e-12);
}

test "binary-aware training keeps master weights and produces finite loss" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(91);
    const cfg = Config{
        .vocab_size = 4,
        .context_len = 4,
        .embed_dim = 4,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 8,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    model.setBinaryTraining(true);
    defer model.setBinaryTraining(false);
    const seq = [_]u16{ 1, 2, 3, 1 };
    const tgt = [_]u16{ 2, 3, 1, 2 };
    const loss0 = try model.trainStep(&seq, &tgt);
    try std.testing.expect(std.math.isFinite(loss0));
    try std.testing.expect(model.w_out.quant != null);
    try std.testing.expect(model.layers[0].params[P.wq].quant != null);
    for (0..20) |_| _ = try model.trainStep(&seq, &tgt);
}

test "binary inference is opt-in and returns to float when disabled" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const seq = [_]u16{ 1, 2, 3 };
    const tgt = [_]u16{ 2, 3, 4 };
    const float_before = try model.evaluate(allocator, &seq, &tgt);

    try model.enableBinaryInference();
    const bin_loss = try model.evaluate(allocator, &seq, &tgt);
    try std.testing.expect(std.math.isFinite(bin_loss) and bin_loss > 0);

    model.disableBinaryInference();
    const float_after = try model.evaluate(allocator, &seq, &tgt);
    try std.testing.expectApproxEqAbs(float_before, float_after, 1e-12);
}

test "mixed octal/trinary training and inference stay finite" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(101);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    model.setMixedTraining(true);
    defer model.setMixedTraining(false);
    const seq = [_]u16{ 1, 2, 3, 1 };
    const tgt = [_]u16{ 2, 3, 1, 2 };
    const loss0 = try model.trainStep(&seq, &tgt);
    try std.testing.expect(std.math.isFinite(loss0));
    try std.testing.expect(model.w_out.quant != null);
    try std.testing.expect(model.layers[0].params[P.wq].quant != null);
    try std.testing.expect(model.layers[0].params[P.w1].quant != null);

    const seq3 = [_]u16{ 1, 2, 3 };
    const tgt3 = [_]u16{ 2, 3, 4 };
    const float_before = try model.evaluate(allocator, &seq3, &tgt3);
    try model.enableMixedInference();
    try std.testing.expect(model.layers[0].params[P.wq].oct != null);
    try std.testing.expect(model.layers[0].params[P.w1].trit != null);
    const mixed_loss = try model.evaluate(allocator, &seq3, &tgt3);
    try std.testing.expect(std.math.isFinite(mixed_loss) and mixed_loss > 0);
    model.disableMixedInference();
    const float_after = try model.evaluate(allocator, &seq3, &tgt3);
    try std.testing.expectApproxEqAbs(float_before, float_after, 1e-12);
}

test "inference modes can switch on one model without stale caches" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(202);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const tokens = [_]u16{ 1, 2, 3 };
    const baseline = try model.nextLogits(allocator, &tokens);
    defer allocator.free(baseline);

    // Octal mode uses octal caches and no conflicting caches.
    try model.enableOctalInference();
    try std.testing.expect(model.w_out.oct != null);
    try std.testing.expect(model.layers[0].params[P.wq].oct != null);
    try std.testing.expect(model.layers[0].params[P.w1].oct != null);
    try std.testing.expect(model.w_out.trit == null);
    try std.testing.expect(model.layers[0].params[P.w1].trit == null);
    const octal_logits = try model.nextLogits(allocator, &tokens);
    defer allocator.free(octal_logits);
    for (octal_logits) |v| try std.testing.expect(std.math.isFinite(v));
    model.disableOctalInference();
    try std.testing.expect(model.w_out.oct == null);
    try std.testing.expect(model.layers[0].params[P.wq].oct == null);
    const restored_oct = try model.nextLogits(allocator, &tokens);
    defer allocator.free(restored_oct);
    for (baseline, restored_oct) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-12);

    // Trinary mode clears the octal caches and builds trinary caches.
    try model.enableTrinaryInference();
    try std.testing.expect(model.w_out.trit != null);
    try std.testing.expect(model.layers[0].params[P.wq].trit != null);
    try std.testing.expect(model.layers[0].params[P.w1].trit != null);
    try std.testing.expect(model.w_out.oct == null);
    try std.testing.expect(model.layers[0].params[P.wq].oct == null);
    const trinary_logits = try model.nextLogits(allocator, &tokens);
    defer allocator.free(trinary_logits);
    for (trinary_logits) |v| try std.testing.expect(std.math.isFinite(v));
    model.disableTrinaryInference();
    const restored_tri = try model.nextLogits(allocator, &tokens);
    defer allocator.free(restored_tri);
    for (baseline, restored_tri) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-12);

    // Mixed mode uses octal attention/output and trinary MLP caches.
    try model.enableMixedInference();
    try std.testing.expect(model.w_out.oct != null);
    try std.testing.expect(model.layers[0].params[P.wq].oct != null);
    try std.testing.expect(model.layers[0].params[P.w1].trit != null);
    try std.testing.expect(model.layers[0].params[P.w1].oct == null);
    const mixed_logits = try model.nextLogits(allocator, &tokens);
    defer allocator.free(mixed_logits);
    for (mixed_logits) |v| try std.testing.expect(std.math.isFinite(v));
    model.disableMixedInference();
    const restored_mixed = try model.nextLogits(allocator, &tokens);
    defer allocator.free(restored_mixed);
    for (baseline, restored_mixed) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-12);

    // Enabling modes in sequence must not leave a stale cache from the
    // previous mode behind.
    try model.enableOctalInference();
    try model.enableTrinaryInference();
    try std.testing.expect(model.w_out.oct == null);
    try std.testing.expect(model.layers[0].params[P.wq].trit != null);
    const seq_trinary = try model.nextLogits(allocator, &tokens);
    defer allocator.free(seq_trinary);
    for (seq_trinary) |v| try std.testing.expect(std.math.isFinite(v));

    try model.enableMixedInference();
    try std.testing.expect(model.layers[0].params[P.wq].oct != null);
    try std.testing.expect(model.layers[0].params[P.w1].trit != null);
    try std.testing.expect(model.layers[0].params[P.w1].oct == null);
    const seq_mixed = try model.nextLogits(allocator, &tokens);
    defer allocator.free(seq_mixed);
    for (seq_mixed) |v| try std.testing.expect(std.math.isFinite(v));
}

test "mixed packed format round-trips and shrinks storage" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var prng = std.Random.DefaultPrng.init(7);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &dir_buffer);
    const path = try std.fmt.allocPrint(allocator, "{s}/mixed.bin", .{dir_buffer[0..dir_len]});
    defer allocator.free(path);

    try model.saveMixed(io, path);
    var loaded = try LanguageModel.load(allocator, io, path);
    defer loaded.deinit();

    try std.testing.expectEqual(model.parameterCount(), loaded.parameterCount());

    const tokens = [_]u16{ 1, 2, 3 };
    const before = try model.nextLogits(allocator, &tokens);
    defer allocator.free(before);
    const after = try loaded.nextLogits(allocator, &tokens);
    defer allocator.free(after);
    // Mixed packing is quantized; allow larger tolerance.
    for (before, after) |b, a| try std.testing.expectApproxEqAbs(b, a, 1.0);

    // File must be smaller than compact f32 save.
    const f32_path = try std.fmt.allocPrint(allocator, "{s}/f32.bin", .{dir_buffer[0..dir_len]});
    defer allocator.free(f32_path);
    try model.save(io, f32_path);
    const mixed_stat = try std.Io.Dir.cwd().statFile(io, path, .{});
    const f32_stat = try std.Io.Dir.cwd().statFile(io, f32_path, .{});
    try std.testing.expect(mixed_stat.size < f32_stat.size);

    // Exact packed size: 3 bits for octal params, 2 bits for trinary params.
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const params = try model.collectParamsConst(arena_state.allocator());
    var expected: usize = save_header_len_t3;
    expected += params.len; // one kind byte per param
    for (params, 0..) |p, idx| {
        const spec = paramStorageForIndex(idx, cfg, true);
        switch (spec.kind) {
            .f32_full => expected += p.data.len * @sizeOf(f32),
            .ternary_out => expected += 4 + spec.out_dim * @sizeOf(f32) + (p.data.len * 2 + 7) / 8,
            .octal_out => expected += 4 + spec.out_dim * @sizeOf(f32) + (p.data.len * 3 + 7) / 8,
        }
    }
    try std.testing.expectEqual(expected, mixed_stat.size);
}

test "language model rejects bad sequences" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(1);
    const cfg = Config{
        .vocab_size = 4,
        .context_len = 3,
        .embed_dim = 4,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 8,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const too_long = [_]u16{ 1, 2, 3, 1 };
    try std.testing.expectError(error.InvalidSequence, model.trainStep(&too_long, &too_long));
    const bad_token = [_]u16{ 1, 9 };
    try std.testing.expectError(error.InvalidToken, model.trainStep(&bad_token, &bad_token));
    const empty: []const u16 = &.{};
    try std.testing.expectError(error.InvalidSequence, model.nextLogits(allocator, empty));
}

test "quantization plan respects budget" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(99);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    // Unlimited budget: everything can be kept f32.
    var big = try model.planQuantization(allocator, std.math.maxInt(usize));
    defer big.deinit(allocator);
    for (big.keep_f32) |k| try std.testing.expect(k);

    // Tight budget: total must not exceed it.
    const budget = big.total_bytes;
    var plan = try model.planQuantization(allocator, budget);
    defer plan.deinit(allocator);
    try std.testing.expect(plan.total_bytes <= budget);

    // Impossible budget (even all-ternary exceeds it).
    try std.testing.expectError(error.BudgetTooSmall, model.planQuantization(allocator, 0));
}

test "linear forward falls back to float path when out_dim exceeds the int8 buffer" {
    const allocator = std.testing.allocator;
    const in_dim: usize = 3;
    const out_dim: usize = 2049;
    const tokens: usize = 2;

    const w_i8 = try allocator.alloc(i8, in_dim * out_dim);
    defer allocator.free(w_i8);
    for (w_i8, 0..) |*wi, idx| {
        wi.* = switch (idx % 3) {
            0 => 1,
            1 => 0,
            else => -1,
        };
    }
    const w = Param{
        .data = &[_]f64{},
        .grad = &[_]f64{},
        .m = &[_]f64{},
        .v = &[_]f64{},
        .ternary_scale = 0.75,
        .ternary_i8 = w_i8,
    };
    const x = try allocator.alloc(f64, tokens * in_dim);
    defer allocator.free(x);
    @memcpy(x, &[_]f64{ 2.0, -1.0, 0.5, -0.25, 1.5, 0.75 });
    const out = try allocator.alloc(f64, tokens * out_dim);
    defer allocator.free(out);

    const expectedAt = struct {
        fn get(xv: []const f64, wv: []const i8, tok: usize, o: usize, cols: usize, scale: f64) f64 {
            var sum: f64 = 0.0;
            for (0..3) |i| sum += xv[tok * 3 + i] * @as(f64, @floatFromInt(wv[i * cols + o]));
            return sum * scale;
        }
    }.get;

    try linearForward(x, &w, null, out, tokens, in_dim, out_dim, false);
    for (0..tokens) |t| {
        for (0..out_dim) |o| {
            try std.testing.expectApproxEqAbs(expectedAt(x, w_i8, t, o, out_dim, 0.75), out[t * out_dim + o], 1e-12);
        }
    }

    // The worker-range path has the same guard.
    @memset(out, 0.0);
    const ctx = LinearFwdCtx{ .x = x, .w = &w, .b = null, .out = out, .in_dim = in_dim, .out_dim = out_dim, .trinary_training = false };
    linearForwardRange(ctx, 0, tokens);
    for (0..tokens) |t| {
        for (0..out_dim) |o| {
            try std.testing.expectApproxEqAbs(expectedAt(x, w_i8, t, o, out_dim, 0.75), out[t * out_dim + o], 1e-12);
        }
    }
}

test "fused QKV int8 matches separate linearForward" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(77);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const layer = &model.layers[0];
    const dim = cfg.embed_dim;
    // input
    var x: [4 * 8]f64 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 5)) * 0.25 - 0.5;

    const modes = [_]enum { oct, trit, bin }{ .oct, .trit, .bin };
    for (modes) |m| {
        switch (m) {
            .oct => try model.enableOctalInference(),
            .trit => try model.enableTrinaryInference(),
            .bin => try model.enableBinaryInference(),
        }
        const wq = layer.weight(P.wq);
        const wk = layer.weight(P.wk);
        const wv = layer.weight(P.wv);
        const bq = layer.data(P.bq);
        const bk = layer.data(P.bk);
        const bv = layer.data(P.bv);

        // fused
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const qf = try allocator.alloc(f64, 4 * dim);
        defer allocator.free(qf);
        const kf = try allocator.alloc(f64, 4 * dim);
        defer allocator.free(kf);
        const vf = try allocator.alloc(f64, 4 * dim);
        defer allocator.free(vf);
        const fused_ok = fusedQKVInt8(allocator, arena, layer, &x, bq, bk, bv, qf, kf, vf, 4, dim);
        try std.testing.expect(fused_ok);

        // separate
        const qs = try allocator.alloc(f64, 4 * dim);
        defer allocator.free(qs);
        const ks = try allocator.alloc(f64, 4 * dim);
        defer allocator.free(ks);
        const vs = try allocator.alloc(f64, 4 * dim);
        defer allocator.free(vs);
        try linearForward(&x, wq, bq, qs, 4, dim, dim, false);
        try linearForward(&x, wk, bk, ks, 4, dim, dim, false);
        try linearForward(&x, wv, bv, vs, 4, dim, dim, false);

        for (qf, qs) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-9);
        for (kf, ks) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-9);
        for (vf, vs) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-9);
    }
}

test "tiled dense matmul and backward match scalar reference" {
    const allocator = std.testing.allocator;
    const tokens: usize = 19;
    const in_dim: usize = 13;
    const out_dim: usize = 29;
    var prng = std.Random.DefaultPrng.init(1234);
    const rng = prng.random();
    const x = try allocator.alloc(f64, tokens * in_dim);
    defer allocator.free(x);
    const w = try allocator.alloc(f64, in_dim * out_dim);
    defer allocator.free(w);
    const b = try allocator.alloc(f64, out_dim);
    defer allocator.free(b);
    const dout = try allocator.alloc(f64, tokens * out_dim);
    defer allocator.free(dout);
    for (x) |*v| v.* = rng.float(f64) * 2.0 - 1.0;
    for (w) |*v| v.* = rng.float(f64) * 2.0 - 1.0;
    for (b) |*v| v.* = rng.float(f64) * 2.0 - 1.0;
    for (dout) |*v| v.* = rng.float(f64) * 2.0 - 1.0;

    const out = try allocator.alloc(f64, tokens * out_dim);
    defer allocator.free(out);
    linearForwardFloatRange(w, x, b, out, in_dim, out_dim, 0, tokens);
    for (0..tokens) |t| {
        for (0..out_dim) |o| {
            var expected = b[o];
            for (0..in_dim) |i| expected += x[t * in_dim + i] * w[i * out_dim + o];
            try std.testing.expectApproxEqAbs(expected, out[t * out_dim + o], 1e-11);
        }
    }

    const dx_ref = try allocator.alloc(f64, tokens * in_dim);
    defer allocator.free(dx_ref);
    const dw_ref = try allocator.alloc(f64, in_dim * out_dim);
    defer allocator.free(dw_ref);
    const db_ref = try allocator.alloc(f64, out_dim);
    defer allocator.free(db_ref);
    @memset(dx_ref, 0.0);
    @memset(dw_ref, 0.0);
    @memset(db_ref, 0.0);
    for (0..tokens) |t| {
        for (0..out_dim) |o| {
            const g = dout[t * out_dim + o];
            db_ref[o] += g;
            for (0..in_dim) |i| {
                dx_ref[t * in_dim + i] += w[i * out_dim + o] * g;
                dw_ref[i * out_dim + o] += x[t * in_dim + i] * g;
            }
        }
    }

    const dx = try allocator.alloc(f64, tokens * in_dim);
    defer allocator.free(dx);
    const dw = try allocator.alloc(f64, in_dim * out_dim);
    defer allocator.free(dw);
    const db = try allocator.alloc(f64, out_dim);
    defer allocator.free(db);

    const prev_threads = threadCount();
    defer setThreads(prev_threads);
    setThreads(1);
    @memset(dw, 0.0);
    @memset(db, 0.0);
    linearBackward(x, w, dout, dx, dw, db, tokens, in_dim, out_dim);
    for (dx, dx_ref) |a, e| try std.testing.expectApproxEqAbs(e, a, 1e-9);
    for (dw, dw_ref) |a, e| try std.testing.expectApproxEqAbs(e, a, 1e-9);
    for (db, db_ref) |a, e| try std.testing.expectApproxEqAbs(e, a, 1e-9);

    // Worker partitions split by output feature / token range must match too.
    @memset(dw, 0.0);
    @memset(db, 0.0);
    const wctx = LinearBwdWeightCtx{ .x = x, .dout = dout, .dw = dw, .db = db, .tokens = tokens, .in_dim = in_dim, .out_dim = out_dim };
    linearBackwardWeightRange(wctx, 0, 11);
    linearBackwardWeightRange(wctx, 11, out_dim);
    const ictx = LinearBwdInputCtx{ .w = w, .dout = dout, .dx = dx, .in_dim = in_dim, .out_dim = out_dim };
    linearBackwardInputRange(ictx, 0, 5);
    linearBackwardInputRange(ictx, 5, 12);
    linearBackwardInputRange(ictx, 12, tokens);
    for (dx, dx_ref) |a, e| try std.testing.expectApproxEqAbs(e, a, 1e-9);
    for (dw, dw_ref) |a, e| try std.testing.expectApproxEqAbs(e, a, 1e-9);
    for (db, db_ref) |a, e| try std.testing.expectApproxEqAbs(e, a, 1e-9);
}

test "LM loader rejects truncated packed models and huge headers" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(123);
    const cfg = Config{
        .vocab_size = 8,
        .context_len = 4,
        .embed_dim = 8,
        .n_heads = 2,
        .n_layers = 1,
        .mlp_dim = 16,
    };
    var model = try LanguageModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try model.saveMixedToWriter(&out.writer);
    const bytes = out.written();
    try std.testing.expectError(error.InvalidFile, LanguageModel.loadFromBytes(allocator, bytes[0 .. bytes.len - 1]));

    var bad: [save_header_len_t3]u8 = @splat(0);
    @memcpy(bad[0..save_tag_t3.len], save_tag_t3);
    std.mem.writeInt(u32, bad[8..12], 1_000_000, .little);
    std.mem.writeInt(u32, bad[12..16], 4, .little);
    std.mem.writeInt(u32, bad[16..20], 1_000_000, .little);
    std.mem.writeInt(u32, bad[20..24], 1, .little);
    std.mem.writeInt(u32, bad[24..28], 1, .little);
    std.mem.writeInt(u32, bad[28..32], 1_000_000, .little);
    try std.testing.expectError(error.InvalidFile, LanguageModel.loadFromBytes(allocator, &bad));
}

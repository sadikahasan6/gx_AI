//! Tiny constant-state recurrent LM (Rule 2 prototype).
//! Constant hidden state per layer (no attention, no KV cache).
//! Format: GXRMv1 (f32 weights).

const std = @import("std");

pub const Config = struct {
    vocab_size: usize = 256,
    embed_dim: usize = 64,
    hidden_dim: usize = 128,
    n_layers: usize = 1,
    learning_rate: f64 = 0.01,
    beta1: f64 = 0.9,
    beta2: f64 = 0.999,
    eps: f64 = 1e-8,
    grad_clip: f64 = 1.0,

    pub fn validate(self: Config) !void {
        if (self.vocab_size < 2) return error.InvalidConfig;
        if (self.embed_dim == 0 or self.hidden_dim == 0 or self.n_layers == 0) return error.InvalidConfig;
    }
};

fn checkedAddUsize(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch error.InvalidFile;
}

fn checkedMulUsize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.InvalidFile;
}

/// Number of f32 weights stored in a saved recurrent model.
fn payloadFloatCount(cfg: Config) !usize {
    const vocab = cfg.vocab_size;
    const embed = cfg.embed_dim;
    const hidden = cfg.hidden_dim;
    const h2 = try checkedMulUsize(hidden, hidden);
    var total: usize = 0;
    total = try checkedAddUsize(total, try checkedMulUsize(vocab, embed));
    total = try checkedAddUsize(total, try checkedMulUsize(hidden, embed));
    total = try checkedAddUsize(total, h2);
    total = try checkedAddUsize(total, hidden);
    if (cfg.n_layers > 1) {
        const extra_layer = try checkedAddUsize(try checkedAddUsize(h2, h2), hidden);
        total = try checkedAddUsize(total, try checkedMulUsize(cfg.n_layers - 1, extra_layer));
    }
    total = try checkedAddUsize(total, try checkedMulUsize(vocab, hidden));
    total = try checkedAddUsize(total, vocab);
    return total;
}

const Param = struct {
    data: []f64,
    grad: []f64,
    m: []f64,
    v: []f64,

    fn init(allocator: std.mem.Allocator, len: usize, rng: std.Random, scale: f64) !Param {
        const data = try allocator.alloc(f64, len);
        errdefer allocator.free(data);
        const grad = try allocator.alloc(f64, len);
        errdefer allocator.free(grad);
        const m = try allocator.alloc(f64, len);
        errdefer allocator.free(m);
        const v = try allocator.alloc(f64, len);
        errdefer allocator.free(v);
        if (scale == 0) {
            @memset(data, 0.0);
        } else {
            for (data) |*x| x.* = (rng.float(f64) - 0.5) * 2.0 * scale;
        }
        @memset(grad, 0.0);
        @memset(m, 0.0);
        @memset(v, 0.0);
        return .{ .data = data, .grad = grad, .m = m, .v = v };
    }
    fn deinit(self: *Param, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        allocator.free(self.grad);
        allocator.free(self.m);
        allocator.free(self.v);
    }
    fn zeroGrad(self: *Param) void {
        @memset(self.grad, 0.0);
    }
    fn adam(self: *Param, cfg: Config, step: usize) void {
        const t: f64 = @floatFromInt(step);
        const bc1 = 1.0 - std.math.pow(f64, cfg.beta1, t);
        const bc2 = 1.0 - std.math.pow(f64, cfg.beta2, t);
        for (self.data, self.grad, self.m, self.v) |*w, g, *mm, *vv| {
            mm.* = cfg.beta1 * mm.* + (1.0 - cfg.beta1) * g;
            vv.* = cfg.beta2 * vv.* + (1.0 - cfg.beta2) * g * g;
            w.* -= cfg.learning_rate * (mm.* / bc1) / (@sqrt(vv.* / bc2) + cfg.eps);
        }
    }
};

fn zeros(allocator: std.mem.Allocator, n: usize) ![]f64 {
    const s = try allocator.alloc(f64, n);
    @memset(s, 0.0);
    return s;
}

fn clipGrad(params: []const *Param, max_norm: f64) void {
    var sum: f64 = 0.0;
    for (params) |p| for (p.grad) |g| {
        sum += g * g;
    };
    const norm = @sqrt(sum);
    if (norm > max_norm and norm > 0) {
        const s = max_norm / norm;
        for (params) |p| for (p.grad) |*g| {
            g.* *= s;
        };
    }
}

const Layer = struct {
    wx: Param, // hidden x in_dim
    wh: Param, // hidden x hidden
    b: Param, // hidden

    fn init(allocator: std.mem.Allocator, in_dim: usize, hidden: usize, rng: std.Random) !Layer {
        return .{
            .wx = try Param.init(allocator, hidden * in_dim, rng, 0.1),
            .wh = try Param.init(allocator, hidden * hidden, rng, 0.05),
            .b = try Param.init(allocator, hidden, rng, 0),
        };
    }
    fn deinit(self: *Layer, a: std.mem.Allocator) void {
        self.wx.deinit(a);
        self.wh.deinit(a);
        self.b.deinit(a);
    }
};

pub const RecurrentModel = struct {
    allocator: std.mem.Allocator,
    config: Config,
    token_emb: Param, // vocab x embed
    layers: []Layer,
    out_w: Param, // vocab x hidden
    out_b: Param, // vocab
    step_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator, config: Config, rng: std.Random) !RecurrentModel {
        try config.validate();
        var emb = try Param.init(allocator, config.vocab_size * config.embed_dim, rng, 0.1);
        errdefer emb.deinit(allocator);
        const layers = try allocator.alloc(Layer, config.n_layers);
        errdefer allocator.free(layers);
        var made: usize = 0;
        errdefer for (layers[0..made]) |*l| l.deinit(allocator);
        for (layers) |*l| {
            const in_dim = if (made == 0) config.embed_dim else config.hidden_dim;
            l.* = try Layer.init(allocator, in_dim, config.hidden_dim, rng);
            made += 1;
        }
        var out_w = try Param.init(allocator, config.vocab_size * config.hidden_dim, rng, 0.1);
        errdefer out_w.deinit(allocator);
        const out_b = try Param.init(allocator, config.vocab_size, rng, 0);
        return .{ .allocator = allocator, .config = config, .token_emb = emb, .layers = layers, .out_w = out_w, .out_b = out_b };
    }

    pub fn deinit(self: *RecurrentModel) void {
        self.token_emb.deinit(self.allocator);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.out_w.deinit(self.allocator);
        self.out_b.deinit(self.allocator);
    }

    pub fn parameterCount(self: *const RecurrentModel) usize {
        var n: usize = self.token_emb.data.len + self.out_w.data.len + self.out_b.data.len;
        for (self.layers) |l| n += l.wx.data.len + l.wh.data.len + l.b.data.len;
        return n;
    }

    fn collectParams(self: *RecurrentModel, allocator: std.mem.Allocator) ![]*Param {
        const n = 2 + 1 + self.layers.len * 3; // emb, out_w, out_b + layers
        const list = try allocator.alloc(*Param, n);
        var i: usize = 0;
        list[i] = &self.token_emb;
        i += 1;
        for (self.layers) |*l| {
            list[i] = &l.wx;
            i += 1;
            list[i] = &l.wh;
            i += 1;
            list[i] = &l.b;
            i += 1;
        }
        list[i] = &self.out_w;
        i += 1;
        list[i] = &self.out_b;
        i += 1;
        return list;
    }

    fn collectParamsConst(self: *const RecurrentModel, allocator: std.mem.Allocator) ![]*const Param {
        const n = 2 + 1 + self.layers.len * 3;
        const list = try allocator.alloc(*const Param, n);
        var i: usize = 0;
        list[i] = &self.token_emb;
        i += 1;
        for (self.layers) |*l| {
            list[i] = &l.wx;
            i += 1;
            list[i] = &l.wh;
            i += 1;
            list[i] = &l.b;
            i += 1;
        }
        list[i] = &self.out_w;
        i += 1;
        list[i] = &self.out_b;
        i += 1;
        return list;
    }

    fn zeroGradAll(self: *RecurrentModel, allocator: std.mem.Allocator) !void {
        const ps = try self.collectParams(allocator);
        defer allocator.free(ps);
        for (ps) |p| p.zeroGrad();
    }

    /// Forward + BPTT over one sequence. Returns average cross-entropy loss.
    pub fn trainStep(self: *RecurrentModel, allocator: std.mem.Allocator, tokens: []const u16) !f64 {
        if (tokens.len < 2) return error.SequenceTooShort;
        try self.zeroGradAll(allocator);
        const cfg = self.config;
        const H = cfg.hidden_dim;
        const V = cfg.vocab_size;
        const L = self.layers.len;
        const T = tokens.len - 1; // predictions

        // states[t][l][h] for t=0..T (t=0 is initial zero state)
        const state_size = (T + 1) * L * H;
        const states = try zeros(allocator, state_size);
        defer allocator.free(states);
        const preacts = try zeros(allocator, T * L * H); // pre-tanh
        defer allocator.free(preacts);
        // store input to each layer per t
        const inputs_store = try allocator.alloc([]f64, L);
        defer allocator.free(inputs_store);
        for (inputs_store, 0..) |*s, li| {
            const in_dim = if (li == 0) cfg.embed_dim else H;
            s.* = try zeros(allocator, T * in_dim);
        }
        defer for (inputs_store) |s| allocator.free(s);

        var loss: f64 = 0.0;
        const scale = 1.0 / @as(f64, @floatFromInt(T));

        // Forward pass
        for (0..T) |t| {
            const tok = tokens[t];
            // layer 0 input = embedding
            const emb_off = @as(usize, tok) * cfg.embed_dim;
            @memcpy(inputs_store[0][t * cfg.embed_dim .. (t + 1) * cfg.embed_dim], self.token_emb.data[emb_off .. emb_off + cfg.embed_dim]);

            for (0..L) |li| {
                const in_dim = if (li == 0) cfg.embed_dim else H;
                const prev_h = states[t * L * H + li * H .. t * L * H + (li + 1) * H];
                const cur_h = states[(t + 1) * L * H + li * H .. (t + 1) * L * H + (li + 1) * H];
                const pre = preacts[t * L * H + li * H .. t * L * H + (li + 1) * H];
                const x = inputs_store[li][t * in_dim .. (t + 1) * in_dim];
                const layer = &self.layers[li];
                // pre = Wx*x + Wh*prev_h + b
                @memcpy(pre, layer.b.data);
                for (0..H) |j| {
                    var sum = pre[j];
                    const wx_row = layer.wx.data[j * in_dim .. (j + 1) * in_dim];
                    for (x, wx_row) |xv, wv| sum += xv * wv;
                    const wh_row = layer.wh.data[j * H .. (j + 1) * H];
                    for (prev_h, wh_row) |hv, wv| sum += hv * wv;
                    pre[j] = sum;
                    cur_h[j] = std.math.tanh(sum);
                }
                // input to next layer
                if (li + 1 < L) {
                    @memcpy(inputs_store[li + 1][t * H .. (t + 1) * H], cur_h);
                }
            }

            // logits
            const top_h = states[(t + 1) * L * H + (L - 1) * H .. (t + 1) * L * H + L * H];
            const logits = try allocator.alloc(f64, V);
            defer allocator.free(logits);
            @memcpy(logits, self.out_b.data);
            for (0..V) |o| {
                var sum = logits[o];
                const row = self.out_w.data[o * H .. (o + 1) * H];
                for (top_h, row) |hv, wv| sum += hv * wv;
                logits[o] = sum;
            }
            var max_v: f64 = logits[0];
            for (logits[1..]) |v| {
                if (v > max_v) max_v = v;
            }
            var sum_exp: f64 = 0.0;
            for (logits) |v| sum_exp += @exp(v - max_v);
            const target = tokens[t + 1];
            loss += -((logits[target] - max_v) - @log(sum_exp)) * scale;

            // dlogits
            const dlogits = try allocator.alloc(f64, V);
            defer allocator.free(dlogits);
            for (logits, 0..) |v, oi| {
                const prob = @exp(v - max_v) / sum_exp;
                dlogits[oi] = ((if (oi == target) prob - 1.0 else prob)) * scale;
            }
            // out_w/out_b grads
            for (0..V) |o| {
                self.out_b.grad[o] += dlogits[o];
                const row = self.out_w.grad[o * H .. (o + 1) * H];
                const wrow = self.out_w.data[o * H .. (o + 1) * H];
                _ = wrow;
                const dl = dlogits[o];
                for (0..H) |j| row[j] += dl * top_h[j];
            }
            // dh for top layer
            var dh_next = try zeros(allocator, L * H); // dh flowing into time t for each layer
            defer allocator.free(dh_next);
            // gradient into top_h from logits
            for (0..V) |o| {
                const dl = dlogits[o];
                const row = self.out_w.data[o * H .. (o + 1) * H];
                for (0..H) |j| dh_next[(L - 1) * H + j] += dl * row[j];
            }
            // BPTT through layers at time t (truncated to 1-step contribution per token).
            var li_rev: usize = L;
            while (li_rev > 0) {
                li_rev -= 1;
                const in_dim = if (li_rev == 0) cfg.embed_dim else H;
                const x = inputs_store[li_rev][t * in_dim .. (t + 1) * in_dim];
                const prev_h = states[t * L * H + li_rev * H .. t * L * H + (li_rev + 1) * H];
                const cur_h = states[(t + 1) * L * H + li_rev * H .. (t + 1) * L * H + (li_rev + 1) * H];
                const dh = dh_next[li_rev * H .. (li_rev + 1) * H];
                // dtanh
                var dpre = try allocator.alloc(f64, H);
                defer allocator.free(dpre);
                for (0..H) |j| dpre[j] = dh[j] * (1.0 - cur_h[j] * cur_h[j]);
                // grads
                const layer = &self.layers[li_rev];
                for (0..H) |j| {
                    layer.b.grad[j] += dpre[j];
                    const wxg = layer.wx.grad[j * in_dim .. (j + 1) * in_dim];
                    const wxw = layer.wx.data[j * in_dim .. (j + 1) * in_dim];
                    _ = wxw;
                    for (0..in_dim) |i| wxg[i] += dpre[j] * x[i];
                    const whg = layer.wh.grad[j * H .. (j + 1) * H];
                    for (0..H) |k| whg[k] += dpre[j] * prev_h[k];
                }
                // dx into lower layer / embedding
                if (li_rev > 0) {
                    const dx = dh_next[(li_rev - 1) * H .. li_rev * H];
                    @memset(dx, 0.0);
                    for (0..H) |j| {
                        const wx_row = layer.wx.data[j * in_dim .. (j + 1) * in_dim];
                        const dp = dpre[j];
                        for (0..in_dim) |i| dx[i] += dp * wx_row[i];
                    }
                } else {
                    const tok2 = tokens[t];
                    const emb_g = self.token_emb.grad[@as(usize, tok2) * cfg.embed_dim .. (@as(usize, tok2) + 1) * cfg.embed_dim];
                    for (0..H) |j| {
                        const wx_row = layer.wx.data[j * in_dim .. (j + 1) * in_dim];
                        const dp = dpre[j];
                        for (0..in_dim) |i| emb_g[i] += dp * wx_row[i];
                    }
                }
            }
        }

        // clip + adam
        const ps = try self.collectParams(allocator);
        defer allocator.free(ps);
        clipGrad(ps, cfg.grad_clip);
        // adam
        self.step_count += 1;
        for (ps) |p| p.adam(cfg, self.step_count);

        return loss;
    }

    pub fn generate(
        self: *const RecurrentModel,
        allocator: std.mem.Allocator,
        prompt_tokens: []const u16,
        max_new: usize,
        temperature: f64,
        rng: std.Random,
    ) ![]u16 {
        const cfg = self.config;
        const H = cfg.hidden_dim;
        const L = self.layers.len;
        const V = cfg.vocab_size;
        const states = try zeros(allocator, L * H);
        defer allocator.free(states);

        var out: std.ArrayList(u16) = .empty;
        errdefer out.deinit(allocator);

        // helper to run one token through and produce logits
        const logits = try allocator.alloc(f64, V);
        defer allocator.free(logits);

        var last_logits_valid = false;
        // feed prompt
        for (prompt_tokens) |tok| {
            try out.append(allocator, tok);
            self.forwardOne(tok, states, logits);
            last_logits_valid = true;
        }
        if (!last_logits_valid) {
            // no prompt: start from token 0
            self.forwardOne(0, states, logits);
        }

        var n: usize = 0;
        while (n < max_new) : (n += 1) {
            const next = sample(logits, temperature, rng);
            try out.append(allocator, next);
            self.forwardOne(next, states, logits);
        }
        return out.toOwnedSlice(allocator);
    }

    fn forwardOne(self: *const RecurrentModel, tok: u16, states: []f64, logits: []f64) void {
        const cfg = self.config;
        const H = cfg.hidden_dim;
        const L = self.layers.len;
        const V = cfg.vocab_size;
        // input
        const emb_off = @as(usize, tok) * cfg.embed_dim;
        var cur_in: []const f64 = self.token_emb.data[emb_off .. emb_off + cfg.embed_dim];
        var tmp_a: [1024]f64 = undefined;
        var tmp_b: [1024]f64 = undefined;
        for (0..L) |li| {
            const in_dim = if (li == 0) cfg.embed_dim else H;
            const prev_h = states[li * H .. (li + 1) * H];
            const layer = &self.layers[li];
            // compute new h into tmp_a or tmp_b
            const out_h = if (li % 2 == 0) tmp_a[0..H] else tmp_b[0..H];
            for (0..H) |j| {
                var sum = layer.b.data[j];
                const wx_row = layer.wx.data[j * in_dim .. (j + 1) * in_dim];
                const x = cur_in[0..in_dim];
                for (x, wx_row) |xv, wv| sum += xv * wv;
                const wh_row = layer.wh.data[j * H .. (j + 1) * H];
                for (prev_h, wh_row) |hv, wv| sum += hv * wv;
                out_h[j] = std.math.tanh(sum);
            }
            @memcpy(prev_h, out_h);
            cur_in = prev_h;
        }
        const top_h = states[(L - 1) * H .. L * H];
        @memcpy(logits, self.out_b.data);
        for (0..V) |o| {
            var sum = logits[o];
            const row = self.out_w.data[o * H .. (o + 1) * H];
            for (top_h, row) |hv, wv| sum += hv * wv;
            logits[o] = sum;
        }
    }

    fn sample(logits: []const f64, temperature: f64, rng: std.Random) u16 {
        if (temperature <= 0.01) {
            var best: usize = 0;
            var best_v: f64 = logits[0];
            for (logits[1..], 1..) |v, i| {
                if (v > best_v) {
                    best_v = v;
                    best = i;
                }
            }
            return @intCast(best);
        }
        var max_v: f64 = logits[0];
        for (logits[1..]) |v| {
            if (v > max_v) max_v = v;
        }
        var sum: f64 = 0.0;
        for (logits) |v| sum += @exp((v - max_v) / temperature);
        var r = rng.float(f64) * sum;
        for (logits, 0..) |v, i| {
            r -= @exp((v - max_v) / temperature);
            if (r <= 0) return @intCast(i);
        }
        return @intCast(logits.len - 1);
    }

    const magic = "GXRMv1\x00\x00";
    const header_len = magic.len + 5 * @sizeOf(u32);

    pub fn save(self: *const RecurrentModel, io: std.Io, path: []const u8) !void {
        var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
        defer file.close(io);
        var buffer: [8192]u8 = undefined;
        var fw = file.writer(io, &buffer);
        try self.saveToWriter(&fw.interface);
        try fw.interface.flush();
    }

    pub fn saveToWriter(self: *const RecurrentModel, writer: *std.Io.Writer) !void {
        var header: [header_len]u8 = undefined;
        @memcpy(header[0..magic.len], magic);
        std.mem.writeInt(u32, header[8..12], @intCast(self.config.vocab_size), .little);
        std.mem.writeInt(u32, header[12..16], @intCast(self.config.embed_dim), .little);
        std.mem.writeInt(u32, header[16..20], @intCast(self.config.hidden_dim), .little);
        std.mem.writeInt(u32, header[20..24], @intCast(self.config.n_layers), .little);
        const step_u32: u32 = std.math.cast(u32, self.step_count) orelse std.math.maxInt(u32);
        std.mem.writeInt(u32, header[24..28], step_u32, .little);
        try writer.writeAll(&header);
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const ps = try self.collectParamsConst(arena_state.allocator());
        for (ps) |p| {
            for (p.data) |v| {
                const bits: u32 = @bitCast(@as(f32, @floatCast(v)));
                try writer.writeInt(u32, bits, .little);
            }
        }
    }

    pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !RecurrentModel {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(512 * 1024 * 1024));
        defer allocator.free(data);
        return loadFromBytes(allocator, data);
    }

    pub fn loadFromBytes(allocator: std.mem.Allocator, data: []const u8) !RecurrentModel {
        if (data.len < header_len) return error.InvalidFile;
        if (!std.mem.eql(u8, data[0..magic.len], magic)) return error.InvalidFile;
        const cfg = Config{
            .vocab_size = std.mem.readInt(u32, data[8..12], .little),
            .embed_dim = std.mem.readInt(u32, data[12..16], .little),
            .hidden_dim = std.mem.readInt(u32, data[16..20], .little),
            .n_layers = std.mem.readInt(u32, data[20..24], .little),
        };
        cfg.validate() catch return error.InvalidFile;
        const floats = payloadFloatCount(cfg) catch return error.InvalidFile;
        const payload_bytes = std.math.mul(usize, floats, @sizeOf(f32)) catch return error.InvalidFile;
        const expected_len = std.math.add(usize, header_len, payload_bytes) catch return error.InvalidFile;
        if (data.len != expected_len) return error.InvalidFile;
        const step_count: usize = std.mem.readInt(u32, data[24..28], .little);
        var prng = std.Random.DefaultPrng.init(0);
        var model = try RecurrentModel.init(allocator, cfg, prng.random());
        errdefer model.deinit();
        model.step_count = step_count;
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const ps = try model.collectParams(arena_state.allocator());
        var offset: usize = header_len;
        for (ps) |p| {
            for (p.data) |*v| {
                if (offset > data.len or data.len - offset < 4) return error.InvalidFile;
                const bits = std.mem.readInt(u32, data[offset..][0..4], .little);
                v.* = @floatCast(@as(f32, @bitCast(bits)));
                offset += 4;
            }
        }
        if (offset != data.len) return error.InvalidFile;
        return model;
    }
};

test "RLM loader rejects truncated files and huge headers" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const cfg = Config{ .vocab_size = 4, .embed_dim = 4, .hidden_dim = 4, .n_layers = 1 };
    var model = try RecurrentModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try model.saveToWriter(&out.writer);
    const bytes = out.written();
    var loaded = try RecurrentModel.loadFromBytes(allocator, bytes);
    defer loaded.deinit();
    try std.testing.expectEqual(model.step_count, loaded.step_count);
    try std.testing.expectError(error.InvalidFile, RecurrentModel.loadFromBytes(allocator, bytes[0 .. bytes.len - 1]));

    const huge = try allocator.dupe(u8, bytes);
    defer allocator.free(huge);
    std.mem.writeInt(u32, huge[8..12], 1_000_000, .little);
    try std.testing.expectError(error.InvalidFile, RecurrentModel.loadFromBytes(allocator, huge));
}

test "RLM config validation and parameter count" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.InvalidConfig, (Config{ .vocab_size = 1 }).validate());
    try std.testing.expectError(error.InvalidConfig, (Config{ .embed_dim = 0 }).validate());
    try std.testing.expectError(error.InvalidConfig, (Config{ .hidden_dim = 0 }).validate());
    try std.testing.expectError(error.InvalidConfig, (Config{ .n_layers = 0 }).validate());

    const cfg = Config{ .vocab_size = 8, .embed_dim = 4, .hidden_dim = 8, .n_layers = 2 };
    var prng = std.Random.DefaultPrng.init(11);
    var model = try RecurrentModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    const expected: usize = 8 * 4 + (8 * 4 + 8 * 8 + 8) + (8 * 8 + 8 * 8 + 8) + 8 * 8 + 8;
    try std.testing.expectEqual(expected, model.parameterCount());
    try std.testing.expectEqual(expected, try payloadFloatCount(cfg));
}

test "RLM train step decreases loss and stays finite" {
    const allocator = std.testing.allocator;
    const cfg = Config{
        .vocab_size = 8,
        .embed_dim = 4,
        .hidden_dim = 8,
        .n_layers = 2,
        .learning_rate = 0.05,
    };
    var prng = std.Random.DefaultPrng.init(23);
    var model = try RecurrentModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    const seq = [_]u16{ 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2 };
    const first = try model.trainStep(allocator, &seq);
    try std.testing.expect(std.math.isFinite(first));
    var last = first;
    for (0..80) |_| last = try model.trainStep(allocator, &seq);
    try std.testing.expect(std.math.isFinite(last));
    try std.testing.expect(last < first);
    try std.testing.expectEqual(@as(usize, 81), model.step_count);
}

test "RLM generate returns prompt prefix and requested length" {
    const allocator = std.testing.allocator;
    const cfg = Config{ .vocab_size = 16, .embed_dim = 4, .hidden_dim = 8, .n_layers = 2 };
    var prng = std.Random.DefaultPrng.init(31);
    var model = try RecurrentModel.init(allocator, cfg, prng.random());
    defer model.deinit();

    const prompt = [_]u16{ 1, 2, 3 };
    var rng_a = std.Random.DefaultPrng.init(99);
    const a = try model.generate(allocator, &prompt, 5, 0.0, rng_a.random());
    defer allocator.free(a);
    try std.testing.expectEqual(prompt.len + 5, a.len);
    try std.testing.expectEqualSlices(u16, &prompt, a[0..prompt.len]);
    for (a) |tok| try std.testing.expect(tok < cfg.vocab_size);

    var rng_b = std.Random.DefaultPrng.init(99);
    const b = try model.generate(allocator, &prompt, 5, 0.0, rng_b.random());
    defer allocator.free(b);
    try std.testing.expectEqualSlices(u16, a, b);

    var rng_c = std.Random.DefaultPrng.init(7);
    const empty_out = try model.generate(allocator, &.{}, 4, 0.0, rng_c.random());
    defer allocator.free(empty_out);
    try std.testing.expectEqual(@as(usize, 4), empty_out.len);
    for (empty_out) |tok| try std.testing.expect(tok < cfg.vocab_size);
}

test "RLM save and load round trip preserves generated tokens" {
    const allocator = std.testing.allocator;
    const cfg = Config{ .vocab_size = 8, .embed_dim = 4, .hidden_dim = 8, .n_layers = 2 };
    var prng = std.Random.DefaultPrng.init(41);
    var model = try RecurrentModel.init(allocator, cfg, prng.random());
    defer model.deinit();
    model.step_count = 12;
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try model.saveToWriter(&out.writer);

    var loaded = try RecurrentModel.loadFromBytes(allocator, out.written());
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 12), loaded.step_count);
    try std.testing.expectEqual(model.parameterCount(), loaded.parameterCount());

    const prompt = [_]u16{ 2, 3, 4 };
    var rng_a = std.Random.DefaultPrng.init(55);
    const got_a = try model.generate(allocator, &prompt, 6, 0.0, rng_a.random());
    defer allocator.free(got_a);
    var rng_b = std.Random.DefaultPrng.init(55);
    const got_b = try loaded.generate(allocator, &prompt, 6, 0.0, rng_b.random());
    defer allocator.free(got_b);
    try std.testing.expectEqualSlices(u16, got_a, got_b);

    var bad: [16]u8 = @splat(0);
    try std.testing.expectError(error.InvalidFile, RecurrentModel.loadFromBytes(allocator, &bad));
}

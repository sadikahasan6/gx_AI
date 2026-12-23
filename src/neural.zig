//! A small feed-forward neural network trained from scratch with backpropagation.
//! No dependencies beyond the Zig standard library.
//!
//! The network can have any number of layers with any sizes, set at runtime.
//!
//! Big picture:
//!   1. The network starts with random "knobs" (weights and biases).
//!   2. It makes a guess (forward).
//!   3. It compares the guess to the right answer and turns each knob
//!      slightly in the direction that would reduce the mistake (trainOne).
//!   4. Repeat many times, and the guesses become accurate.

const std = @import("std");

// A sigmoid squashes any number into the range 0..1.
// Very negative -> close to 0, very positive -> close to 1.
// We use it so a neuron's output looks like a confidence between 0 and 1.
fn sigmoid(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

// A starting weight somewhere between -1 and 1.
// Random starting values are important: if every knob started at the same
// value, all the hidden neurons would learn the exact same thing.
fn randomWeight(rng: std.Random) f64 {
    return (rng.float(f64) - 0.5) * 2.0;
}

// First line of a saved weight file. Bump the version if the format changes.
const file_header = "gx_ai-network-v1";

// One layer of the network: every output neuron is connected to every
// input value. The layer learns one weight per connection and one bias
// per output neuron.
const Layer = struct {
    in_size: usize,
    out_size: usize,
    // weights[o * in_size + i] = how much input i affects output neuron o.
    weights: []f64,
    // biases[o] = starting nudge added before squashing.
    biases: []f64,
    // outputs[o] = last activated value of output neuron o (kept for learning).
    outputs: []f64,
    // deltas[o] = "blame" for output neuron o during the last training step.
    deltas: []f64,
    // weight_grads and bias_grads hold summed changes for one mini-batch.
    weight_grads: []f64,
    bias_grads: []f64,

    fn init(allocator: std.mem.Allocator, in_size: usize, out_size: usize, rng: std.Random) !Layer {
        const weights = try allocator.alloc(f64, out_size * in_size);
        errdefer allocator.free(weights);
        const biases = try allocator.alloc(f64, out_size);
        errdefer allocator.free(biases);
        const outputs = try allocator.alloc(f64, out_size);
        errdefer allocator.free(outputs);
        const deltas = try allocator.alloc(f64, out_size);
        errdefer allocator.free(deltas);
        const weight_grads = try allocator.alloc(f64, out_size * in_size);
        errdefer allocator.free(weight_grads);
        const bias_grads = try allocator.alloc(f64, out_size);
        errdefer allocator.free(bias_grads);

        // Weights first, then biases, so a fixed seed gives the same starting
        // network as the original 2-4-1 example.
        for (weights) |*w| w.* = randomWeight(rng);
        for (biases) |*b| b.* = randomWeight(rng);

        return .{
            .in_size = in_size,
            .out_size = out_size,
            .weights = weights,
            .biases = biases,
            .outputs = outputs,
            .deltas = deltas,
            .weight_grads = weight_grads,
            .bias_grads = bias_grads,
        };
    }

    fn deinit(self: *Layer, allocator: std.mem.Allocator) void {
        allocator.free(self.weights);
        allocator.free(self.biases);
        allocator.free(self.outputs);
        allocator.free(self.deltas);
        allocator.free(self.weight_grads);
        allocator.free(self.bias_grads);
    }

    // Each neuron adds up (input * weight) + bias, then squashes the total.
    fn forward(self: *Layer, input: []const f64) void {
        for (0..self.out_size) |o| {
            var z = self.biases[o];
            const row = self.weights[o * self.in_size .. (o + 1) * self.in_size];
            for (row, input) |w, x| z += w * x;
            self.outputs[o] = sigmoid(z);
        }
    }
};

/// A feed-forward network: input layer -> zero or more hidden layers -> output layer.
/// Layer sizes are given at runtime, for example `&.{ 2, 4, 1 }` for one hidden layer.
pub const Network = struct {
    allocator: std.mem.Allocator,
    layers: []Layer,

    /// Create a network with the given layer sizes.
    /// The first size is the input count and the last size is the output count.
    /// Every size in between adds a hidden layer.
    pub fn init(allocator: std.mem.Allocator, layer_sizes: []const usize, rng: std.Random) !Network {
        if (layer_sizes.len < 2) return error.TooFewLayers;
        for (layer_sizes) |size| {
            if (size == 0) return error.InvalidLayerSize;
        }

        const layers = try allocator.alloc(Layer, layer_sizes.len - 1);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*layer| layer.deinit(allocator);
            allocator.free(layers);
        }

        for (0..layers.len) |l| {
            layers[l] = try Layer.init(allocator, layer_sizes[l], layer_sizes[l + 1], rng);
            built += 1;
        }

        return .{ .allocator = allocator, .layers = layers };
    }

    /// Free every weight, bias, and working buffer owned by the network.
    pub fn deinit(self: *Network) void {
        for (self.layers) |*layer| layer.deinit(self.allocator);
        self.allocator.free(self.layers);
    }

    pub fn inputSize(self: *const Network) usize {
        return self.layers[0].in_size;
    }

    pub fn outputSize(self: *const Network) usize {
        return self.layers[self.layers.len - 1].out_size;
    }

    /// Number of layers, counting the input layer. For 2-4-1 this is 3.
    pub fn layerCount(self: *const Network) usize {
        return self.layers.len + 1;
    }

    /// Size of layer `index`: 0 is the inputs, the last index is the outputs.
    pub fn layerSize(self: *const Network, index: usize) usize {
        if (index == 0) return self.layers[0].in_size;
        return self.layers[index - 1].out_size;
    }

    /// Make a guess. Nothing is changed here except the stored layer outputs.
    /// The returned slice is valid until the next call to `forward`.
    pub fn forward(self: *Network, input: []const f64) ![]const f64 {
        if (input.len != self.inputSize()) return error.InputSizeMismatch;

        var previous = input;
        for (self.layers) |*layer| {
            layer.forward(previous);
            previous = layer.outputs;
        }
        return previous;
    }

    /// Save layer sizes, weights, and biases to a plain text file.
    pub fn save(self: *const Network, io: std.Io, path: []const u8) !void {
        var file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);

        var buffer: [4096]u8 = undefined;
        var file_writer = file.writer(io, &buffer);
        const writer = &file_writer.interface;

        try writer.print("{s}\nlayers {d}", .{ file_header, self.layerCount() });
        for (0..self.layerCount()) |i| {
            try writer.print(" {d}", .{self.layerSize(i)});
        }
        try writer.writeAll("\n");

        for (self.layers, 0..) |layer, index| {
            try writer.print("layer {d}\nweights", .{index});
            for (layer.weights) |w| try writer.print(" {d}", .{w});
            try writer.writeAll("\nbiases");
            for (layer.biases) |b| try writer.print(" {d}", .{b});
            try writer.writeAll("\n");
        }
        try writer.flush();
    }

    /// Load a network from a file written by `save`.
    /// The caller owns the returned network and must call `deinit`.
    pub fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Network {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(data);

        var tokens = std.mem.tokenizeAny(u8, data, " \t\r\n");
        try expectToken(&tokens, file_header);
        try expectToken(&tokens, "layers");

        const size_count = try parseUsize(try nextToken(&tokens));
        if (size_count < 2) return error.InvalidFile;
        const sizes = try allocator.alloc(usize, size_count);
        defer allocator.free(sizes);
        for (sizes) |*size| size.* = try parseUsize(try nextToken(&tokens));

        // Network.init needs a random generator in normal use. Here the saved
        // values overwrite every weight and bias right away.
        var prng = std.Random.DefaultPrng.init(0);
        var net = try Network.init(allocator, sizes, prng.random());
        errdefer net.deinit();

        for (net.layers, 0..) |*layer, index| {
            try expectToken(&tokens, "layer");
            if (try parseUsize(try nextToken(&tokens)) != index) return error.InvalidFile;
            try expectToken(&tokens, "weights");
            for (layer.weights) |*w| w.* = try parseF64(try nextToken(&tokens));
            try expectToken(&tokens, "biases");
            for (layer.biases) |*b| b.* = try parseF64(try nextToken(&tokens));
        }

        if (tokens.next() != null) return error.InvalidFile;
        return net;
    }

    // Guess, measure the mistake, and fill `deltas` for every layer.
    // Returns the squared mistake (mean squared error).
    fn computeDeltas(self: *Network, input: []const f64, target: []const f64) !f64 {
        // Step 1: make a guess using the current knobs.
        _ = try self.forward(input);

        // Step 2: how wrong was the output layer?
        // The extra y*(1-y) part accounts for the squash function.
        const last_index = self.layers.len - 1;
        const last = &self.layers[last_index];
        var loss: f64 = 0.0;
        for (0..last.out_size) |o| {
            const y = last.outputs[o];
            const diff = y - target[o];
            last.deltas[o] = diff * y * (1.0 - y);
            loss += diff * diff;
        }

        // Step 3: pass the blame backward through every hidden layer.
        // Use the OLD weights on purpose: the blame must reflect the guess
        // that was just made, not the knobs after they are changed below.
        var l = last_index;
        while (l > 0) {
            l -= 1;
            const layer = &self.layers[l];
            const next = &self.layers[l + 1];
            for (0..layer.out_size) |h| {
                var upstream: f64 = 0.0;
                for (0..next.out_size) |o| {
                    upstream += next.weights[o * next.in_size + h] * next.deltas[o];
                }
                const y = layer.outputs[h];
                layer.deltas[h] = upstream * y * (1.0 - y);
            }
        }

        return loss / @as(f64, @floatFromInt(last.out_size));
    }

    // Clear the summed gradients before a new mini-batch.
    fn zeroGrads(self: *Network) void {
        for (self.layers) |*layer| {
            @memset(layer.weight_grads, 0.0);
            @memset(layer.bias_grads, 0.0);
        }
    }

    /// One practice round on one example:
    ///   guess -> measure the mistake -> nudge every knob a little.
    /// Returns the squared mistake (mean squared error).
    pub fn trainOne(self: *Network, input: []const f64, target: []const f64, learning_rate: f64) !f64 {
        if (input.len != self.inputSize()) return error.InputSizeMismatch;
        if (target.len != self.outputSize()) return error.TargetSizeMismatch;

        const loss = try self.computeDeltas(input, target);

        // Step 4: nudge every weight and bias. Subtract because a positive
        // blame means the guess was too high, so the cause should shrink.
        // `learning_rate` controls the size of each nudge.
        for (self.layers, 0..) |*layer, index| {
            const layer_input = if (index == 0) input else self.layers[index - 1].outputs;
            for (0..layer.out_size) |o| {
                const delta = layer.deltas[o];
                for (layer_input, 0..) |x, i| {
                    layer.weights[o * layer.in_size + i] -= learning_rate * delta * x;
                }
                layer.biases[o] -= learning_rate * delta;
            }
        }

        return loss;
    }

    /// One step on a mini-batch of examples. Gradients are summed over every
    /// example in the batch, then each weight and bias is changed once.
    /// Returns the average squared mistake for the batch.
    pub fn trainBatch(self: *Network, inputs: []const []const f64, targets: []const []const f64, learning_rate: f64) !f64 {
        if (inputs.len != targets.len) return error.DatasetSizeMismatch;
        if (inputs.len == 0) return error.EmptyDataset;
        for (inputs, targets) |input, target| {
            if (input.len != self.inputSize()) return error.InputSizeMismatch;
            if (target.len != self.outputSize()) return error.TargetSizeMismatch;
        }

        self.zeroGrads();
        var total_loss: f64 = 0.0;

        for (inputs, targets) |input, target| {
            total_loss += try self.computeDeltas(input, target);
            for (self.layers, 0..) |*layer, index| {
                const layer_input = if (index == 0) input else self.layers[index - 1].outputs;
                for (0..layer.out_size) |o| {
                    const delta = layer.deltas[o];
                    layer.bias_grads[o] += delta;
                    for (layer_input, 0..) |x, i| {
                        layer.weight_grads[o * layer.in_size + i] += delta * x;
                    }
                }
            }
        }

        const batch_len = inputs.len;
        const scale = learning_rate / @as(f64, @floatFromInt(batch_len));
        for (self.layers) |*layer| {
            for (layer.weights, layer.weight_grads) |*w, grad| w.* -= scale * grad;
            for (layer.biases, layer.bias_grads) |*b, grad| b.* -= scale * grad;
        }

        return total_loss / @as(f64, @floatFromInt(batch_len));
    }
};

fn nextToken(tokens: anytype) ![]const u8 {
    return tokens.next() orelse error.InvalidFile;
}

fn expectToken(tokens: anytype, expected: []const u8) !void {
    if (!std.mem.eql(u8, try nextToken(tokens), expected)) return error.InvalidFile;
}

fn parseUsize(token: []const u8) !usize {
    return std.fmt.parseInt(usize, token, 10) catch error.InvalidFile;
}

fn parseF64(token: []const u8) !f64 {
    return std.fmt.parseFloat(f64, token) catch error.InvalidFile;
}

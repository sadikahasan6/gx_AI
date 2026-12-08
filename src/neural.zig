//! A tiny neural network trained from scratch with backpropagation.
//! No dependencies beyond the Zig standard library.
//!
//! Big picture:
//!   1. The network starts with random "knobs" (weights).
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

/// Creates a feed-forward network with one hidden layer:
///
///   inputs -> hidden neurons -> output neurons
///
/// `n_input`  = how many numbers go in  (for XOR: 2)
/// `n_hidden` = how many helper neurons (for XOR: 4)
/// `n_output` = how many numbers come out (for XOR: 1)
///
/// All weights live inside this struct, so no memory allocator is needed.
pub fn Network(comptime n_input: usize, comptime n_hidden: usize, comptime n_output: usize) type {
    return struct {
        const Self = @This();

        pub const input_size = n_input;
        pub const hidden_size = n_hidden;
        pub const output_size = n_output;

        // These are the "knobs" the network learns by turning.
        // hidden_w[h][i] = how much input i affects hidden neuron h.
        // output_w[o][h] = how much hidden neuron h affects output o.
        // The *_b values are "biases": a starting nudge added before squashing.
        hidden_w: [n_hidden][n_input]f64 = undefined,
        hidden_b: [n_hidden]f64 = undefined,
        output_w: [n_output][n_hidden]f64 = undefined,
        output_b: [n_output]f64 = undefined,

        /// Set every knob to a small random value. This is the "before learning" state.
        pub fn init(rng: std.Random) Self {
            var net: Self = undefined;

            // Knobs from the inputs into the hidden layer.
            for (0..n_hidden) |h| {
                for (0..n_input) |i| net.hidden_w[h][i] = randomWeight(rng);
                net.hidden_b[h] = randomWeight(rng);
            }

            // Knobs from the hidden layer into the output layer.
            for (0..n_output) |o| {
                for (0..n_hidden) |h| net.output_w[o][h] = randomWeight(rng);
                net.output_b[o] = randomWeight(rng);
            }

            return net;
        }

        /// Make a guess. Nothing is changed here — this is pure "thinking".
        /// We return both layers' values because learning needs to know what
        /// the hidden neurons were doing too.
        pub fn forward(self: *const Self, input: [n_input]f64) ForwardResult {
            var result: ForwardResult = undefined;

            // Hidden layer: each neuron adds up (input * weight) + bias,
            // then squashes the total into 0..1.
            for (0..n_hidden) |h| {
                var z = self.hidden_b[h];
                for (0..n_input) |i| z += self.hidden_w[h][i] * input[i];
                result.hidden[h] = sigmoid(z);
            }

            // Output layer: same idea, but its inputs are the hidden values.
            for (0..n_output) |o| {
                var z = self.output_b[o];
                for (0..n_hidden) |h| z += self.output_w[o][h] * result.hidden[h];
                result.output[o] = sigmoid(z);
            }

            return result;
        }

        /// One practice round on one example:
        ///   guess -> measure the mistake -> nudge every knob a little.
        /// Returns the squared mistake (loss) so the caller can print progress.
        pub fn trainOne(self: *Self, input: [n_input]f64, target: [n_output]f64, learning_rate: f64) f64 {
            // Step 1: make a guess using the current knobs.
            const result = self.forward(input);

            // Step 2: work out how much each output neuron was to blame.
            // If the guess was 0.7 and the answer was 1, this is positive:
            // the output needs to go up. The extra y*(1-y) part accounts for
            // the squash function (near 0 or 1, changes are harder to make).
            var output_delta: [n_output]f64 = undefined;
            for (0..n_output) |o| {
                const y = result.output[o];
                output_delta[o] = (y - target[o]) * y * (1.0 - y);
            }

            // Step 3: figure out how much each hidden neuron contributed to
            // that mistake. We use the OLD output weights on purpose: the
            // blame must reflect the guess we just made, not updated knobs.
            var hidden_delta: [n_hidden]f64 = undefined;
            for (0..n_hidden) |h| {
                var upstream: f64 = 0.0;
                for (0..n_output) |o| upstream += self.output_w[o][h] * output_delta[o];
                const y = result.hidden[h];
                hidden_delta[h] = upstream * y * (1.0 - y);
            }

            // Step 4: nudge the output-layer knobs. We subtract because a
            // positive blame means the guess was too high, so the weight
            // that caused it should shrink. learning_rate controls the size
            // of the nudge (0.5 = halfway toward the ideal change).
            for (0..n_output) |o| {
                for (0..n_hidden) |h| {
                    self.output_w[o][h] -= learning_rate * output_delta[o] * result.hidden[h];
                }
                self.output_b[o] -= learning_rate * output_delta[o];
            }

            // Step 5: nudge the hidden-layer knobs the same way.
            for (0..n_hidden) |h| {
                for (0..n_input) |i| {
                    self.hidden_w[h][i] -= learning_rate * hidden_delta[h] * input[i];
                }
                self.hidden_b[h] -= learning_rate * hidden_delta[h];
            }

            // Step 6: report how wrong the guess was (mean squared error).
            // Squaring makes negative and positive mistakes both count, and
            // punishes big mistakes more than small ones.
            var loss: f64 = 0.0;
            for (0..n_output) |o| {
                const diff = result.output[o] - target[o];
                loss += diff * diff;
            }
            return loss / @as(f64, @floatFromInt(n_output));
        }

        // The values produced by a forward pass. We keep them so trainOne
        // can see what the hidden neurons said when it assigns blame.
        const ForwardResult = struct {
            hidden: [n_hidden]f64,
            output: [n_output]f64,
        };
    };
}

test "network learns XOR" {
    // Same setup as main.zig: a 2-4-1 network trained on the four XOR cases.
    const XorNet = Network(2, 4, 1);
    var prng = std.Random.DefaultPrng.init(42);
    var net = XorNet.init(prng.random());

    const inputs = [4][2]f64{ .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 } };
    const targets = [4][1]f64{.{0}, .{1}, .{1}, .{0}};

    // Practice for 20,000 rounds over all four examples.
    for (0..20_000) |_| {
        for (inputs, targets) |input, target| {
            _ = net.trainOne(input, target, 0.5);
        }
    }

    // Now check: every guess should be within 0.1 of the right answer.
    for (inputs, targets) |input, target| {
        const output = net.forward(input).output[0];
        try std.testing.expect(@abs(output - target[0]) < 0.1);
    }
}

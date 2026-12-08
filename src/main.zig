const std = @import("std");
const gx_ai = @import("gx_ai");

// Build a network with 2 inputs, 4 hidden neurons, and 1 output.
// The intermediate 4 neurons are what let it solve a rule (XOR) that
// a single direct input-to-output connection could not.
const XorNet = gx_ai.Network(2, 4, 1);

pub fn main() !void {
    // The random number generator decides the starting knobs.
    // A fixed seed (42) means every run starts with the same knobs,
    // so the output is reproducible.
    var prng = std.Random.DefaultPrng.init(42);
    var net = XorNet.init(prng.random());

    // The four practice examples. XOR means "output 1 only if the
    // two inputs are different". inputs[k] goes with targets[k].
    const inputs = [4][2]f64{ .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 } };
    const targets = [4][1]f64{ .{0}, .{1}, .{1}, .{0} };

    // An epoch = one full pass over all four examples.
    // 20,000 epochs = 20,000 small rounds of practice.
    const epochs = 20_000;

    // How big each knob adjustment is. Too big -> overshoots; too small -> slow.
    const learning_rate = 0.5;

    std.debug.print("Training a {d}-{d}-{d} network on XOR...\n\n", .{
        XorNet.input_size,
        XorNet.hidden_size,
        XorNet.output_size,
    });

    // ---------------- TRAINING ----------------
    for (0..epochs) |epoch| {
        var total_loss: f64 = 0.0;

        // Practice on each example once. trainOne makes a guess, sees how
        // wrong it was, and nudges the knobs. The returned loss tells us
        // how wrong that guess was.
        for (inputs, targets) |input, target| {
            total_loss += net.trainOne(input, target, learning_rate);
        }

        // Print progress once at the start and every 5,000 epochs.
        // The loss should get smaller over time — that means learning.
        if (epoch == 0 or (epoch + 1) % 5_000 == 0) {
            std.debug.print("epoch {d:>5}  loss {d:.6}\n", .{ epoch + 1, total_loss / inputs.len });
        }
    }

    // ---------------- TESTING ----------------
    // After training, ask the network for its answer on each example.
    // No learning happens here — forward only makes a guess.
    std.debug.print("\nPredictions (input -> output, target):\n", .{});
    for (inputs, targets) |input, target| {
        const prediction = net.forward(input).output[0];
        std.debug.print("  {d:.0}, {d:.0} -> {d:.4}  (want {d:.0})\n", .{
            input[0],
            input[1],
            prediction,
            target[0],
        });
    }
}

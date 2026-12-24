//! Train/run the constant-state recurrent LM (Rule 2 prototype).
//! Usage: gx_ai rlm --corpus text.txt --save model.rlm --steps 500 --prompt "Hello"

const std = @import("std");
const rlm = @import("rlm.zig");
const tokenizer = @import("tokenizer.zig");

pub fn runMain(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var corpus_path: ?[]const u8 = null;
    var save_path: ?[]const u8 = "rlm.model";
    var load_path: ?[]const u8 = null;
    var prompt: []const u8 = "Hello";
    var steps: usize = 300;
    var gen_len: usize = 80;
    var temperature: f64 = 0.8;
    var embed_dim: usize = 64;
    var hidden_dim: usize = 128;
    var layers: usize = 1;
    var lr: f64 = 0.01;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--corpus")) { i += 1; corpus_path = if (i < args.len) args[i] else null; }
        else if (std.mem.eql(u8, a, "--save") or std.mem.eql(u8, a, "--out")) { i += 1; save_path = if (i < args.len) args[i] else null; }
        else if (std.mem.eql(u8, a, "--load")) { i += 1; load_path = if (i < args.len) args[i] else null; }
        else if (std.mem.eql(u8, a, "--prompt")) { i += 1; prompt = if (i < args.len) args[i] else prompt; }
        else if (std.mem.eql(u8, a, "--steps")) { i += 1; steps = if (i < args.len) std.fmt.parseInt(usize, args[i], 10) catch steps else steps; }
        else if (std.mem.eql(u8, a, "--gen")) { i += 1; gen_len = if (i < args.len) std.fmt.parseInt(usize, args[i], 10) catch gen_len else gen_len; }
        else if (std.mem.eql(u8, a, "--temp")) { i += 1; temperature = if (i < args.len) std.fmt.parseFloat(f64, args[i]) catch temperature else temperature; }
        else if (std.mem.eql(u8, a, "--embed")) { i += 1; embed_dim = if (i < args.len) std.fmt.parseInt(usize, args[i], 10) catch embed_dim else embed_dim; }
        else if (std.mem.eql(u8, a, "--hidden")) { i += 1; hidden_dim = if (i < args.len) std.fmt.parseInt(usize, args[i], 10) catch hidden_dim else hidden_dim; }
        else if (std.mem.eql(u8, a, "--layers")) { i += 1; layers = if (i < args.len) std.fmt.parseInt(usize, args[i], 10) catch layers else layers; }
        else if (std.mem.eql(u8, a, "--lr")) { i += 1; lr = if (i < args.len) std.fmt.parseFloat(f64, args[i]) catch lr else lr; }
        else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print(
                \\gx_ai rlm - constant-state recurrent LM (Rule 2 prototype)
                \\
                \\Options:
                \\  --corpus <path>   Text corpus to train on
                \\  --save <path>     Save model (default: rlm.model)
                \\  --load <path>     Load existing model
                \\  --prompt <text>   Prompt for generation
                \\  --steps <n>       Training steps (default: 300)
                \\  --gen <n>         Tokens to generate (default: 80)
                \\  --temp <f>        Temperature (default: 0.8)
                \\  --embed <n>       Embedding dim (default: 64)
                \\  --hidden <n>      Hidden dim (default: 128)
                \\  --layers <n>      Layers (default: 1)
                \\  --lr <f>          Learning rate (default: 0.01)
                \\
            , .{});
            return;
        }
    }

    const corpus = if (corpus_path) |p|
        try std.Io.Dir.cwd().readFileAlloc(io, p, allocator, .limited(32 * 1024 * 1024))
    else
        "Hello world. This is a tiny recurrent model. It keeps constant memory state. ";

    const tokens = try tokenizer.ByteTokenizer.encode(allocator, corpus);
    defer allocator.free(tokens);

    var model = if (load_path) |p| blk: {
        const m = try rlm.RecurrentModel.load(allocator, io, p);
        std.debug.print("Loaded RLM from {s} ({d} params)\n", .{ p, m.parameterCount() });
        break :blk m;
    } else blk: {
        const cfg = rlm.Config{
            .vocab_size = tokenizer.ByteTokenizer.vocab_size,
            .embed_dim = embed_dim,
            .hidden_dim = hidden_dim,
            .n_layers = layers,
            .learning_rate = lr,
        };
        var prng = std.Random.DefaultPrng.init(0xBEEF);
        const m = try rlm.RecurrentModel.init(allocator, cfg, prng.random());
        std.debug.print("Created RLM: {d} params (embed={d} hidden={d} layers={d})\n", .{ m.parameterCount(), embed_dim, hidden_dim, layers });
        break :blk m;
    };
    defer model.deinit();

    if (corpus_path != null or load_path == null) {
        if (tokens.len < 2) return error.CorpusTooSmall;
        const block: usize = 64;
        std.debug.print("Training {d} steps (constant-state RNN, no KV cache)...\n", .{steps});
        var prng = std.Random.DefaultPrng.init(0xC0FFEE);
        const rng = prng.random();
        var loss_avg: f64 = 0.0;
        for (0..steps) |step| {
            const start = rng.intRangeLessThan(usize, 0, tokens.len - 2);
            const end = @min(start + block, tokens.len);
            const loss = try model.trainStep(allocator, tokens[start..end]);
            loss_avg += loss;
            if ((step + 1) % 50 == 0 or step + 1 == steps) {
                std.debug.print("step {d}/{d} loss={d:.4}\n", .{ step + 1, steps, loss_avg / @as(f64, @floatFromInt(@min(step + 1, @as(usize, 50)))) });
                if ((step + 1) % 50 == 0) loss_avg = 0.0;
            }
        }
        if (save_path) |p| {
            try model.save(io, p);
            std.debug.print("Saved RLM to {s}\n", .{p});
        }
    }

    const prompt_tokens = try tokenizer.ByteTokenizer.encode(allocator, prompt);
    defer allocator.free(prompt_tokens);
    var prng2 = std.Random.DefaultPrng.init(42);
    const out = try model.generate(allocator, prompt_tokens, gen_len, temperature, prng2.random());
    defer allocator.free(out);

    // print as bytes
    const stdout_file = std.Io.File.stdout();
    var buf: [4096]u8 = undefined;
    var w = stdout_file.writer(io, &buf);
    try w.interface.writeAll("\nPrompt: ");
    try w.interface.writeAll(prompt);
    try w.interface.writeAll("\n---\n");
    for (out) |t| {
        const b: u8 = @intCast(t % 256);
        try w.interface.writeByte(b);
    }
    try w.interface.writeAll("\n");
    try w.interface.flush();
}

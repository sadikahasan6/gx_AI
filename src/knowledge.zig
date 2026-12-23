//! Local science and general chat helper trained on simple facts we wrote.
//!
//! No hosted API and no pretrained model. The facts below are written by hand.
//! A small bag-of-words model learns which fact answers which question, using
//! plain gradient descent written in Zig.
//!
//! Usage:
//!   zig build ask -- "Why is the sky blue?"
//!   zig build ask -- --train

const std = @import("std");

const Fact = struct {
    q: []const u8,
    a: []const u8,
};

const facts = [_]Fact{
    .{ .q = "Hello", .a = "Hello! I am gx_ai. I can answer simple science questions." },
    .{ .q = "What can you do", .a = "I can answer simple science and general questions from the facts I was trained on." },
    .{ .q = "Why is the sky blue", .a = "Air scatters blue light more than red light, so the sky looks blue." },
    .{ .q = "Why is grass green", .a = "Grass is green because it uses a green substance called chlorophyll to catch light and make food." },
    .{ .q = "What is water made of", .a = "Water is made of hydrogen and oxygen." },
    .{ .q = "At what temperature does water freeze", .a = "Water freezes at zero degrees Celsius." },
    .{ .q = "At what temperature does water boil", .a = "Water boils at one hundred degrees Celsius." },
    .{ .q = "Why does ice float on water", .a = "Ice is less dense than liquid water, so it floats." },
    .{ .q = "What is photosynthesis", .a = "Photosynthesis is how plants use light, water, and air to make food." },
    .{ .q = "Why do we have day and night", .a = "Earth turns on its axis. The side facing the Sun has day, and the other side has night." },
    .{ .q = "What keeps the planets in orbit around the Sun", .a = "Gravity pulls the planets toward the Sun and keeps them in orbit." },
    .{ .q = "Why does the Moon shine", .a = "The Moon shines because its surface reflects light from the Sun." },
    .{ .q = "What is a force", .a = "A force is a push or a pull that can change the motion of an object." },
    .{ .q = "What is energy", .a = "Energy is the ability to do work or cause change." },
    .{ .q = "What is gravity", .a = "Gravity is the force that pulls objects with mass toward each other." },
    .{ .q = "What is the speed of light", .a = "Light moves at about 300,000 kilometers per second in empty space." },
    .{ .q = "Why does metal feel cold", .a = "Metal pulls heat out of your hand fast, so it feels cold." },
    .{ .q = "What is the Sun", .a = "The Sun is the star at the center of our solar system. It gives Earth light and heat." },
    .{ .q = "How many bones does an adult human body have", .a = "An adult human body has 206 bones." },
    .{ .q = "Why do we need to drink water", .a = "Your body needs water to move nutrients, control temperature, and stay alive." },
    .{ .q = "What is an atom", .a = "An atom is a tiny building block of matter. It has a nucleus with protons and neutrons, and electrons around it." },
    .{ .q = "What is electricity", .a = "Electricity is the flow of electric charge, usually electrons through a wire." },
    .{ .q = "Why do we hear thunder after lightning", .a = "Light travels much faster than sound, so you see lightning before you hear thunder." },
    .{ .q = "How do plants make seeds", .a = "Flowers make seeds after pollen moves from one flower to another." },
    .{ .q = "What is a planet", .a = "A planet is a large object that orbits a star and has enough gravity to be round." },
    .{ .q = "Why is the ocean salty", .a = "Rivers carry salt from rocks into the ocean, and water evaporates leaving salt behind." },
    .{ .q = "What is a molecule", .a = "A molecule is two or more atoms joined together." },
    .{ .q = "How do you stay healthy", .a = "Eat good food, drink water, sleep enough, and move your body every day." },
    .{ .q = "What is climate change", .a = "Climate change is the long-term change in Earth's weather, mostly from burning fuel that adds gases to the air." },
    .{ .q = "Why does the Earth have seasons", .a = "Earth is tilted on its axis, so each part gets different amounts of sunlight through the year." },
    .{ .q = "What is a magnet", .a = "A magnet is an object that pulls some metals, like iron, toward it." },
    .{ .q = "Why do stars twinkle", .a = "Moving air in Earth's atmosphere bends starlight, so stars seem to twinkle." },
    .{ .q = "What is sound", .a = "Sound is a wave of pressure that moves through air, water, or solid objects." },
    .{ .q = "What is a computer", .a = "A computer is a machine that stores and works on information by following sets of steps." },
    .{ .q = "Why is the Sun hot", .a = "The Sun is hot because its huge gravity squeezes the gas inside it and starts nuclear fusion." },
    .{ .q = "What is a star", .a = "A star is a huge ball of hot gas that makes its own light." },
    .{ .q = "How old is the Earth", .a = "Earth is about 4.5 billion years old." },
    .{ .q = "What is the largest planet", .a = "Jupiter is the largest planet in our solar system." },
    .{ .q = "What is the smallest planet", .a = "Mercury is the smallest planet in our solar system." },
    .{ .q = "Why does the sea look blue", .a = "Water takes in red light more than blue light, so deep sea water looks blue." },
    .{ .q = "What is wind", .a = "Wind is air that moves from a place with high pressure to a place with low pressure." },
    .{ .q = "How does rain form", .a = "Water vapor rises, cools, and forms drops in clouds. The drops fall as rain." },
    .{ .q = "What is a cloud", .a = "A cloud is many tiny water drops or bits of ice floating in the air." },
    .{ .q = "What is a volcano", .a = "A volcano is an opening in Earth's surface where hot rock and gas can come out." },
    .{ .q = "What is an earthquake", .a = "An earthquake is a sudden shake of the ground caused by movement of rock below Earth." },
    .{ .q = "What is a fossil", .a = "A fossil is the remains or mark of an old living thing kept in rock." },
    .{ .q = "How do you stay safe in the sun", .a = "Wear a hat, stay in shade, and drink water so you do not get too hot." },
    .{ .q = "What is the water cycle", .a = "Water moves from the sea to the air, forms clouds, falls as rain, and flows back to the sea." },
    .{ .q = "How do you save energy", .a = "Turn off lights and devices when you do not use them." },
    .{ .q = "What is a balanced diet", .a = "A balanced diet has fruits, vegetables, grains, protein, and some fat." },
    .{ .q = "How much water should I drink", .a = "Drink water when you are thirsty, and drink more when you are hot or active." },
    .{ .q = "What is a chemical reaction", .a = "A chemical reaction is a change where atoms join in new ways to make new substances." },
    .{ .q = "What are the states of matter", .a = "Solid, liquid, and gas are the three common states of matter." },
    .{ .q = "What is a rainbow", .a = "A rainbow forms when sunlight enters water drops and splits into colors." },
    .{ .q = "Why do we dream", .a = "Dreams happen when the brain is active during sleep. The exact reason is not fully known." },
    .{ .q = "What is a computer program", .a = "A computer program is a set of steps that tells a computer what to do." },
    .{ .q = "What does AI mean", .a = "AI means artificial intelligence: computer systems that do tasks that usually need human thinking." },
    .{ .q = "How can I learn faster", .a = "Practice a little each day, test yourself, and sleep well." },
    .{ .q = "What is time", .a = "Time is the order in which events happen." },
    .{ .q = "What is mass", .a = "Mass is the amount of matter in an object." },
    .{ .q = "What is weight", .a = "Weight is the force of gravity on an object." },
    .{ .q = "What is a gas", .a = "A gas is a state of matter with no fixed shape or fixed size." },
};

const feature_count = 512;
const class_count = facts.len;
const train_epochs = 300;
const learning_rate: f64 = 0.2;
const min_confidence: f64 = 0.25;

const Model = struct {
    weights: [class_count][feature_count]f64 = @splat(@splat(0.0)),
    bias: [class_count]f64 = @splat(0.0),

    fn train(self: *Model) void {
        var features: [feature_count]f64 = undefined;
        for (0..train_epochs) |_| {
            for (facts, 0..) |fact, class| {
                featureVector(fact.q, &features);
                const probs = self.softmax(&features);
                for (0..class_count) |c| {
                    const target: f64 = if (c == class) 1.0 else 0.0;
                    const diff = probs[c] - target;
                    self.bias[c] -= learning_rate * diff;
                    for (0..feature_count) |f| {
                        self.weights[c][f] -= learning_rate * diff * features[f];
                    }
                }
            }
        }
    }

    fn predict(self: *const Model, question: []const u8) struct { class: usize, confidence: f64 } {
        var features: [feature_count]f64 = undefined;
        featureVector(question, &features);
        const probs = self.softmax(&features);
        var best: usize = 0;
        for (probs[1..], 1..) |p, i| {
            if (p > probs[best]) best = i;
        }
        return .{ .class = best, .confidence = probs[best] };
    }

    fn softmax(self: *const Model, features: *const [feature_count]f64) [class_count]f64 {
        var logits: [class_count]f64 = undefined;
        var max_logit: f64 = -1e308;
        for (0..class_count) |c| {
            var sum = self.bias[c];
            for (0..feature_count) |f| sum += self.weights[c][f] * features[f];
            logits[c] = sum;
            if (sum > max_logit) max_logit = sum;
        }
        var total: f64 = 0.0;
        for (&logits) |*v| {
            v.* = @exp(v.* - max_logit);
            total += v.*;
        }
        for (&logits) |*v| v.* /= total;
        return logits;
    }
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);

    var show_training = false;
    var question: std.ArrayList(u8) = .empty;
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--train")) {
            show_training = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else {
            if (question.items.len > 0) try question.append(allocator, ' ');
            try question.appendSlice(allocator, arg);
        }
    }

    const model = try allocator.create(Model);
    model.* = .{};
    model.train();

    if (show_training) {
        var correct: usize = 0;
        for (facts) |fact| {
            const result = model.predict(fact.q);
            if (result.class < class_count and std.mem.eql(u8, facts[result.class].q, fact.q)) correct += 1;
        }
        std.debug.print("Trained on {d} hand-written facts. Training accuracy: {d}/{d}.\n", .{ facts.len, correct, facts.len });
    }

    if (question.items.len == 0) {
        if (show_training) return;
        printUsage();
        return error.MissingQuestion;
    }

    const result = model.predict(question.items);
    if (result.confidence < min_confidence or !hasKnownWord(question.items)) {
        std.debug.print("I do not know that yet. I only know simple facts written in my corpus.\n", .{});
        return;
    }
    std.debug.print("{s}\n", .{facts[result.class].a});
}

const stop_words = [_][]const u8{
    "a",    "an",   "and",  "are", "at",   "be",   "can",   "do",    "does", "for",
    "from", "how",  "i",    "in",  "is",   "it",   "of",    "on",    "or",   "that",
    "the",  "this", "to",   "we",  "what", "when", "where", "which", "who",  "why",
    "with", "you",  "your",
};

fn isStopWord(word: []const u8) bool {
    for (stop_words) |sw| {
        if (std.mem.eql(u8, word, sw)) return true;
    }
    return false;
}

/// True when at least one non-stop word in `text` appears in a fact question.
fn hasKnownWord(text: []const u8) bool {
    var q_store: [256]u8 = undefined;
    var q_words: [64][]const u8 = undefined;
    const q_count = extractWords(text, &q_store, &q_words);
    for (facts) |fact| {
        var f_store: [256]u8 = undefined;
        var f_words: [64][]const u8 = undefined;
        const f_count = extractWords(fact.q, &f_store, &f_words);
        for (q_words[0..q_count]) |qw| {
            for (f_words[0..f_count]) |fw| {
                if (std.mem.eql(u8, qw, fw)) return true;
            }
        }
    }
    return false;
}

fn extractWords(text: []const u8, store: *[256]u8, out: *[64][]const u8) usize {
    var count: usize = 0;
    var used: usize = 0;
    var word_start: usize = 0;
    var in_word = false;
    for (text) |ch| {
        const is_word = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9');
        if (is_word) {
            if (!in_word and count < out.len and used < store.len) {
                word_start = used;
                in_word = true;
            }
            if (in_word and used < store.len) {
                store[used] = std.ascii.toLower(ch);
                used += 1;
            }
        } else if (in_word) {
            in_word = false;
            const word = store[word_start..used];
            if (!isStopWord(word)) {
                out[count] = word;
                count += 1;
            } else {
                used = word_start;
            }
        }
    }
    if (in_word and count < out.len) {
        const word = store[word_start..used];
        if (!isStopWord(word)) {
            out[count] = word;
            count += 1;
        }
    }
    return count;
}

fn hashBytes(text: []const u8, seed: u64) usize {
    var h: u64 = 1469598103934665603 ^ seed;
    for (text) |byte| {
        h ^= byte;
        h *%= 1099511628211;
    }
    return @intCast(h % feature_count);
}

/// Turn text into a normalized bag of unigram and bigram hashed features.
fn featureVector(text: []const u8, out: *[feature_count]f64) void {
    @memset(out, 0.0);
    var store: [512]u8 = undefined;
    var word_slices: [64][]const u8 = undefined;
    var word_count: usize = 0;
    var used: usize = 0;
    var in_word = false;
    var word_start: usize = 0;
    for (text) |ch| {
        const is_word = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9');
        if (is_word) {
            if (!in_word and word_count < word_slices.len and used < store.len) {
                word_start = used;
                in_word = true;
            }
            if (in_word and used < store.len) {
                store[used] = std.ascii.toLower(ch);
                used += 1;
            }
        } else if (in_word) {
            in_word = false;
            const word = store[word_start..used];
            if (!isStopWord(word)) {
                word_slices[word_count] = word;
                word_count += 1;
            } else {
                used = word_start;
            }
        }
    }
    if (in_word and word_count < word_slices.len) {
        const word = store[word_start..used];
        if (!isStopWord(word)) {
            word_slices[word_count] = word;
            word_count += 1;
        }
    }

    for (word_slices[0..word_count], 0..) |word, i| {
        out[hashBytes(word, 0)] += 1.0;
        if (i + 1 < word_count) {
            const next = word_slices[i + 1];
            const bi = hashBytes(word, 1) ^ hashBytes(next, 2);
            out[bi % feature_count] += 0.5;
        }
    }

    var norm: f64 = 0.0;
    for (out) |v| norm += v * v;
    if (norm > 0.0) {
        const inv = 1.0 / @sqrt(norm);
        for (out) |*v| v.* *= inv;
    }
}

fn printUsage() void {
    std.debug.print(
        \\Usage:
        \\  zig build ask -- "your question"
        \\  zig build ask -- --train
        \\
    , .{});
}

test "local knowledge model answers its facts" {
    var model = Model{};
    model.train();

    const cases = [_]struct { q: []const u8, want: []const u8 }{
        .{ .q = "Why is the sky blue?", .want = "Air scatters blue light more than red light, so the sky looks blue." },
        .{ .q = "What is the speed of light?", .want = "Light moves at about 300,000 kilometers per second in empty space." },
        .{ .q = "At what temperature does water boil?", .want = "Water boils at one hundred degrees Celsius." },
        .{ .q = "Hello", .want = "Hello! I am gx_ai. I can answer simple science questions." },
    };
    for (cases) |c| {
        const result = model.predict(c.q);
        try std.testing.expect(result.confidence >= min_confidence);
        try std.testing.expectEqualStrings(c.want, facts[result.class].a);
    }

    try std.testing.expect(hasKnownWord("Why is the sky blue?"));
    try std.testing.expect(!hasKnownWord("What is the capital of France?"));
}

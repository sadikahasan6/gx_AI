// Re-export the public API so programs can use `gx_ai.Network`,
// `gx_ai.Trainer`, and `gx_ai.Dataset`.
// Only public declarations in this root file are visible to importers.
pub const Network = @import("neural.zig").Network;
pub const Dataset = @import("trainer.zig").Dataset;
pub const OwnedDataset = @import("trainer.zig").OwnedDataset;
pub const DataFormat = @import("trainer.zig").DataFormat;
pub const Trainer = @import("trainer.zig").Trainer;
pub const ByteTokenizer = @import("tokenizer.zig").ByteTokenizer;
pub const LanguageModel = @import("lm.zig").LanguageModel;
pub const LanguageModelConfig = @import("lm.zig").Config;

// Make `zig build test` run the tests in the implementation files too.
test {
    _ = @import("neural.zig");
    _ = @import("trainer.zig");
    _ = @import("tokenizer.zig");
    _ = @import("lm.zig");
    _ = @import("chat.zig");
    _ = @import("knowledge.zig");
}

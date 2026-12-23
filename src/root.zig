// Re-export the public API so programs can use `gx_ai.Network`,
// `gx_ai.Trainer`, and `gx_ai.Dataset`.
// Only public declarations in this root file are visible to importers.
pub const Network = @import("neural.zig").Network;
pub const Dataset = @import("trainer.zig").Dataset;
pub const OwnedDataset = @import("trainer.zig").OwnedDataset;
pub const Trainer = @import("trainer.zig").Trainer;

// Make `zig build test` run the tests in the implementation files too.
test {
    _ = @import("neural.zig");
    _ = @import("trainer.zig");
}

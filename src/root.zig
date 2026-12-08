const std = @import("std");

// Re-export the network so programs can use `gx_ai.Network(...)`.
// Only public declarations in this root file are visible to importers.
pub const Network = @import("neural.zig").Network;

// Leftover from the original starter project.
pub fn add(a: i32, b: i32) i32 {
    return a + b;
}

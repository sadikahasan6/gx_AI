//! A simple byte tokenizer for English text and other UTF-8 data.
//! Each byte is one token, so the vocabulary is always 256 entries and
//! no training is needed to build it.

const std = @import("std");

pub const ByteTokenizer = struct {
    pub const vocab_size: usize = 256;

    /// Turn text bytes into tokens (0..255). The caller owns the result.
    pub fn encode(allocator: std.mem.Allocator, text: []const u8) ![]u16 {
        const tokens = try allocator.alloc(u16, text.len);
        for (text, 0..) |byte, i| tokens[i] = byte;
        return tokens;
    }

    /// Turn tokens back into bytes. Rejects token ids above 255.
    /// The caller owns the result.
    pub fn decode(allocator: std.mem.Allocator, tokens: []const u16) ![]u8 {
        const bytes = try allocator.alloc(u8, tokens.len);
        errdefer allocator.free(bytes);
        for (tokens, 0..) |token, i| {
            if (token >= vocab_size) return error.InvalidToken;
            bytes[i] = @intCast(token);
        }
        return bytes;
    }
};

test "byte tokenizer round trip" {
    const allocator = std.testing.allocator;
    const text = "Hello, English 123!";
    const tokens = try ByteTokenizer.encode(allocator, text);
    defer allocator.free(tokens);

    const decoded = try ByteTokenizer.decode(allocator, tokens);
    defer allocator.free(decoded);
    try std.testing.expectEqualStrings(text, decoded);

    const bad = [_]u16{ 1, 300 };
    try std.testing.expectError(error.InvalidToken, ByteTokenizer.decode(allocator, &bad));
}

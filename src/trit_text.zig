//! Trit Text (GXTT1): a trinary alternative to UTF-8 for the virtual trinary
//! machine. Each byte of UTF-8 text becomes one 6-trit balanced ternary block.
//! Trit symbols: '+' = +1, '0' = 0, '-' = -1. Digits are written most
//! significant first. Value = byte - 128, so the valid block range is
//! -128..127; other 6-trit values are invalid. The format is a lossless
//! bijection on byte strings: decode(encode(x)) == x for every x.

const std = @import("std");

pub const trits_per_byte: usize = 6;
pub const symbols = "-0+";

pub const DecodeError = error{
    InvalidLength,
    InvalidSymbol,
    OutOfRange,
};

fn tritSymbol(t: i32) u8 {
    return switch (t) {
        -1 => '-',
        0 => '0',
        1 => '+',
        else => unreachable,
    };
}

fn symbolTrit(c: u8) DecodeError!i32 {
    return switch (c) {
        '-' => -1,
        '0' => 0,
        '+' => 1,
        else => error.InvalidSymbol,
    };
}

/// Encode a byte string (for example UTF-8 response text) as trinary text.
/// The output has exactly 6 trits per input byte.
pub fn encode(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    const out = try allocator.alloc(u8, text.len * trits_per_byte);
    for (text, 0..) |byte, bi| {
        var v: i32 = @as(i32, byte) - 128;
        var digits: [trits_per_byte]i32 = undefined;
        for (0..trits_per_byte) |di| {
            var t: i32 = @rem(v, 3);
            if (t == 2) {
                t = -1;
            } else if (t == -2) {
                t = 1;
            }
            digits[di] = t;
            v = @divExact(v - t, 3);
        }
        for (0..trits_per_byte) |j| {
            out[bi * trits_per_byte + j] = tritSymbol(digits[trits_per_byte - 1 - j]);
        }
    }
    return out;
}

/// Decode trinary text back to the original byte string. Rejects a length
/// that is not a multiple of 6, unknown trit symbols, and blocks outside the
/// byte range.
pub fn decode(allocator: std.mem.Allocator, trits: []const u8) (DecodeError || std.mem.Allocator.Error)![]u8 {
    if (trits.len % trits_per_byte != 0) return error.InvalidLength;
    const out = try allocator.alloc(u8, trits.len / trits_per_byte);
    errdefer allocator.free(out);
    for (0..out.len) |bi| {
        var value: i32 = 0;
        for (0..trits_per_byte) |j| {
            const t = try symbolTrit(trits[bi * trits_per_byte + j]);
            value = value * 3 + t;
        }
        const byte = value + 128;
        if (byte < 0 or byte > 255) return error.OutOfRange;
        out[bi] = @intCast(byte);
    }
    return out;
}

test "trit text round-trips every byte value" {
    const allocator = std.testing.allocator;
    var all: [256]u8 = undefined;
    for (0..256) |i| all[i] = @intCast(i);
    const trits = try encode(allocator, &all);
    defer allocator.free(trits);
    try std.testing.expectEqual(@as(usize, 256 * 6), trits.len);
    const back = try decode(allocator, trits);
    defer allocator.free(back);
    try std.testing.expectEqualSlices(u8, &all, back);
}

test "trit text round-trips UTF-8 and empty text" {
    const allocator = std.testing.allocator;
    const cases = [_][]const u8{
        "",
        "Hello, world!",
        "The sky is blue.\nNew line.",
        "héllo 世界 🌍",
    };
    for (cases) |text| {
        const trits = try encode(allocator, text);
        defer allocator.free(trits);
        try std.testing.expectEqual(text.len * 6, trits.len);
        for (trits) |c| try std.testing.expect(std.mem.indexOfScalar(u8, symbols, c) != null);
        const back = try decode(allocator, trits);
        defer allocator.free(back);
        try std.testing.expectEqualSlices(u8, text, back);
    }
}

test "trit text rejects malformed input" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.InvalidLength, decode(allocator, "00000"));
    try std.testing.expectError(error.InvalidSymbol, decode(allocator, "00000x"));
    // ++++++ = 364, so byte would be 492 (out of range).
    try std.testing.expectError(error.OutOfRange, decode(allocator, "++++++"));
}

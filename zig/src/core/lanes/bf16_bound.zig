//! An exact skip test for a full BF16 top-k: a span whose magnitudes all sit at or below the k-th key cannot enter it.
const std = @import("std");

/// Words one test covers.
pub const span = 128;
const Vec = @Vector(8, u16);

/// True when every word is finite and keys at most `threshold_key` (the k-th key), for a nonnegative k-th value.
pub inline fn below(words: *const [span]u16, threshold_key: u16) bool {
    if (threshold_key < 0x8000) return false;
    const limit = threshold_key - 0x8000;
    if (limit >= 0x7f80) return false;
    var peak: Vec = @splat(0);
    inline for (0..span / 8) |j| {
        const row: Vec = words[j * 8 ..][0..8].*;
        peak = @max(peak, row & @as(Vec, @splat(0x7fff)));
    }
    return @reduce(.Max, peak) <= limit;
}

test "BF16 span bound: no winning or nonfinite word can be skipped" {
    var words: [span]u16 = @splat(0);
    for (0..65536) |i| {
        const word: u16 = @intCast(i);
        words[i % span] = word;
        for ([_]u16{ 0x7fff, 0x8000, 0xbf80, 0xff7f }) |rank| {
            if (below(&words, rank)) {
                try std.testing.expect(word & 0x7f80 != 0x7f80);
                const key = if (word & 0x8000 != 0) 0 -% word else word ^ 0x8000;
                try std.testing.expect(key <= rank);
            }
        }
        words[i % span] = 0;
    }
}

test "BF16 span bound: negative zero ties positive zero and a late nonfinite cannot hide" {
    var words: [span]u16 = @splat(0x8000);
    try std.testing.expect(below(&words, 0x8000));
    for (&words) |*word| {
        word.* = 0xff80;
        try std.testing.expect(!below(&words, 0xff7f));
        word.* = 0x7fc1;
        try std.testing.expect(!below(&words, 0xff7f));
        word.* = 0;
    }
}

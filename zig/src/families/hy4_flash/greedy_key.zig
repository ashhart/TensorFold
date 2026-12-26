//! Hy4's host greedy pick over a row of bf16 logit words, ordered as integers (#11478): no float compare.
const std = @import("std");

/// Integer order key: both zeros 0x8000, a NaN 0 (never wins), every finite key above it.
pub fn argmaxKey(word: u16) u32 {
    if ((word & 0x7fff) > 0x7f80) return 0;
    return if (word & 0x8000 != 0) 0x10000 - @as(u32, word) else @as(u32, word) ^ 0x8000;
}

/// The lowest id of the largest key.
pub fn argmax(l: []const u16) usize {
    var best: usize = 0;
    for (l, 0..) |w, i| if (argmaxKey(w) > argmaxKey(l[best])) {
        best = i;
    };
    return best;
}

test "hy4 host greedy keys bf16 logits as integers: a NaN never wins, zeros tie to the lowest id" {
    try std.testing.expectEqual(@as(usize, 1), argmax(&.{ 0x0000, 0x0001 }));
    try std.testing.expectEqual(@as(usize, 0), argmax(&.{ 0x8000, 0x0000, 0x8001 }));
    try std.testing.expectEqual(@as(usize, 2), argmax(&.{ 0x7fc0, 0x3f80, 0x7f7f, 0x7fc1 }));
    try std.testing.expectEqual(@as(usize, 3), argmax(&.{ 0x807f, 0x807e, 0x8001, 0x8000 }));
    try std.testing.expectEqual(@as(usize, 1), argmax(&.{ 0xff80, 0xff7f, 0x7fc0 }));
}

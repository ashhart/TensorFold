//! flashnext-exl3-tpe tf mode's tp=2 vs tp=1 gate: every bf16 logit bit-equal, not only each row's top-1.
const std = @import("std");

/// How many of `got`'s bf16 values equal `ref`'s bit for bit; the two hold the same rows.
pub fn bitEqual(ref: []const u16, got: []const u16) usize {
    std.debug.assert(ref.len == got.len);
    var n: usize = 0;
    for (ref, got) |u, v| n += @intFromBool(u == v);
    return n;
}

/// The gate: true only when every value of every row is bit-equal.
pub fn exact(ref: []const u16, got: []const u16) bool {
    return ref.len == got.len and bitEqual(ref, got) == ref.len;
}

test "flashnext exl3 tpe gate: one flipped bit off the argmax fails it, though every top-1 still agrees" {
    // two rows of 4 positive bf16 values: for positive bf16, bit order is value order
    const ref = [_]u16{ 0x3f80, 0x4000, 0x3f00, 0x3e80, 0x4040, 0x3f80, 0x3f00, 0x3e00 };
    var got = ref;
    try std.testing.expect(exact(&ref, &got));
    got[3] ^= 1; // row 0's smallest value, one mantissa bit
    try std.testing.expectEqual(ref.len - 1, bitEqual(&ref, &got));
    try std.testing.expect(!exact(&ref, &got));
    for (0..2) |r| {
        const top = std.mem.indexOfMax(u16, ref[r * 4 ..][0..4]);
        try std.testing.expectEqual(top, std.mem.indexOfMax(u16, got[r * 4 ..][0..4]));
    }
    try std.testing.expect(!exact(&ref, got[0..7]));
}

test "flashnext exl3 tpe gate: tf mode fails on the bit-equality count, not only on top-1" {
    const src = @embedFile("flashnext_exl3_tpe_decode_tests.zig");
    try std.testing.expect(std.mem.indexOf(u8, src, "try check.expect(gate.exact(ref, logits), ") != null);
}

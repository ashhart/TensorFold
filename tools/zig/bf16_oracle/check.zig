//! Optional Linux/AArch64 differential check. replay.py stages the validator's helper words beside this file.
const std = @import("std");
const cases = @import("cases");

extern fn rt_nearest(word: u32) u32;

test "linked Rattle instructions match the checked helper and agree with Zig" {
    const expected = @embedFile("nearest.bin");
    const actual: [*]const u8 = @ptrCast(&rt_nearest);
    try std.testing.expectEqualSlices(u8, expected, actual[0..expected.len]);
    try cases.sweep(rt_nearest);
}

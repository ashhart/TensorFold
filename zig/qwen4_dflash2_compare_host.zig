//! Exercise the device probes' output comparisons without loading a backend or compiling shaders.
const std = @import("std");
const metal = @import("tests/contract/metal_qwen4_dflash2.zig");
const cuda = @import("tests/cuda/qwen4_dflash2_rope.zig");
pub const family = struct {
    pub const dflash2_bits = @import("tests/contract/qwen4_dflash2_bits.zig");
};

fn compare(part: ?metal.Part, want: []const u16, got: []const u16) !void {
    const w = std.mem.sliceAsBytes(want);
    const g = std.mem.sliceAsBytes(got);
    if (part) |p| try metal.outputEqual(p, w, g) else try cuda.outputEqual(w, g);
}

fn controls(part: ?metal.Part) !void {
    const want = [_]u16{ 0x7fc1, 0xffc5, 0x3f80, 0x8000, 0x7f80, 0xff80 };
    var got = [_]u16{ 0x7fff, 0x7fc0, 0x3f80, 0x8000, 0x7f80, 0xff80 };
    try compare(part, &want, &got);
    try compare(part, &got, &want);
    got[2] = 0x3f81;
    try std.testing.expectError(error.DFlash2MetalBits, compare(part, &want, &got));
    got[2] = 0x7fc0;
    try std.testing.expectError(error.DFlash2MetalBits, compare(part, &want, &got));
    got[2] = want[2];
    got[0] = want[2];
    try std.testing.expectError(error.DFlash2MetalBits, compare(part, &want, &got));
    try std.testing.expectError(error.DFlash2MetalBits, family.dflash2_bits.exact(
        std.mem.sliceAsBytes(&want),
        std.mem.sliceAsBytes(&[_]u16{ 0x7fc0, 0xffc5, 0x3f80, 0x8000, 0x7f80, 0xff80 }),
    ));
}

test "DFlash2 output compare: Metal norm NaNs, finite ULP and finite/NaN controls" {
    try controls(.norm);
}
test "DFlash2 output compare: Metal rope NaNs, finite ULP and finite/NaN controls" {
    try controls(.rope);
}
test "DFlash2 output compare: Metal conv NaNs, finite ULP and finite/NaN controls" {
    try controls(.conv);
}
test "DFlash2 output compare: Metal attention NaNs, finite ULP and finite/NaN controls" {
    try controls(.attention);
}
test "DFlash2 output compare: CUDA rope NaNs, finite ULP and finite/NaN controls" {
    try controls(null);
}

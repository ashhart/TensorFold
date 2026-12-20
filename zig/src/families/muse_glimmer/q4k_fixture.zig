//! Seeded Q4_K weights and BF16 activations shared by the host oracle tests and the live Metal parity harness.
const std = @import("std");
const q4k = @import("q4k.zig");

/// A finite normal half with a biased exponent in `lo..lo+span` and a random sign and mantissa.
fn smallHalf(r: std.Random, lo: u16, span: u16) u16 {
    const exp: u16 = lo + r.uintLessThan(u16, span);
    return (@as(u16, @intFromBool(r.boolean())) << 15) | (exp << 10) | r.int(u10);
}

/// Every scale, minimum and code byte random; `d` and `dmin` finite halves in roughly [2^-12, 2^-4).
pub fn fillBlocks(r: std.Random, w: []u8) void {
    fillBlocksExp(r, w, 3, 8);
}

/// As `fillBlocks` with the halves' biased exponents in `lo..lo+span`, so a model's weights can stay small.
pub fn fillBlocksExp(r: std.Random, w: []u8, lo: u16, span: u16) void {
    std.debug.assert(w.len % q4k.block_bytes == 0);
    r.bytes(w);
    var at: usize = 0;
    while (at < w.len) : (at += q4k.block_bytes) {
        std.mem.writeInt(u16, w[at..][0..2], smallHalf(r, lo, span), .little);
        std.mem.writeInt(u16, w[at + 2 ..][0..2], smallHalf(r, lo, span) & 0x7FFF, .little);
    }
}

/// Activations as BF16 of uniform values in (-4, 4), with exact zeros and signed zeros mixed in.
pub fn fillActs(r: std.Random, x: []u16) void {
    for (x) |*v| v.* = switch (r.uintLessThan(u8, 16)) {
        0 => 0,
        1 => 0x8000,
        else => q4k.f32ToBf16((r.float(f32) - 0.5) * 8),
    };
}

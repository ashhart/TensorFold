//! Exhaustive host bit-exact tests for branchless FTZ-immune OCP E4M3FN -> FP32 and FP16x2 decode.
const std = @import("std");
const fp8 = @import("core").quant.fp8;
const T = std.testing;

/// Mirrors zig/kernels/hip/quant/e4m3_decode.hpp::e4m3_to_f32_branchless operation for operation.
fn e4m3ToF32Branchless(c: u32) u32 {
    const s: u32 = (c & 0x80) << 24;
    const mag: u32 = c & 0x7f;
    const norm_bits: u32 = (mag + (120 << 3)) << 20;
    const sub_f: f32 = @as(f32, @bitCast(@as(u32, 0x46800000) | mag)) - 16384.0;
    const sub_bits: u32 = @bitCast(sub_f);
    const mag_bits: u32 = if (mag < 8) sub_bits else norm_bits;
    return if (mag == 0x7f) 0x7fc00000 else (s | mag_bits);
}

/// Mirrors zig/kernels/hip/quant/e4m3_decode.hpp::e4m3_to_f16_bits_branchless operation for operation.
fn e4m3ToF16BitsBranchless(c: u32) u16 {
    const s: u32 = (c & 0x80) << 8;
    const mag: u32 = c & 0x7f;
    const norm_bits: u32 = (mag + (8 << 3)) << 7;
    const shift: u6 = @intCast((mag & 7) * 8);
    const sub_hi: u32 = @intCast((@as(u64, 0x232221201e1c1800) >> shift) & 0xff);
    const sub_bits: u32 = sub_hi << 8;
    const mag_bits: u32 = if (mag < 8) sub_bits else norm_bits;
    const bits: u32 = if (mag == 0x7f) 0x7e00 else (s | mag_bits);
    return @intCast(bits);
}

/// Mirrors zig/kernels/hip/quant/e4m3_decode.hpp::e4m3x2_to_f16x2_branchless operation for operation.
fn e4m3x2ToF16x2Branchless(packed_codes: u32) u32 {
    const lo: u32 = e4m3ToF16BitsBranchless(packed_codes & 0xff);
    const hi: u32 = e4m3ToF16BitsBranchless((packed_codes >> 8) & 0xff);
    return lo | (hi << 16);
}

fn isF32Subnormal(bits: u32) bool {
    return (bits & 0x7f800000) == 0 and (bits & 0x007fffff) != 0;
}

fn isF16Subnormal(bits: u16) bool {
    return (bits & 0x7c00) == 0 and (bits & 0x03ff) != 0;
}

test "HIP E4M3 branchless FP32 decode: exhaustive 256-code IEEE-754 bit-exact check against core.quant.fp8" {
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const got_bits = e4m3ToF32Branchless(b);
        const ref = fp8.e4m3(b);
        if (b & 0x7f == 0x7f) {
            try T.expect(std.math.isNan(ref));
            try T.expectEqual(@as(u32, 0x7fc00000), got_bits);
            continue;
        }
        const ref_f32: f32 = @floatCast(ref);
        const want_bits: u32 = @bitCast(ref_f32);
        try T.expectEqual(want_bits, got_bits);
        try T.expect(!isF32Subnormal(got_bits));
    }
    try T.expectEqual(@as(u32, 0x00000000), e4m3ToF32Branchless(0x00));
    try T.expectEqual(@as(u32, 0x80000000), e4m3ToF32Branchless(0x80));
    try T.expectEqual(@as(u32, 0x43e00000), e4m3ToF32Branchless(0x7e));
    try T.expectEqual(@as(u32, 0xc3e00000), e4m3ToF32Branchless(0xfe));
    try T.expectEqual(@as(u32, 0x7fc00000), e4m3ToF32Branchless(0x7f));
    try T.expectEqual(@as(u32, 0x7fc00000), e4m3ToF32Branchless(0xff));
}

test "HIP E4M3 branchless FP32 decode: all 14 subnormals exact and zero intermediate FP32 denormals (FTZ-immune)" {
    const pos_sub_bits = [_]u32{ 0x3b000000, 0x3b800000, 0x3bc00000, 0x3c000000, 0x3c200000, 0x3c400000, 0x3c600000 };
    for (1..8) |m| {
        const b_pos: u8 = @intCast(m);
        const b_neg: u8 = 0x80 | b_pos;
        try T.expectEqual(pos_sub_bits[m - 1], e4m3ToF32Branchless(b_pos));
        try T.expectEqual(pos_sub_bits[m - 1] | 0x80000000, e4m3ToF32Branchless(b_neg));
        const val: f32 = @bitCast(e4m3ToF32Branchless(b_pos));
        try T.expectEqual(@as(f32, @floatFromInt(m)) / 512.0, val);
    }
    for (0..256) |i| {
        const mag: u32 = @intCast(i & 0x7f);
        const biased: u32 = 0x46800000 | mag;
        const sub_bits: u32 = @bitCast(@as(f32, @bitCast(biased)) - 16384.0);
        try T.expect(!isF32Subnormal(biased));
        try T.expect(!isF32Subnormal(sub_bits));
    }
}

test "HIP E4M3 branchless FP16 and packed FP16x2 decode: exhaustive 256-code exact check" {
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const got_f16 = e4m3ToF16BitsBranchless(b);
        try T.expect(!isF16Subnormal(got_f16));
        const ref = fp8.e4m3(b);
        if (b & 0x7f == 0x7f) {
            try T.expectEqual(@as(u16, 0x7e00), got_f16);
        } else {
            const want_f16: u16 = @bitCast(@as(f16, @floatCast(ref)));
            try T.expectEqual(want_f16, got_f16);
        }
        const partner: u8 = @intCast(255 - i);
        const pair: u32 = @as(u32, b) | (@as(u32, partner) << 8);
        const packed_f16 = e4m3x2ToF16x2Branchless(pair);
        try T.expectEqual(got_f16, @as(u16, @truncate(packed_f16)));
        try T.expectEqual(e4m3ToF16BitsBranchless(partner), @as(u16, @truncate(packed_f16 >> 16)));
    }
    try T.expectEqual(@as(u32, 0x80000000), e4m3x2ToF16x2Branchless(0x8000));
    try T.expectEqual(@as(u32, 0x7e007e00), e4m3x2ToF16x2Branchless(0xff7f));
    try T.expectEqual(@as(u32, 0xdf005f00), e4m3x2ToF16x2Branchless(0xfe7e));
}

//! Exhaustive host bit-exact tests for branchless FTZ-immune OCP E4M3FN -> FP32 and FP16x2 decode.
const std = @import("std");
const fp8 = @import("core").quant.fp8;
const T = std.testing;

extern "c" fn tf_e4m3_f32(c: u32) u32;
extern "c" fn tf_e4m3_f16(c: u32) u16;
extern "c" fn tf_e4m3_pair(c: u32) u32;
extern "c" fn tf_e4m3_old_lds(c: u32) u32;

fn isF32Subnormal(bits: u32) bool {
    return (bits & 0x7f800000) == 0 and (bits & 0x007fffff) != 0;
}

fn isF16Subnormal(bits: u16) bool {
    return (bits & 0x7c00) == 0 and (bits & 0x03ff) != 0;
}

test "HIP E4M3 branchless FP32 decode: exhaustive 256-code IEEE-754 bit-exact check against core.quant.fp8" {
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const got_bits = tf_e4m3_f32(b);
        try T.expectEqual(tf_e4m3_old_lds(b), got_bits);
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
    try T.expectEqual(@as(u32, 0x00000000), tf_e4m3_f32(0x00));
    try T.expectEqual(@as(u32, 0x80000000), tf_e4m3_f32(0x80));
    try T.expectEqual(@as(u32, 0x43e00000), tf_e4m3_f32(0x7e));
    try T.expectEqual(@as(u32, 0xc3e00000), tf_e4m3_f32(0xfe));
    try T.expectEqual(@as(u32, 0x7fc00000), tf_e4m3_f32(0x7f));
    try T.expectEqual(@as(u32, 0x7fc00000), tf_e4m3_f32(0xff));
}

test "HIP E4M3 branchless FP32 decode: all 14 subnormals exact and zero intermediate FP32 denormals (FTZ-immune)" {
    const pos_sub_bits = [_]u32{ 0x3b000000, 0x3b800000, 0x3bc00000, 0x3c000000, 0x3c200000, 0x3c400000, 0x3c600000 };
    for (1..8) |m| {
        const b_pos: u8 = @intCast(m);
        const b_neg: u8 = 0x80 | b_pos;
        try T.expectEqual(pos_sub_bits[m - 1], tf_e4m3_f32(b_pos));
        try T.expectEqual(pos_sub_bits[m - 1] | 0x80000000, tf_e4m3_f32(b_neg));
        const val: f32 = @bitCast(tf_e4m3_f32(b_pos));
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
        const got_f16 = tf_e4m3_f16(b);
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
        const packed_f16 = tf_e4m3_pair(pair);
        try T.expectEqual(got_f16, @as(u16, @truncate(packed_f16)));
        try T.expectEqual(tf_e4m3_f16(partner), @as(u16, @truncate(packed_f16 >> 16)));
    }
    try T.expectEqual(@as(u32, 0x80000000), tf_e4m3_pair(0x8000));
    try T.expectEqual(@as(u32, 0x7e007e00), tf_e4m3_pair(0xff7f));
    try T.expectEqual(@as(u32, 0xdf005f00), tf_e4m3_pair(0xfe7e));
}

test "HIP E4M3 actual header: every packed pair equals the old LDS table converted to FP16" {
    for (0..65536) |i| {
        const lo_bits = tf_e4m3_old_lds(@intCast(i & 255));
        const hi_bits = tf_e4m3_old_lds(@intCast(i >> 8));
        const lo: u16 = @bitCast(@as(f16, @floatCast(@as(f32, @bitCast(lo_bits)))));
        const hi: u16 = @bitCast(@as(f16, @floatCast(@as(f32, @bitCast(hi_bits)))));
        try T.expectEqual(@as(u32, lo) | (@as(u32, hi) << 16), tf_e4m3_pair(@intCast(i)));
    }
}

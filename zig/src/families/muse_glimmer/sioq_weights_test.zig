//! Host unit tests for Muse Glimmer 1.5 SiOQ v0.9.8 loader, fail-closed checks, and reference unpackers.
const std = @import("std");
const mg = @import("muse_glimmer");
const sw = mg.sioq_weights;
const fmt = sw.fmt;

test "sioq_weights SplitMix64 sign parity, LUT/scale fail-closed checks, and HSQ4/HI6 unpack" {
    var signs: [128]f32 = undefined;
    sw.genRotSigns(0x123456789ABCDEF0, &signs);
    var s: u64 = 0x123456789ABCDEF0;
    const w0 = sw.splitmix64Next(&s);
    const want0: f32 = if ((w0 & 1) != 0) 1.0 else -1.0;
    try std.testing.expectEqual(want0, signs[0]);
    for (signs) |v| try std.testing.expect(v == 1.0 or v == -1.0);

    // Fail-closed LUT64 check rejects forbidden 0x80 (-128)
    var lut: [64]u8 = @splat(0);
    try std.testing.expect(sw.lut64Valid(&lut));
    lut[63] = 0x80;
    try std.testing.expect(!sw.lut64Valid(&lut));

    // Fail-closed FP16 scale check rejects NaN, Inf, negative; admits +0.0 and finite positive
    const ok_sc = [_]u8{ 0x00, 0x00, 0x00, 0x3C };
    const neg_sc = [_]u8{ 0x00, 0xBC };
    const nan_sc = [_]u8{ 0x01, 0x7E };
    const inf_sc = [_]u8{ 0x00, 0x7C };
    try std.testing.expect(sw.fp16ScalesFiniteNonNeg(&ok_sc));
    try std.testing.expect(!sw.fp16ScalesFiniteNonNeg(&neg_sc));
    try std.testing.expect(!sw.fp16ScalesFiniteNonNeg(&nan_sc));
    try std.testing.expect(!sw.fp16ScalesFiniteNonNeg(&inf_sc));

    // HI6_LUT64 validateQuantDesc fail-closed + unpack round-trip: N=1, K=128, idx=17 -> 42
    var hi_codes: [96]u8 = undefined;
    @memset(hi_codes[0..64], 0x11);
    @memset(hi_codes[64..96], 0x55);
    var hi_scales: [64 + 2]u8 = @splat(0);
    hi_scales[17] = 42;
    hi_scales[64] = 0x00;
    hi_scales[65] = 0x3C;
    var hi_desc = std.mem.zeroes(fmt.TensorDesc);
    hi_desc.tier = @backingInt(fmt.Tier.hi6);
    hi_desc.scale_mode = @backingInt(fmt.ScaleMode.hi6_lut64_g128);
    hi_desc.act_mode = @backingInt(fmt.ActMode.i8_blk128);
    hi_desc.rotation = 1;
    hi_desc.rot_seed_right = 0x1234;
    hi_desc.rows = 1;
    hi_desc.cols = 128;
    const v_hi = try sw.validateQuantDesc(&hi_desc, .{ .data = &hi_codes, .scales = &hi_scales, .aux = null }, 1, 128);
    try std.testing.expectEqual(sw.Kind.hi6_lut64, v_hi.kind);
    try std.testing.expect(v_hi.blk128 and v_hi.use_rot);

    // Reject missing rot_seed_right when rotation=1
    hi_desc.rot_seed_right = 0;
    try std.testing.expectError(error.InvalidSioqRotSeed, sw.validateQuantDesc(&hi_desc, .{ .data = &hi_codes, .scales = &hi_scales, .aux = null }, 1, 128));
    hi_desc.rot_seed_right = 0x1234;
    // Reject wrong shape
    try std.testing.expectError(error.TensorShape, sw.validateQuantDesc(&hi_desc, .{ .data = &hi_codes, .scales = &hi_scales, .aux = null }, 2, 128));
    // Reject 0x80 in LUT64
    hi_scales[5] = 0x80;
    try std.testing.expectError(error.InvalidSioqLut, sw.validateQuantDesc(&hi_desc, .{ .data = &hi_codes, .scales = &hi_scales, .aux = null }, 1, 128));
    hi_scales[5] = 0;
    // Reject NaN FP16 scale
    hi_scales[64] = 0x01;
    hi_scales[65] = 0x7E;
    try std.testing.expectError(error.InvalidSioqScale, sw.validateQuantDesc(&hi_desc, .{ .data = &hi_codes, .scales = &hi_scales, .aux = null }, 1, 128));
    hi_scales[64] = 0x00;
    hi_scales[65] = 0x3C;

    var unpacked_hi: [128]i8 = undefined;
    try sw.unpackHi6Lut64I8(&hi_codes, &hi_scales, 1, 128, &unpacked_hi);
    for (unpacked_hi) |v| try std.testing.expectEqual(@as(i8, 42), v);

    // HSQ4_GAUSS_G16 validateQuantDesc + unpack round-trip: even=0 (-124), odd=15 (+124)
    var hsq_codes: [64]u8 = @splat(0xF0);
    var hsq_scales: [2 + 4]u8 = .{ 0x00, 0x3C, 0xFF, 0xFF, 0xFF, 0xFF };
    var hsq_desc = std.mem.zeroes(fmt.TensorDesc);
    hsq_desc.tier = @backingInt(fmt.Tier.hsq4);
    hsq_desc.scale_mode = @backingInt(fmt.ScaleMode.hsq4_row_u4_g16);
    hsq_desc.act_mode = @backingInt(fmt.ActMode.i8_rot);
    hsq_desc.rotation = 1;
    hsq_desc.rot_seed_right = 0x5678;
    hsq_desc.rows = 1;
    hsq_desc.cols = 128;
    const v_hsq = try sw.validateQuantDesc(&hsq_desc, .{ .data = &hsq_codes, .scales = &hsq_scales, .aux = null }, 1, 128);
    try std.testing.expectEqual(sw.Kind.hsq4_gauss_g16, v_hsq.kind);
    try std.testing.expect(!v_hsq.blk128 and v_hsq.use_rot);

    var unpacked_hsq: [128]i8 = undefined;
    try sw.unpackHsq4G16I8(&hsq_codes, &hsq_scales, 1, 128, &unpacked_hsq);
    for (0..64) |i| {
        try std.testing.expectEqual(@as(i8, -124), unpacked_hsq[2 * i + 0]);
        try std.testing.expectEqual(@as(i8, 124), unpacked_hsq[2 * i + 1]);
    }

    // Scratch budget sanity for Muse-Glimmer-1.5-30B (2048 rows, max_k=19968, logits_rows=128, vocab=202048)
    const sc_bytes = mg.sioq.scratchBytes(2048, 19968, 19968, 128, 202048);
    try std.testing.expect(sc_bytes > 190 * (1 << 20) and sc_bytes < 256 * (1 << 20));
}

//! Unit tests for TFQ5 (`PWV5` v5 + `TFP5` v5) frozen vectors, matvec parity, and corruption rejection.
const std = @import("std");
const tfq5 = @import("tfq5_format.zig");
const vec = @import("tfq5_vectors_test.zig");

test "TFQ5: canonical PWV5 tables build, validate, and match frozen XXH64 hashes" {
    const pw = tfq5.buildCanonicalPwV5();
    const raw = std.mem.asBytes(&pw);
    try std.testing.expectEqual(@as(usize, tfq5.align_16k), raw.len);
    try std.testing.expectEqual(tfq5.canonical_pwv5_xxh64, std.hash.XxHash64.hash(0, raw));
    try std.testing.expectEqual(vec.pwv5_xxh64, std.hash.XxHash64.hash(0, raw));
    try std.testing.expectEqual(tfq5.canonical_payload_xxh64, pw.header.payload_xxh64);
    try std.testing.expectEqual(vec.lut_fp16_xxh64, std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(&pw.lut_fp16)));
    try std.testing.expectEqual(vec.lut_e4m3_xxh64, std.hash.XxHash64.hash(0, &pw.lut_e4m3));

    const info = try tfq5.validatePwV5Tables(raw);
    try std.testing.expectEqual(tfq5.lut_size, info.header.lut_size);
    try std.testing.expectEqual(tfq5.mul_const, info.header.mul_const);
    try std.testing.expectEqual(tfq5.seed_init, info.header.seed_init);
    try std.testing.expectEqual(tfq5.lut_shift, info.header.lut_shift);
    for (0..1024) |i| {
        try std.testing.expectEqual(info.lut_fp16[i], info.lut_fp16[2047 - i] ^ 0x8000);
    }
}

test "TFQ5: bit-exact state extraction and tile decode across all 8 rates (1.5..5.0 bpw)" {
    const pw = tfq5.buildCanonicalPwV5();
    var states: [256]u16 = undefined;
    var tile: [256]u16 = undefined;

    for (vec.rate_vectors) |rv| {
        const rp = try tfq5.rateParams(rv.rate_x2);
        try std.testing.expectEqual(rv.k_even, rp.k_even);
        try std.testing.expectEqual(rv.k_odd, rp.k_odd);
        try std.testing.expectEqual(rv.tile_words, rp.tile_words);

        try tfq5.decodeTileStatesLane(rv.words, rv.rate_x2, &states);
        try std.testing.expectEqualSlices(u16, &rv.first8_states, states[0..8]);
        try std.testing.expectEqualSlices(u16, &rv.last8_states, states[248..256]);

        try tfq5.decodeTileFp16Bits(rv.words, rv.rate_x2, &pw.lut_fp16, &tile);
        const got_hash = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(&tile));
        try std.testing.expectEqual(rv.tile_f16_xxh64, got_hash);

        var sum: f64 = 0.0;
        var l2: f64 = 0.0;
        for (tile) |bits| {
            const v: f64 = @floatCast(@as(f16, @bitCast(bits)));
            sum += v;
            l2 += v * v;
        }
        try std.testing.expectApproxEqAbs(rv.tile_sum_f64, sum, 1e-12);
        try std.testing.expectApproxEqAbs(rv.tile_l2_f64, l2, 1e-12);
    }
}

test "TFQ5: packTileSymbols round-trips exact forward-shift states across all 8 rates" {
    var prng = std.Random.DefaultPrng.init(0x54465135);
    const rng = prng.random();
    var syms: [256]u32 = undefined;
    var words: [40]u32 = undefined;
    var ref_states: [256]u16 = undefined;
    var got_states: [256]u16 = undefined;

    for (3..11) |r_usize| {
        const rate_x2: u32 = @intCast(r_usize);
        const rp = try tfq5.rateParams(rate_x2);
        var st: u32 = tfq5.seed_init;
        for (0..256) |p| {
            const k: u5 = @intCast(if ((p & 1) != 0) rp.k_odd else rp.k_even);
            const mask: u32 = (@as(u32, 1) << k) - 1;
            syms[p] = rng.int(u32) & mask;
            st = ((st << k) | syms[p]) & 0xFFFF;
            ref_states[p] = @intCast(st);
        }
        try tfq5.packTileSymbols(&syms, rate_x2, words[0..rp.tile_words]);
        try tfq5.decodeTileStatesLane(words[0..rp.tile_words], rate_x2, &got_states);
        try std.testing.expectEqualSlices(u16, &ref_states, &got_states);
    }
}

test "TFQ5: full 128x128 block matvec with su/sv matches frozen vector and dense dequantize" {
    const pw = tfq5.buildCanonicalPwV5();
    const got_words_hash = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(&vec.block128_words_u32));
    try std.testing.expectEqual(vec.block128_words_xxh64, got_words_hash);

    var x: [128]f32 = undefined;
    var y_expect: [128]f32 = undefined;
    for (0..128) |i| {
        x[i] = @bitCast(vec.block128_x_bits[i]);
        y_expect[i] = @bitCast(vec.block128_y_bits[i]);
    }
    const scales = [_]u16{vec.block128_scale_u16};

    var y_ref: [128]f64 = undefined;
    try tfq5.matvecRef(
        &vec.block128_words_u32,
        &scales,
        128,
        128,
        vec.block128_rate_x2,
        &pw.lut_fp16,
        &vec.block128_su_u16,
        &vec.block128_sv_u16,
        &x,
        &y_ref,
    );

    var w: [128 * 128]f64 = undefined;
    try tfq5.dequantizeMatrix(
        &vec.block128_words_u32,
        &scales,
        128,
        128,
        vec.block128_rate_x2,
        &pw.lut_fp16,
        &vec.block128_su_u16,
        &vec.block128_sv_u16,
        &w,
    );

    for (0..128) |row| {
        var dot: f64 = 0.0;
        for (0..128) |col| dot += w[row * 128 + col] * @as(f64, x[col]);
        try std.testing.expectApproxEqAbs(dot, y_ref[row], 1e-11);
        try std.testing.expectApproxEqAbs(@as(f64, y_expect[row]), y_ref[row], 1e-5);
    }
}

fn buildSyntheticTfp5(alloc: std.mem.Allocator) ![]u8 {
    const off_meta: u64 = 64;
    const off_scales: u64 = tfq5.align_16k;
    const off_su_sv: u64 = tfq5.align_16k * 2;
    const off_weights: u64 = tfq5.align_16k * 3;
    const word_count: u64 = vec.block128_words_u32.len;
    const total_len: usize = @intCast(off_weights + word_count * 4);
    const buf = try alloc.alloc(u8, total_len);
    @memset(buf, 0);

    const hdr: tfq5.Tfp5Header = .{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = 1,
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = 1,
        .total_weight_words = word_count,
    };
    @memcpy(buf[0..@sizeOf(tfq5.Tfp5Header)], std.mem.asBytes(&hdr));

    var meta: tfq5.Tfp5TensorMeta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
    const tname = "layers.0.mlp.down_proj";
    @memcpy(meta.name[0..tname.len], tname);
    meta.r = 128;
    meta.c = 128;
    meta.orig_r = 128;
    meta.orig_c = 128;
    meta.rate_x2 = vec.block128_rate_x2;
    meta.flags = tfq5.flag_has_su | tfq5.flag_has_sv;
    meta.sc_off = 0;
    meta.su_off = 0;
    meta.sv_off = 128;
    meta.snr_db = 21.5;
    meta.word_off = 0;
    meta.word_count = word_count;
    meta.weight_xxh64 = vec.block128_words_xxh64;
    meta.block_meta_off = 0;
    @memcpy(buf[@intCast(off_meta)..][0..@sizeOf(tfq5.Tfp5TensorMeta)], std.mem.asBytes(&meta));

    const scales = [_]u16{vec.block128_scale_u16};
    @memcpy(buf[@intCast(off_scales)..][0..2], std.mem.sliceAsBytes(&scales));
    @memcpy(buf[@intCast(off_su_sv)..][0..256], std.mem.sliceAsBytes(&vec.block128_su_u16));
    @memcpy(buf[@intCast(off_su_sv + 256)..][0..256], std.mem.sliceAsBytes(&vec.block128_sv_u16));
    @memcpy(buf[@intCast(off_weights)..][0 .. word_count * 4], std.mem.sliceAsBytes(&vec.block128_words_u32));
    return buf;
}

test "TFQ5: PWV5 and TFP5 validators reject corruption, bad rates, bad dims, and bad checksums" {
    var pw = tfq5.buildCanonicalPwV5();
    const pw_raw = std.mem.asBytes(&pw);
    try std.testing.expectError(error.InvalidTfq5Tables, tfq5.validatePwV5Tables(pw_raw[0..100]));

    pw.header.magic = 0xDEADBEEF;
    try std.testing.expectError(error.InvalidTfq5Tables, tfq5.validatePwV5Tables(pw_raw));
    pw = tfq5.buildCanonicalPwV5();

    pw.lut_fp16[0] ^= 0x0001;
    try std.testing.expectError(error.Tfq5ChecksumMismatch, tfq5.validatePwV5Tables(pw_raw));
    pw = tfq5.buildCanonicalPwV5();

    pw.lut_fp16[0] = 0x7e00;
    pw.header.payload_xxh64 = std.hash.XxHash64.hash(0, pw_raw[tfq5.lut_fp16_offset..][0..tfq5.payload_bytes]);
    try std.testing.expectError(error.InvalidTfq5Tables, tfq5.validatePwV5Tables(pw_raw));

    const alloc = std.testing.allocator;
    const base = try buildSyntheticTfp5(alloc);
    defer alloc.free(base);

    const shard = try tfq5.validateTfp5Shard(base);
    const found = shard.find("layers.0.mlp.down_proj") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 6), found.rate_x2);
    try std.testing.expect(shard.tensorSu(found) != null);
    try std.testing.expect(shard.tensorSv(found) != null);

    const bad = try alloc.dupe(u8, base);
    defer alloc.free(bad);

    bad[0] ^= 1;
    try std.testing.expectError(error.InvalidTfq5Shard, tfq5.validateTfp5Shard(bad));
    @memcpy(bad, base);

    const meta_ptr: *align(1) tfq5.Tfp5TensorMeta = @ptrCast(bad[64..][0..@sizeOf(tfq5.Tfp5TensorMeta)]);
    meta_ptr.rate_x2 = 2;
    try std.testing.expectError(error.InvalidTfq5Rate, tfq5.validateTfp5Shard(bad));
    meta_ptr.rate_x2 = 11;
    try std.testing.expectError(error.InvalidTfq5Rate, tfq5.validateTfp5Shard(bad));
    meta_ptr.rate_x2 = 6;

    meta_ptr.r = 100;
    try std.testing.expectError(error.InvalidTfq5Geometry, tfq5.validateTfp5Shard(bad));
    meta_ptr.r = 128;

    meta_ptr.su_off = tfq5.no_vec;
    try std.testing.expectError(error.InvalidTfq5Shard, tfq5.validateTfp5Shard(bad));
    meta_ptr.su_off = 0;

    bad[tfq5.align_16k * 3] ^= 0x80;
    try std.testing.expectError(error.Tfq5ChecksumMismatch, tfq5.validateTfp5Shard(bad));
}

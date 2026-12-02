// Native TensorFold TFQ5 (PWV5 v5 + TFP5 v5, 1.5..5.0 bpw Weyl-Golden-Angle Gaussian Trellis)
// binary parser, XXH64 integrity verifier, CPU reference codec, and Vulkan GPU loader.
// Supports both 3-projection gated MoE (e{eee}.{gate,up,down}) and 2-projection Ergo MoE
// (has_gate=false, e{eee}.{up,down} in moe_L{ll}.tffp5), plus uniform & per-128-row-block
// mixed rates (FLAG_PER_ROWBLK_RATE).
const std = @import("std");
pub const page_size = @import("tfq5_format.zig").page_size;
pub const magic_pwv5 = @import("tfq5_format.zig").magic_pwv5;
pub const magic_tfp5 = @import("tfq5_format.zig").magic_tfp5;
pub const format_version = @import("tfq5_format.zig").format_version;
pub const lut_size = @import("tfq5_format.zig").lut_size;
pub const lut_shift = @import("tfq5_format.zig").lut_shift;
pub const mul_const = @import("tfq5_format.zig").mul_const;
pub const seed_init = @import("tfq5_format.zig").seed_init;
pub const flag_has_su = @import("tfq5_format.zig").flag_has_su;
pub const flag_has_sv = @import("tfq5_format.zig").flag_has_sv;
pub const flag_per_rowblk_rate = @import("tfq5_format.zig").flag_per_rowblk_rate;
pub const no_vec = @import("tfq5_format.zig").no_vec;
pub const expert_flag_has_gate = @import("tfq5_format.zig").expert_flag_has_gate;
pub const canonical_pwv5_xxh64 = @import("tfq5_format.zig").canonical_pwv5_xxh64;
pub const canonical_payload_xxh64 = @import("tfq5_format.zig").canonical_payload_xxh64;
pub const Error = @import("tfq5_format.zig").Error;
pub const PwV5Tables = @import("tfq5_format.zig").PwV5Tables;
pub const Tfp5Header = @import("tfq5_format.zig").Tfp5Header;
pub const Tfp5TensorMeta = @import("tfq5_format.zig").Tfp5TensorMeta;
pub const Tfq5ExpertMeta = @import("tfq5_format.zig").Tfq5ExpertMeta;
pub const Xxh64State = @import("tfq5_format.zig").Xxh64State;
pub const xxh64Seed = @import("tfq5_format.zig").xxh64Seed;
pub const xxh64 = @import("tfq5_format.zig").xxh64;
pub const alignUp8 = @import("tfq5_format.zig").alignUp8;
pub const alignUp16K = @import("tfq5_format.zig").alignUp16K;
pub const validRateX2 = @import("tfq5_format.zig").validRateX2;
pub const rateKEven = @import("tfq5_format.zig").rateKEven;
pub const rateKOdd = @import("tfq5_format.zig").rateKOdd;
pub const tileU32Words = @import("tfq5_format.zig").tileU32Words;
pub const block128U32Words = @import("tfq5_format.zig").block128U32Words;
pub const tensorU32Words = @import("tfq5_format.zig").tensorU32Words;
pub const rowblkMetaPadBytes = @import("tfq5_format.zig").rowblkMetaPadBytes;
pub const rowblkMetaBytes = @import("tfq5_format.zig").rowblkMetaBytes;
pub const writeRowblkMeta = @import("tfq5_format.zig").writeRowblkMeta;
pub const validateRowblkMeta = @import("tfq5_format.zig").validateRowblkMeta;
pub const canonical_lut_fp16 = @import("tfq5_lut.zig").canonical_lut_fp16;
pub const canonical_lut_e4m3 = @import("tfq5_lut.zig").canonical_lut_e4m3;
pub const buildCanonicalPwV5 = @import("tfq5_lut.zig").buildCanonicalPwV5;
pub const parsePwV5Bytes = @import("tfq5_lut.zig").parsePwV5Bytes;
pub const ParsedTfp5Shard = @import("tfq5_shard.zig").ParsedTfp5Shard;
pub const parseTfp5Bytes = @import("tfq5_shard.zig").parseTfp5Bytes;
pub const writeTfp5ShardBytes = @import("tfq5_shard.zig").writeTfp5ShardBytes;
pub const ParsedMoeMetaLayout = @import("tfq5_shard.zig").ParsedMoeMetaLayout;
pub const parseMoeShardMetas = @import("tfq5_shard.zig").parseMoeShardMetas;
pub const f16BitsToF32 = @import("tfq5_ref.zig").f16BitsToF32;
pub const f32ToF16Bits = @import("tfq5_ref.zig").f32ToF16Bits;
pub const TilePlacement = @import("tfq5_ref.zig").TilePlacement;
pub const placement = @import("tfq5_ref.zig").placement;
pub const packTileSymbols = @import("tfq5_ref.zig").packTileSymbols;
pub const decodeTileStatesLaneExact = @import("tfq5_ref.zig").decodeTileStatesLaneExact;
pub const decodeTileFp16Bits = @import("tfq5_ref.zig").decodeTileFp16Bits;
pub const decodeTileFp16 = @import("tfq5_ref.zig").decodeTileFp16;
pub const fwht128Vec = @import("tfq5_ref.zig").fwht128Vec;
pub const fwht128_2d = @import("tfq5_ref.zig").fwht128_2d;
pub const dequantizeMatrixMixed = @import("tfq5_ref.zig").dequantizeMatrixMixed;
pub const dequantizeMatrix = @import("tfq5_ref.zig").dequantizeMatrix;
pub const matvecRef = @import("tfq5_ref.zig").matvecRef;
pub const Tfq5Tables = @import("tfq5_gpu.zig").Tfq5Tables;
pub const Tfq5Matrix = @import("tfq5_gpu.zig").Tfq5Matrix;
pub const Tfq5MoeLayer = @import("tfq5_gpu.zig").Tfq5MoeLayer;
pub const parseMoeShardLayerIdx = @import("tfq5_gpu.zig").parseMoeShardLayerIdx;
pub const canonicalModule = @import("tfq5_gpu.zig").canonicalModule;
pub const listTffp5Files = @import("tfq5_gpu.zig").listTffp5Files;
pub const hasTfq5Files = @import("tfq5_gpu.zig").hasTfq5Files;
pub const Store = @import("tfq5_gpu.zig").Store;

// ============================================================================
// Unit Tests
// ============================================================================
test "tfq5 canonical PWV5 tables XXH64 checksums, antisymmetry, and validation" {
    const tbl = buildCanonicalPwV5();
    try std.testing.expectEqual(canonical_payload_xxh64, tbl.payload_xxh64);
    try std.testing.expectEqual(@as(u64, 0xd4cd964a0c5fe993), xxh64(std.mem.sliceAsBytes(&tbl.lut_fp16)));
    try std.testing.expectEqual(@as(u64, 0xf85817b591d59aa9), xxh64(&tbl.lut_e4m3));

    const raw = std.mem.asBytes(&tbl);
    try std.testing.expectEqual(@as(usize, 16384), raw.len);
    try std.testing.expectEqual(canonical_pwv5_xxh64, xxh64(raw));

    // Verify exact antisymmetry and unit RMS of canonical normal bin-means LUT
    var sum_sq: f64 = 0.0;
    for (0..1024) |i| {
        try std.testing.expectEqual(tbl.lut_fp16[i], tbl.lut_fp16[2047 - i] ^ 0x8000);
        const v: f64 = @floatCast(f16BitsToF32(tbl.lut_fp16[i]));
        sum_sq += 2.0 * v * v;
    }
    const rms = @sqrt(sum_sq / 2048.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), rms, 1e-4);

    // Round-trip parse & bad-checksum rejection
    const parsed = try parsePwV5Bytes(raw);
    try std.testing.expectEqual(canonical_payload_xxh64, parsed.payload_xxh64);

    var corrupted: [16384]u8 = undefined;
    @memcpy(&corrupted, raw);
    corrupted[100] ^= 0x01;
    try std.testing.expectError(error.Tfq5BadChecksum, parsePwV5Bytes(&corrupted));
}

test "tfq5 golden tile decode matches reference vectors bit-exact for r2=3 and r2=6" {
    // Golden rate_x2 = 3 (1.5 bpw) vector from canonical TFQ5 reference
    const w_r3 = [_]u32{
        0x8d11a787, 0x4f15643e, 0x4ab11354, 0x10b9aa7e, 0xf6e7e079, 0xcbb69a61,
        0x7858baad, 0xbe11defc, 0x2d4de36d, 0x8ae8ca7e, 0x4244c83f, 0x0daa3ae6,
    };
    const st_r3 = decodeTileStatesLaneExact(&w_r3, 3);
    try std.testing.expectEqualSlices(u32, &.{ 46261, 53972, 42408, 38563, 11590, 46362, 27188, 43217 }, st_r3[0..8]);
    try std.testing.expectEqualSlices(u32, &.{ 46407, 54557, 43578, 43243, 20951, 18268, 36537, 15078 }, st_r3[248..256]);
    const tile_r3 = decodeTileFp16Bits(&w_r3, 3, &canonical_lut_fp16);
    try std.testing.expectEqual(@as(u64, 0x53965213d895f9af), xxh64(std.mem.sliceAsBytes(&tile_r3)));

    // Golden rate_x2 = 6 (3.0 bpw) vector from canonical TFQ5 reference
    const w_r6 = [_]u32{
        0x540d785a, 0xb12ff9e8, 0x45702be0, 0x20e46193, 0x056f6143, 0xff55802c,
        0x0f555f28, 0x2d5ab7ce, 0x4e0f69a3, 0x52b4af46, 0x59cdf972, 0xa13b1877,
        0x9587d9ad, 0x11e831ad, 0x7675b074, 0x9233f6b0, 0x8a312f0b, 0xdd62e348,
        0x0c9b0567, 0xfa9c1268, 0x600dd0cd, 0xf35bef9e, 0xd9b44212, 0x81489677,
    };
    const st_r6 = decodeTileStatesLaneExact(&w_r6, 6);
    try std.testing.expectEqualSlices(u32, &.{ 53970, 38549, 46248, 42304, 10758, 20533, 33199, 3448 }, st_r6[0..8]);
    try std.testing.expectEqualSlices(u32, &.{ 37898, 41042, 657, 5257, 42059, 8793, 4814, 38519 }, st_r6[248..256]);
    const tile_r6 = decodeTileFp16Bits(&w_r6, 6, &canonical_lut_fp16);
    try std.testing.expectEqual(@as(u64, 0x4677f4193a41968e), xxh64(std.mem.sliceAsBytes(&tile_r6)));

    // Verify forward shift-register identity vs lane extractor across ALL 8 rates (3..10)
    var prng = std.Random.DefaultPrng.init(0x54465135);
    const rng = prng.random();
    var r2: u32 = 3;
    while (r2 <= 10) : (r2 += 1) {
        const ke = rateKEven(r2);
        const ko = rateKOdd(r2);
        var syms: [256]u32 = undefined;
        var st_seq: [256]u32 = undefined;
        var st: u32 = seed_init;
        for (0..256) |p| {
            const k: u32 = if ((p & 1) != 0) ko else ke;
            const sym = rng.uintLessThan(u32, @as(u32, 1) << @intCast(k));
            syms[p] = sym;
            st = ((st << @intCast(k)) | sym) & 0xFFFF;
            st_seq[p] = st;
        }
        var words: [40]u32 = @splat(0);
        packTileSymbols(&syms, r2, words[0..tileU32Words(r2)]);
        const st_lane = decodeTileStatesLaneExact(words[0..tileU32Words(r2)], r2);
        try std.testing.expectEqualSlices(u32, &st_seq, &st_lane);
    }
}

test "tfq5 TFP5 shard round-trip, FLAG_PER_ROWBLK_RATE ABI, and matvec parity" {
    const a = std.testing.allocator;

    // 1. Validate locked FLAG_PER_ROWBLK_RATE binary ABI (nbr=3 requires 5 zero pad bytes)
    const rates = [_]u8{ 4, 6, 8 }; // 2.0, 3.0, 4.0 bpw
    const nbc: u32 = 2;
    const bm_size: usize = @intCast(rowblkMetaBytes(3));
    try std.testing.expectEqual(@as(usize, 8 + 4 * 8), bm_size);
    const bm = try a.alloc(u8, bm_size);
    defer a.free(bm);
    const total_mixed_words = try writeRowblkMeta(&rates, nbc, bm);
    try std.testing.expectEqual(@as(u64, 2 * 256 * (4 + 6 + 8)), total_mixed_words);

    var out_r: [3]u8 = undefined;
    var out_o: [4]u64 = undefined;
    try validateRowblkMeta(bm, 3, nbc, total_mixed_words, &out_r, &out_o);
    try std.testing.expectEqualSlices(u8, &rates, &out_r);
    try std.testing.expectEqualSlices(u64, &.{ 0, 2048, 5120, 9216 }, &out_o);

    // Non-zero pad byte must fail strict validation
    bm[4] = 0xFF;
    try std.testing.expectError(error.Tfq5BadRowblkMeta, validateRowblkMeta(bm, 3, nbc, total_mixed_words, null, null));
    bm[4] = 0;

    // Out-of-range rate must fail strict validation
    bm[1] = 11;
    try std.testing.expectError(error.Tfq5BadRate, validateRowblkMeta(bm, 3, nbc, total_mixed_words, null, null));
    bm[1] = 6;

    // 2. Round-trip TFP5 v5 shard containing 1 uniform tensor (with su+sv) + 1 mixed-rowblk tensor
    const uni_words: usize = @intCast(tensorU32Words(128, 128, 6));
    const mix_words: usize = @intCast(total_mixed_words);
    const all_words = try a.alloc(u32, uni_words + mix_words);
    defer a.free(all_words);
    for (all_words, 0..) |*w, i| w.* = @truncate(0x9E3779B9 ^ (i *% 2654435761));

    const all_scales = try a.alloc(u16, 1 + 3 * 2);
    defer a.free(all_scales);
    for (all_scales) |*s| s.* = f32ToF16Bits(0.05);

    const su_sv = try a.alloc(u16, 256);
    defer a.free(su_sv);
    for (0..128) |i| {
        su_sv[i] = f32ToF16Bits(0.8 + 0.003 * @as(f32, @floatFromInt(i)));
        su_sv[128 + i] = f32ToF16Bits(1.1 - 0.002 * @as(f32, @floatFromInt(i)));
    }

    var m0 = Tfp5TensorMeta{
        .R = 128,
        .C = 128,
        .orig_R = 128,
        .orig_C = 128,
        .rate_x2 = 6,
        .flags = flag_has_su | flag_has_sv,
        .sc_off = 0,
        .su_off = 0,
        .sv_off = 128,
        .snr_db = 21.0,
        .word_off = 0,
        .word_count = uni_words,
    };
    try m0.setName("layers.0.attention.wo");

    var m1 = Tfp5TensorMeta{
        .R = 384,
        .C = 256,
        .orig_R = 380,
        .orig_C = 250,
        .rate_x2 = 0,
        .flags = flag_per_rowblk_rate,
        .sc_off = 1,
        .su_off = no_vec,
        .sv_off = no_vec,
        .snr_db = 20.5,
        .word_off = uni_words,
        .word_count = mix_words,
    };
    try m1.setName("layers.0.feed_forward.up_proj");

    const shard_bytes = try writeTfp5ShardBytes(a, &.{ m0, m1 }, all_scales, su_sv, all_words, bm, &.{ std.math.maxInt(u64), 0 });
    defer a.free(shard_bytes);
    try std.testing.expectEqual(@as(usize, 0), shard_bytes.len % page_size);

    const parsed = try parseTfp5Bytes(shard_bytes, true);
    try std.testing.expectEqual(@as(u32, 2), parsed.hdr.num_tensors);
    try std.testing.expectEqualStrings("layers.0.attention.wo", parsed.metas[0].nameSlice());
    try std.testing.expectEqualStrings("layers.0.feed_forward.up_proj", parsed.metas[1].nameSlice());

    // Verify XXH64 catches single-bit corruption in weights
    shard_bytes[@intCast(parsed.hdr.off_weights)] ^= 0x80;
    try std.testing.expectError(error.Tfq5BadChecksum, parseTfp5Bytes(shard_bytes, true));
    shard_bytes[@intCast(parsed.hdr.off_weights)] ^= 0x80;

    // Verify dequantizeMatrix @ x == matvecRef (proving FWHT-128 duality!)
    const W = try dequantizeMatrix(a, all_words[0..uni_words], all_scales[0..1], 128, 128, 6, &canonical_lut_fp16, su_sv[0..128], su_sv[128..256]);
    defer a.free(W);
    var x: [128]f32 = undefined;
    for (0..128) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13);
    var y_mv: [128]f32 = undefined;
    try matvecRef(all_words[0..uni_words], all_scales[0..1], 128, 128, 6, &canonical_lut_fp16, su_sv[0..128], su_sv[128..256], &x, &y_mv);
    for (0..128) |r| {
        var ref_dot: f64 = 0.0;
        for (0..128) |c| ref_dot += @as(f64, W[r * 128 + c]) * @as(f64, x[c]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_dot)), y_mv[r], 1e-4);
    }
}

test "tfq5 2-projection Ergo MoE and 3-projection gated MoE metadata layout" {
    const a = std.testing.allocator;

    // Filename parser checks
    try std.testing.expectEqual(@as(?u32, 1), parseMoeShardLayerIdx("moe_L01.tffp5"));
    try std.testing.expectEqual(@as(?u32, 63), parseMoeShardLayerIdx("moe_L63.tffp5"));
    try std.testing.expectEqual(@as(?u32, null), parseMoeShardLayerIdx("dense_00.tffp5"));

    // Build synthetic 2-projection Ergo MoE shard: E=2, H=256, I=128 (e000.up, e000.down, e001.up, e001.down)
    const H: u32 = 256;
    const I: u32 = 128;
    const r2: u32 = 6;
    const proj_words: u64 = tensorU32Words(I, H, r2); // same word count for [128,256] and [256,128]
    const total_w: usize = @intCast(proj_words * 4);
    const words = try a.alloc(u32, total_w);
    defer a.free(words);
    @memset(words, 0x13579BDF);

    const scales = try a.alloc(u16, 4 * 2);
    defer a.free(scales);
    @memset(scales, f32ToF16Bits(0.1));

    // Each projection has su (C) and sv (R): total (256+128)*4 = 1536 halfs
    const susv = try a.alloc(u16, 1536);
    defer a.free(susv);
    @memset(susv, f32ToF16Bits(1.0));

    var metas: [4]Tfp5TensorMeta = undefined;
    const names = [_][]const u8{ "e000.up", "e000.down", "e001.up", "e001.down" };
    var w_cur: u64 = 0;
    var sc_cur: u32 = 0;
    var sv_cur: u32 = 0;
    for (0..4) |i| {
        const is_down = (i & 1) == 1;
        const R = if (is_down) H else I;
        const C = if (is_down) I else H;
        metas[i] = .{
            .R = R,
            .C = C,
            .orig_R = R,
            .orig_C = C,
            .rate_x2 = r2,
            .flags = flag_has_su | flag_has_sv,
            .sc_off = sc_cur,
            .su_off = sv_cur,
            .sv_off = sv_cur + C,
            .word_off = w_cur,
            .word_count = proj_words,
        };
        try metas[i].setName(names[i]);
        w_cur += proj_words;
        sc_cur += (R / 128) * (C / 128);
        sv_cur += C + R;
    }

    const bytes = try writeTfp5ShardBytes(a, &metas, scales, susv, words, &.{}, &.{});
    defer a.free(bytes);

    const parsed = try parseTfp5Bytes(bytes, true);
    const moe = try parseMoeShardMetas(a, parsed);
    defer a.free(moe.metas);

    try std.testing.expect(!moe.has_gate);
    try std.testing.expectEqual(@as(u32, 2), moe.num_experts);
    try std.testing.expectEqual(H, moe.hidden_size);
    try std.testing.expectEqual(I, moe.moe_inter);
    try std.testing.expectEqual(@as(u32, 0), moe.metas[0].gate_rate_x2);
    try std.testing.expectEqual(no_vec, moe.metas[0].gate_su_off);
    try std.testing.expectEqual(no_vec, moe.metas[0].gate_sv_off);
    try std.testing.expectEqual(r2, moe.metas[0].up_rate_x2);
    try std.testing.expectEqual(r2, moe.metas[1].down_rate_x2);
    try std.testing.expectEqual(proj_words * 3, moe.metas[1].down_word_off);

    // Build synthetic 3-projection gated MoE shard: E=1, H=128, I=128 (e000.gate, e000.up, e000.down)
    const g_words: u64 = tensorU32Words(128, 128, 5);
    const gw_buf = try a.alloc(u32, @intCast(g_words * 3));
    defer a.free(gw_buf);
    @memset(gw_buf, 0x2468ACE0);
    const g_scales = [_]u16{ f32ToF16Bits(0.2), f32ToF16Bits(0.2), f32ToF16Bits(0.2) };
    var g_metas: [3]Tfp5TensorMeta = undefined;
    const g_names = [_][]const u8{ "e000.gate", "e000.up", "e000.down" };
    for (0..3) |i| {
        g_metas[i] = .{
            .R = 128,
            .C = 128,
            .orig_R = 128,
            .orig_C = 128,
            .rate_x2 = 5,
            .flags = 0,
            .sc_off = @intCast(i),
            .su_off = no_vec,
            .sv_off = no_vec,
            .word_off = @as(u64, i) * g_words,
            .word_count = g_words,
        };
        try g_metas[i].setName(g_names[i]);
    }
    const g_bytes = try writeTfp5ShardBytes(a, &g_metas, &g_scales, &.{}, gw_buf, &.{}, &.{});
    defer a.free(g_bytes);
    const g_parsed = try parseTfp5Bytes(g_bytes, true);
    const g_moe = try parseMoeShardMetas(a, g_parsed);
    defer a.free(g_moe.metas);
    try std.testing.expect(g_moe.has_gate);
    try std.testing.expectEqual(@as(u32, 1), g_moe.num_experts);
    try std.testing.expectEqual(@as(u32, 5), g_moe.metas[0].gate_rate_x2);
    try std.testing.expectEqual(expert_flag_has_gate, g_moe.metas[0].flags);
}

test "tfq5 TFP5 header: range checks refuse fields whose sums wrap u64" {
    const a = std.testing.allocator;
    const buf = try a.alloc(u8, 4 * page_size);
    defer a.free(buf);
    @memset(buf, 0);

    const good = Tfp5Header{
        .off_meta = @sizeOf(Tfp5Header),
        .off_scales = page_size,
        .off_su_sv = page_size,
        .off_weights = 3 * page_size,
        .total_weight_words = page_size / @sizeOf(u32),
    };
    @memcpy(buf[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&good));
    _ = try parseTfp5Bytes(buf, false);

    const cases = [_]Tfp5Header{
        // off_meta + meta_bytes wraps to below off_scales
        .{ .num_tensors = 1, .off_meta = std.math.maxInt(u64) - @sizeOf(Tfp5TensorMeta) + 1, .off_scales = page_size, .off_su_sv = page_size, .off_weights = 3 * page_size, .total_weight_words = page_size / @sizeOf(u32) },
        // total_scale_halfs * 2 wraps to zero
        .{ .off_meta = @sizeOf(Tfp5Header), .off_scales = page_size, .off_su_sv = page_size, .off_weights = 3 * page_size, .total_scale_halfs = @as(u64, 1) << 63, .total_weight_words = page_size / @sizeOf(u32) },
        // total_weight_words * 4 wraps to zero
        .{ .off_meta = @sizeOf(Tfp5Header), .off_scales = page_size, .off_su_sv = page_size, .off_weights = 3 * page_size, .total_weight_words = @as(u64, 1) << 62 },
        // off_weights + w_bytes wraps to a small value inside the file
        .{ .off_meta = @sizeOf(Tfp5Header), .off_scales = page_size, .off_su_sv = page_size, .off_weights = std.math.maxInt(u64) - page_size + 1, .total_weight_words = 2 * page_size / @sizeOf(u32) },
    };
    for (cases) |hdr| {
        @memcpy(buf[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&hdr));
        try std.testing.expectError(error.Tfq5BadBounds, parseTfp5Bytes(buf, false));
    }
}

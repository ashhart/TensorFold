//! tfq5.zig's tests: header and metadata validation, row-block rates, trellis decode, and MoE shard parsing.
const tfq5 = @import("tfq5.zig");
const std = @import("std");
const mtl = @import("metal4.zig");
const tables = tfq5.tables;
const page_size = tfq5.page_size;
const magic_tfp5 = tfq5.magic_tfp5;
const format_version = tfq5.format_version;
const lut_shift = tfq5.lut_shift;
const mul_const = tfq5.mul_const;
const seed_init = tfq5.seed_init;
const flag_has_su = tfq5.flag_has_su;
const flag_has_sv = tfq5.flag_has_sv;
const no_vec = tfq5.no_vec;
const canonical_pwv5_xxh64 = tfq5.canonical_pwv5_xxh64;
const canonical_payload_xxh64 = tfq5.canonical_payload_xxh64;
const Tfp5Header = tfq5.Tfp5Header;
const Tfp5TensorMeta = tfq5.Tfp5TensorMeta;
const ExpertDesc = tfq5.ExpertDesc;
const xxh64 = tfq5.xxh64;
const align16K = tfq5.align16K;
const rateKEven = tfq5.rateKEven;
const rateKOdd = tfq5.rateKOdd;
const tensorU32Words = tfq5.tensorU32Words;
const rowblkMetaPadBytes = tfq5.rowblkMetaPadBytes;
const rowblkMetaBytes = tfq5.rowblkMetaBytes;
const writeRowblkMeta = tfq5.writeRowblkMeta;
const validateRowblkMeta = tfq5.validateRowblkMeta;
const buildCanonicalPwV5 = tfq5.buildCanonicalPwV5;
const validatePwV5Tables = tfq5.validatePwV5Tables;
const validateTfp5Header = tfq5.validateTfp5Header;
const validateTfp5TensorMeta = tfq5.validateTfp5TensorMeta;
const parseMoeLayerFilename = tfq5.parseMoeLayerFilename;
const parseMoeShardMetas = tfq5.parseMoeShardMetas;
const packTileSymbols = tfq5.packTileSymbols;
const decodeLane8Cpu = tfq5.decodeLane8Cpu;
const fwht128Cpu = tfq5.fwht128Cpu;
const matvecCpu = tfq5.matvecCpu;
const allocOrCopySlice = tfq5.allocOrCopySlice;

test "canonical PWV5 v5 LUT checksum and header validation" {
    var tbl = buildCanonicalPwV5();
    try std.testing.expectEqual(canonical_payload_xxh64, tbl.payload_xxh64);

    const bytes = std.mem.asBytes(&tbl);
    try std.testing.expectEqual(@as(usize, 16384), bytes.len);
    try std.testing.expectEqual(canonical_pwv5_xxh64, xxh64(bytes, 0));
    try validatePwV5Tables(bytes);

    // Flipping a single payload bit must fail checksum verification
    tbl.lut_fp16[17] ^= 1;
    try std.testing.expectError(error.Tfq5ChecksumMismatch, validatePwV5Tables(std.mem.asBytes(&tbl)));
}

test "TFP5 header and uniform tensor metadata validation" {
    const alloc = std.testing.allocator;
    const R: u32 = 256;
    const C: u32 = 128;
    const rate_x2: u32 = 6; // 3.0 bpw
    const sc_count: u64 = (R / 128) * (C / 128);
    const wd_count: u64 = tensorU32Words(R, C, rate_x2);

    const off_meta: u64 = 64;
    const off_scales: u64 = page_size;
    const off_su_sv: u64 = 2 * page_size;
    const off_weights: u64 = 3 * page_size;
    const total_len: usize = @intCast(off_weights + align16K(@intCast(wd_count * 4)));

    const buf = try alloc.alloc(u8, total_len);
    defer alloc.free(buf);
    @memset(buf, 0);

    var hdr = Tfp5Header{
        .magic = magic_tfp5,
        .version = format_version,
        .num_tensors = 1,
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = sc_count,
        .total_weight_words = wd_count,
    };
    @memcpy(buf[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&hdr));

    var meta = std.mem.zeroes(Tfp5TensorMeta);
    @memcpy(meta.name[0.."layers.0.wo".len], "layers.0.wo");
    meta.R = R;
    meta.C = C;
    meta.orig_R = R;
    meta.orig_C = C;
    meta.rate_x2 = rate_x2;
    meta.flags = flag_has_su | flag_has_sv;
    meta.sc_off = 0;
    meta.su_off = 0;
    meta.sv_off = C;
    meta.word_off = 0;
    meta.word_count = wd_count;

    const parsed_hdr = try validateTfp5Header(buf);
    try validateTfp5TensorMeta(&parsed_hdr, buf, &meta, null, null);

    // Corrupt magic must fail
    hdr.magic = 0xDEADBEEF;
    @memcpy(buf[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&hdr));
    try std.testing.expectError(error.Tfq5BadMagic, validateTfp5Header(buf));
}

test "FLAG_PER_ROWBLK_RATE write and validate ABI" {
    const nbr: u32 = 5; // non-multiple of 8 to verify 3-byte zero padding
    const nbc: u32 = 4;
    const rates = [5]u8{ 3, 5, 6, 8, 10 };
    try std.testing.expectEqual(@as(u64, 3), rowblkMetaPadBytes(nbr));
    try std.testing.expectEqual(@as(u64, 8 + 6 * 8), rowblkMetaBytes(nbr));

    var raw: [64]u8 = @splat(0xAA);
    const total_words = try writeRowblkMeta(&rates, nbr, nbc, &raw);
    const expected_words: u64 = @as(u64, nbc) * 256 * (3 + 5 + 6 + 8 + 10);
    try std.testing.expectEqual(expected_words, total_words);

    var out_r: [5]u8 = undefined;
    var out_w: [6]u64 = undefined;
    try std.testing.expect(validateRowblkMeta(&raw, nbr, nbc, total_words, &out_r, &out_w));
    try std.testing.expectEqualSlices(u8, &rates, &out_r);
    try std.testing.expectEqual(@as(u64, 0), out_w[0]);
    try std.testing.expectEqual(total_words, out_w[5]);

    // Non-zero pad byte must fail validation
    raw[nbr] = 1;
    try std.testing.expect(!validateRowblkMeta(&raw, nbr, nbc, total_words, null, null));
    raw[nbr] = 0;

    // Invalid rate_x2 = 11 must fail validation
    raw[2] = 11;
    try std.testing.expect(!validateRowblkMeta(&raw, nbr, nbc, total_words, null, null));
}

test "Weyl trellis decode matches sequential shift register across all 8 rates (1.5..5.0 bpw)" {
    var prng = std.Random.DefaultPrng.init(0x5A5A2026);
    const rand = prng.random();

    for (3..11) |r_usize| {
        const rate_x2: u32 = @intCast(r_usize);
        const ke = rateKEven(rate_x2);
        const ko = rateKOdd(rate_x2);
        var syms: [256]u32 = undefined;
        for (0..256) |p| {
            const k: u5 = @intCast(if ((p & 1) != 0) ko else ke);
            syms[p] = rand.int(u32) & ((@as(u32, 1) << k) - 1);
        }

        var words: [40]u32 = @splat(0);
        packTileSymbols(&syms, rate_x2, &words);

        // Sequential shift-register reference
        var state: u32 = seed_init;
        var seq_lut: [256]u16 = undefined;
        for (0..256) |p| {
            const k: u5 = @intCast(if ((p & 1) != 0) ko else ke);
            state = ((state << k) | syms[p]) & 0xFFFF;
            seq_lut[p] = tables.canonical_lut_fp16[(state *% mul_const) >> lut_shift];
        }

        // Branchless lane decoder must match every weight bit-for-bit
        for (0..32) |lane| {
            const got = decodeLane8Cpu(&words, &tables.canonical_lut_fp16, rate_x2, @intCast(lane));
            for (0..8) |j| {
                try std.testing.expectEqual(seq_lut[lane * 8 + j], got[j]);
            }
        }
    }

    // Verify FWHT-128 is an exact involution (H @ H == I)
    var v: [128]f32 = undefined;
    var orig: [128]f32 = undefined;
    for (0..128) |i| {
        v[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.125;
        orig[i] = v[i];
    }
    fwht128Cpu(&v);
    fwht128Cpu(&v);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(orig[i], v[i], 1e-5);
    }
}

test "2-proj Ergo MoE shard discovery and 3-proj SwiGLU MoE shard parsing" {
    try std.testing.expectEqual(@as(?u32, 1), parseMoeLayerFilename("moe_L01.tffp5"));
    try std.testing.expectEqual(@as(?u32, 63), parseMoeLayerFilename("moe_L63.tffp5"));
    try std.testing.expectEqual(@as(?u32, null), parseMoeLayerFilename("dense_00.tffp5"));
    try std.testing.expectEqual(@as(?u32, null), parseMoeLayerFilename("moe_L01.tffpw"));

    const alloc = std.testing.allocator;
    const E: u32 = 4;
    const H: u32 = 256;
    const I: u32 = 128;
    const rate_x2: u32 = 6;
    const up_words = tensorU32Words(I, H, rate_x2);
    const dn_words = tensorU32Words(H, I, rate_x2);
    const sc_per = (I / 128) * (H / 128);

    // 1. Synthetic 2-proj Ergo MoE shard (e000.up, e000.down, ..., e003.up, e003.down)
    var metas_2p: [E * 2]Tfp5TensorMeta = undefined;
    var w_cur: u64 = 0;
    var sc_cur: u32 = 0;
    var sv_cur: u32 = 0;
    for (0..E) |e| {
        var mu = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&mu.name, "e{d:0>3}.up", .{e});
        mu.R = I;
        mu.C = H;
        mu.orig_R = I;
        mu.orig_C = H;
        mu.rate_x2 = rate_x2;
        mu.flags = flag_has_su | flag_has_sv;
        mu.sc_off = sc_cur;
        mu.su_off = sv_cur;
        mu.sv_off = sv_cur + H;
        mu.word_off = w_cur;
        mu.word_count = up_words;
        sc_cur += sc_per;
        sv_cur += H + I;
        w_cur += up_words;
        metas_2p[2 * e + 0] = mu;

        var md = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&md.name, "e{d:0>3}.down", .{e});
        md.R = H;
        md.C = I;
        md.orig_R = H;
        md.orig_C = I;
        md.rate_x2 = rate_x2;
        md.flags = flag_has_su | flag_has_sv;
        md.sc_off = sc_cur;
        md.su_off = sv_cur;
        md.sv_off = sv_cur + I;
        md.word_off = w_cur;
        md.word_count = dn_words;
        sc_cur += sc_per;
        sv_cur += I + H;
        w_cur += dn_words;
        metas_2p[2 * e + 1] = md;
    }

    const hdr_2p = Tfp5Header{
        .magic = magic_tfp5,
        .version = format_version,
        .num_tensors = E * 2,
        .flags = 0,
        .off_meta = 64,
        .off_scales = page_size,
        .off_su_sv = 2 * page_size,
        .off_weights = 3 * page_size,
        .total_scale_halfs = sc_cur,
        .total_weight_words = w_cur,
    };
    const dummy_file = try alloc.alloc(u8, @intCast(hdr_2p.off_weights + w_cur * 4));
    defer alloc.free(dummy_file);
    @memset(dummy_file, 0);

    var parsed_2p = try parseMoeShardMetas(alloc, &hdr_2p, dummy_file, &metas_2p);
    defer parsed_2p.deinit(alloc);
    try std.testing.expectEqual(E, parsed_2p.num_experts);
    try std.testing.expect(!parsed_2p.has_gate);
    try std.testing.expect(parsed_2p.gate_descs == null);
    try std.testing.expectEqual(H, parsed_2p.hidden_size);
    try std.testing.expectEqual(I, parsed_2p.moe_inter);
    try std.testing.expectEqual(@as(u32, 6), parsed_2p.up_descs[3].rate_x2);
    try std.testing.expectEqual(@as(u32, 6), parsed_2p.down_descs[3].rate_x2);

    // 2. Synthetic 3-proj SwiGLU MoE shard (e000.gate, e000.up, e000.down, ...)
    var metas_3p: [E * 3]Tfp5TensorMeta = undefined;
    w_cur = 0;
    sc_cur = 0;
    for (0..E) |e| {
        var mg = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&mg.name, "e{d:0>3}.gate", .{e});
        mg.R = I;
        mg.C = H;
        mg.orig_R = I;
        mg.orig_C = H;
        mg.rate_x2 = 8;
        mg.sc_off = sc_cur;
        mg.su_off = no_vec;
        mg.sv_off = no_vec;
        mg.word_off = w_cur;
        mg.word_count = tensorU32Words(I, H, 8);
        sc_cur += sc_per;
        w_cur += mg.word_count;
        metas_3p[3 * e + 0] = mg;

        var mu = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&mu.name, "e{d:0>3}.up", .{e});
        mu.R = I;
        mu.C = H;
        mu.orig_R = I;
        mu.orig_C = H;
        mu.rate_x2 = 6;
        mu.sc_off = sc_cur;
        mu.su_off = no_vec;
        mu.sv_off = no_vec;
        mu.word_off = w_cur;
        mu.word_count = tensorU32Words(I, H, 6);
        sc_cur += sc_per;
        w_cur += mu.word_count;
        metas_3p[3 * e + 1] = mu;

        var md = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&md.name, "e{d:0>3}.down", .{e});
        md.R = H;
        md.C = I;
        md.orig_R = H;
        md.orig_C = I;
        md.rate_x2 = 6;
        md.sc_off = sc_cur;
        md.su_off = no_vec;
        md.sv_off = no_vec;
        md.word_off = w_cur;
        md.word_count = tensorU32Words(H, I, 6);
        sc_cur += sc_per;
        w_cur += md.word_count;
        metas_3p[3 * e + 2] = md;
    }

    const hdr_3p = Tfp5Header{
        .magic = magic_tfp5,
        .version = format_version,
        .num_tensors = E * 3,
        .flags = 0,
        .off_meta = 64,
        .off_scales = page_size,
        .off_su_sv = 2 * page_size,
        .off_weights = 3 * page_size,
        .total_scale_halfs = sc_cur,
        .total_weight_words = w_cur,
    };
    const dummy_file_3p = try alloc.alloc(u8, @intCast(hdr_3p.off_weights + w_cur * 4));
    defer alloc.free(dummy_file_3p);
    @memset(dummy_file_3p, 0);

    var parsed_3p = try parseMoeShardMetas(alloc, &hdr_3p, dummy_file_3p, &metas_3p);
    defer parsed_3p.deinit(alloc);
    try std.testing.expectEqual(E, parsed_3p.num_experts);
    try std.testing.expect(parsed_3p.has_gate);
    try std.testing.expect(parsed_3p.gate_descs != null);
    try std.testing.expectEqual(@as(u32, 8), parsed_3p.gate_descs.?[2].rate_x2);
    try std.testing.expectEqual(@as(u32, 6), parsed_3p.up_descs[2].rate_x2);
}

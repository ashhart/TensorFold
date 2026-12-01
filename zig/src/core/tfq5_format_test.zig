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

test "TFQ5: FLAG_PER_ROWBLK_RATE mixed parser, validation, dequantizeMixed, and matvecRefMixed parity" {
    const alloc = std.testing.allocator;
    const pw = tfq5.buildCanonicalPwV5();
    const r: u32 = 384;
    const c: u32 = 256;
    const rates = [_]u8{ 3, 6, 10 };
    const bm = try tfq5.mixed.packRowblkMeta(alloc, &rates, c);
    defer alloc.free(bm);
    try std.testing.expectEqual(@as(usize, 8 + 4 * 8), bm.len);

    const offs = std.mem.bytesAsSlice(u64, bm[8..]);
    const word_count: usize = @intCast(offs[3]);
    const sc_count: usize = @intCast(tfq5.matScales(r, c));
    var prng = std.Random.DefaultPrng.init(0x54465135A5);
    const rng = prng.random();
    const words = try alloc.alloc(u32, word_count);
    defer alloc.free(words);
    for (words) |*w| w.* = rng.int(u32);
    const scales = try alloc.alloc(u16, sc_count);
    defer alloc.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.2)));
    const su = try alloc.alloc(u16, c);
    defer alloc.free(su);
    for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8)));
    const sv = try alloc.alloc(u16, r);
    defer alloc.free(sv);
    for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8)));

    const off_meta: u64 = 64;
    const block_meta_off: u64 = 64 + 128;
    const off_scales: u64 = tfq5.align_16k;
    const off_su_sv: u64 = tfq5.align_16k * 2;
    const off_weights: u64 = tfq5.align_16k * 3;
    const total_size: usize = @intCast(tfq5.alignUp16k(off_weights + word_count * 4));
    const buf = try alloc.alloc(u8, total_size);
    defer alloc.free(buf);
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
        .total_scale_halfs = sc_count,
        .total_weight_words = word_count,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    var meta: tfq5.Tfp5TensorMeta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
    const nm = "layers.0.self_attn.q_proj";
    @memcpy(meta.name[0..nm.len], nm);
    meta.r = r;
    meta.c = c;
    meta.orig_r = r;
    meta.orig_c = c;
    meta.rate_x2 = 0;
    meta.flags = tfq5.flag_has_su | tfq5.flag_has_sv | tfq5.flag_per_rowblk_rate;
    meta.sc_off = 0;
    meta.su_off = 0;
    meta.sv_off = c;
    meta.word_off = 0;
    meta.word_count = word_count;
    meta.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words));
    meta.block_meta_off = block_meta_off;
    @memcpy(buf[@intCast(off_meta)..][0..128], std.mem.asBytes(&meta));
    @memcpy(buf[@intCast(block_meta_off)..][0..bm.len], bm);
    @memcpy(buf[@intCast(off_scales)..][0 .. sc_count * 2], std.mem.sliceAsBytes(scales));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. c * 2], std.mem.sliceAsBytes(su));
    @memcpy(buf[@intCast(off_su_sv + c * 2)..][0 .. r * 2], std.mem.sliceAsBytes(sv));
    @memcpy(buf[@intCast(off_weights)..][0 .. word_count * 4], std.mem.sliceAsBytes(words));

    const shard = try tfq5.validateTfp5Shard(buf);
    const got_m = shard.find(nm) orelse return error.TestUnexpectedResult;
    try std.testing.expect(got_m.isMixed());
    const rm = shard.rowblkMeta(got_m) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(u8, &rates, rm.rates);

    const w_dense = try alloc.alloc(f64, @as(usize, r) * @as(usize, c));
    defer alloc.free(w_dense);
    try tfq5.dequantizeMixed(words, scales, r, c, rm.rates, rm.word_offs, &pw.lut_fp16, su, sv, w_dense);

    const x = try alloc.alloc(f32, c);
    defer alloc.free(x);
    for (x) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    const y_ref = try alloc.alloc(f64, r);
    defer alloc.free(y_ref);
    try tfq5.matvecRefMixed(words, scales, r, c, rm.rates, rm.word_offs, &pw.lut_fp16, su, sv, x, y_ref);
    for (0..r) |row| {
        var dot: f64 = 0.0;
        for (0..c) |col| dot += w_dense[row * c + col] * @as(f64, x[col]);
        try std.testing.expectApproxEqAbs(dot, y_ref[row], 1e-11);
    }

    const bad = try alloc.dupe(u8, buf);
    defer alloc.free(bad);
    bad[@intCast(block_meta_off + 3)] = 1;
    try std.testing.expectError(error.InvalidTfq5Shard, tfq5.validateTfp5Shard(bad));
    bad[@intCast(block_meta_off + 3)] = 0;

    bad[@intCast(block_meta_off + 1)] = 11;
    try std.testing.expectError(error.InvalidTfq5Rate, tfq5.validateTfp5Shard(bad));
    bad[@intCast(block_meta_off + 1)] = 6;

    std.mem.writeInt(u64, bad[@intCast(block_meta_off + 16)..][0..8], 123, .little);
    try std.testing.expectError(error.InvalidTfq5Shard, tfq5.validateTfp5Shard(bad));
    @memcpy(bad[@intCast(block_meta_off)..][0..bm.len], bm);

    const mp: *align(1) tfq5.Tfp5TensorMeta = @ptrCast(bad[64..][0..128]);
    mp.rate_x2 = 6;
    try std.testing.expectError(error.InvalidTfq5Rate, tfq5.validateTfp5Shard(bad));
    mp.rate_x2 = 0;
    mp.block_meta_off = block_meta_off + 4;
    try std.testing.expectError(error.InvalidTfq5Shard, tfq5.validateTfp5Shard(bad));
}

test "TFQ5: MoE tensor name parsing covers compact and HuggingFace spellings" {
    const g = tfq5.mixed.parseMoeTensorName("e7.gate") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 7), g.expert);
    try std.testing.expectEqual(tfq5.mixed.MoeProj.gate, g.proj);
    const u = tfq5.mixed.parseMoeTensorName("layers.4.mlp.experts.12.up_proj.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 12), u.expert);
    try std.testing.expectEqual(tfq5.mixed.MoeProj.up, u.proj);
    const d = tfq5.mixed.parseMoeTensorName("experts.0.w2") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 0), d.expert);
    try std.testing.expectEqual(tfq5.mixed.MoeProj.down, d.proj);
    try std.testing.expect(tfq5.mixed.parseMoeTensorName("layers.0.self_attn.q_proj") == null);
}

/// Two mixed-rate tensors, A (16 row blocks, rates 3..10 twice) and B, at c = 128 with zero weights and no su/sv.
fn twoMixed(alloc: std.mem.Allocator, b_rows: u32, b_table: u64) ![]u8 {
    const rates = [_]u8{ 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5, 6, 7, 8, 9, 10 };
    const a_table = try tfq5.mixed.packRowblkMeta(alloc, &rates, 128);
    defer alloc.free(a_table);
    const b_rates = rates[0 .. b_rows / 128];
    const own_b = try tfq5.mixed.packRowblkMeta(alloc, b_rates, 128);
    defer alloc.free(own_b);
    const a_words = std.mem.readInt(u64, a_table[a_table.len - 8 ..][0..8], .little);
    const b_words = std.mem.readInt(u64, own_b[own_b.len - 8 ..][0..8], .little);
    const off_weights: u64 = 2 * tfq5.align_16k;
    const buf = try alloc.alloc(u8, @intCast(tfq5.alignUp16k(off_weights + 2 * a_words * 4)));
    @memset(buf, 0);
    const hdr: tfq5.Tfp5Header = .{ .magic = tfq5.magic_tfp5, .version = tfq5.format_version, .num_tensors = 2, .flags = 0, .off_meta = 64, .off_scales = tfq5.align_16k, .off_su_sv = off_weights, .off_weights = off_weights, .total_scale_halfs = 32, .total_weight_words = 2 * a_words };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    const a_off: u64 = 64 + 2 * 128;
    @memcpy(buf[@intCast(a_off)..][0..a_table.len], a_table);
    // B's own table where it is not A's bytes (a copy of A's where it is, as the overlap case writes it)
    if (b_table >= a_off + a_table.len) @memcpy(buf[@intCast(b_table)..][0..own_b.len], own_b);
    for ([_]u32{ 2048, b_rows }, [_]u64{ a_off, b_table }, [_]u64{ a_words, b_words }, 0..) |r, table, words, i| {
        var m: tfq5.Tfp5TensorMeta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
        m.name[0] = 'a' + @as(u8, @intCast(i));
        m.r = r;
        m.c = 128;
        m.flags = tfq5.flag_per_rowblk_rate;
        m.su_off = tfq5.no_vec;
        m.sv_off = tfq5.no_vec;
        m.sc_off = @intCast(16 * i);
        m.word_off = a_words * i;
        m.word_count = words;
        m.weight_xxh64 = std.hash.XxHash64.hash(0, buf[@intCast(off_weights + 4 * a_words * i)..][0..@intCast(4 * words)]);
        m.block_meta_off = table;
        @memcpy(buf[@intCast(64 + 128 * i)..][0..128], std.mem.asBytes(&m));
    }
    return buf;
}

test "TFQ5: two mixed-rate tensors' row-block tables may not partly share bytes; one exact copy is a dedup and stays" {
    const alloc = std.testing.allocator;
    const a_off: u64 = 64 + 2 * 128;
    const apart = try twoMixed(alloc, 1024, 1024);
    defer alloc.free(apart);
    _ = try tfq5.validateTfp5Shard(apart);
    const copy = try twoMixed(alloc, 2048, a_off);
    defer alloc.free(copy);
    _ = try tfq5.validateTfp5Shard(copy);
    // B's 8 rates are A's second rate word and its 9 offsets A's first 9: each table is valid alone
    const inside = try twoMixed(alloc, 1024, a_off + 8);
    defer alloc.free(inside);
    _ = try tfq5.mixed.validateRowblkMeta(inside, a_off + 8, 1024, 128, 256 * 52);
    try std.testing.expectError(error.Tfq5SharedTable, tfq5.validateTfp5Shard(inside));

fn buildSyntheticMoeShard(
    alloc: std.mem.Allocator,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    has_gate: bool,
    seed: u64,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    const projs_per_expert: usize = if (has_gate) 3 else 2;
    const total_tensors: usize = @as(usize, num_experts) * projs_per_expert;
    const sc_gu: usize = @intCast(tfq5.matScales(inter, hidden));
    const sc_dn: usize = @intCast(tfq5.matScales(hidden, inter));

    var metas = try alloc.alloc(tfq5.Tfp5TensorMeta, total_tensors);
    defer alloc.free(metas);
    var scales_list: std.ArrayList(u16) = .empty;
    defer scales_list.deinit(alloc);
    var susv_list: std.ArrayList(u16) = .empty;
    defer susv_list.deinit(alloc);
    var words_list: std.ArrayList(u32) = .empty;
    defer words_list.deinit(alloc);

    const rates = [_]u32{ 4, 6, 8, 5 };
    var mi: usize = 0;
    for (0..num_experts) |e| {
        const rate_up: u32 = rates[e % rates.len];
        const rate_dn: u32 = rates[(e + 1) % rates.len];
        const rate_gt: u32 = rates[(e + 2) % rates.len];

        const Spec = struct { suffix: []const u8, r: u32, c: u32, rate: u32, sc_n: usize };
        const specs_3 = [_]Spec{
            .{ .suffix = "gate", .r = inter, .c = hidden, .rate = rate_gt, .sc_n = sc_gu },
            .{ .suffix = "up", .r = inter, .c = hidden, .rate = rate_up, .sc_n = sc_gu },
            .{ .suffix = "down", .r = hidden, .c = inter, .rate = rate_dn, .sc_n = sc_dn },
        };
        const specs_2 = [_]Spec{
            .{ .suffix = "up", .r = inter, .c = hidden, .rate = rate_up, .sc_n = sc_gu },
            .{ .suffix = "down", .r = hidden, .c = inter, .rate = rate_dn, .sc_n = sc_dn },
        };
        const specs: []const Spec = if (has_gate) &specs_3 else &specs_2;

        for (specs) |sp| {
            const wc: usize = @intCast(try tfq5.tensorU32Words(sp.r, sp.c, sp.rate));
            const w_off: u64 = words_list.items.len;
            try words_list.ensureUnusedCapacity(alloc, wc);
            for (0..wc) |_| words_list.appendAssumeCapacity(rng.int(u32));

            const sc_off: u32 = @intCast(scales_list.items.len);
            try scales_list.ensureUnusedCapacity(alloc, sp.sc_n);
            for (0..sp.sc_n) |_| scales_list.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.1))));

            const su_off: u32 = @intCast(susv_list.items.len);
            try susv_list.ensureUnusedCapacity(alloc, sp.c);
            for (0..sp.c) |_| susv_list.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5))));

            const sv_off: u32 = @intCast(susv_list.items.len);
            try susv_list.ensureUnusedCapacity(alloc, sp.r);
            for (0..sp.r) |_| susv_list.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5))));

            var m = std.mem.zeroes(tfq5.Tfp5TensorMeta);
            const nm = std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ e, sp.suffix }) catch unreachable;
            _ = nm;
            m.r = sp.r;
            m.c = sp.c;
            m.orig_r = sp.r;
            m.orig_c = sp.c;
            m.rate_x2 = sp.rate;
            m.flags = tfq5.flag_has_su | tfq5.flag_has_sv;
            m.sc_off = sc_off;
            m.su_off = su_off;
            m.sv_off = sv_off;
            m.word_off = w_off;
            m.word_count = wc;
            m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words_list.items[@intCast(w_off)..][0..wc]));
            metas[mi] = m;
            mi += 1;
        }
    }

    const off_meta: u64 = 64;
    const off_scales: u64 = tfq5.alignUp16k(off_meta + @as(u64, total_tensors) * 128);
    const off_su_sv: u64 = tfq5.alignUp16k(off_scales + @as(u64, scales_list.items.len) * 2);
    const off_weights: u64 = tfq5.alignUp16k(off_su_sv + @as(u64, susv_list.items.len) * 2);
    const total_size: usize = @intCast(tfq5.alignUp16k(off_weights + @as(u64, words_list.items.len) * 4));

    const buf = try alloc.alloc(u8, total_size);
    @memset(buf, 0);
    const hdr: tfq5.Tfp5Header = .{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = @intCast(total_tensors),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales_list.items.len,
        .total_weight_words = words_list.items.len,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[@intCast(off_meta)..][0 .. total_tensors * 128], std.mem.sliceAsBytes(metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. scales_list.items.len * 2], std.mem.sliceAsBytes(scales_list.items));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. susv_list.items.len * 2], std.mem.sliceAsBytes(susv_list.items));
    @memcpy(buf[@intCast(off_weights)..][0 .. words_list.items.len * 4], std.mem.sliceAsBytes(words_list.items));
    return buf;
}

test "TFQ5: 2-projection Ergo MoE (has_gate=false) and 3-projection SwiGLU MoE shard parsing and CPU ref" {
    const alloc = std.testing.allocator;
    const pw = tfq5.buildCanonicalPwV5();
    const num_experts: u32 = 4;
    const hidden: u32 = 128;
    const inter: u32 = 128;

    // 1. 2-projection Ergo shard (e000.up + e000.down, no gate)
    const ergo_raw = try buildSyntheticMoeShard(alloc, num_experts, hidden, inter, false, 0x4552474F);
    defer alloc.free(ergo_raw);
    const ergo_shard = try tfq5.validateTfp5Shard(ergo_raw);
    try std.testing.expectEqual(false, try tfq5.mixed.shardHasGate(ergo_shard, num_experts));

    const ergo_metas = try tfq5.mixed.buildMoeMetas(alloc, ergo_shard, num_experts, hidden, inter, 0, num_experts);
    defer alloc.free(ergo_metas);
    const ergo_ud = try tfq5.mixed.buildMoeMetasUpDown(alloc, ergo_shard, num_experts, hidden, inter, 1, 2);
    defer alloc.free(ergo_ud);
    try std.testing.expectEqual(@as(usize, 2), ergo_ud.len);
    for (ergo_metas) |em| {
        try std.testing.expect(!em.hasGate());
        try std.testing.expectEqual(@as(u32, 0), em.gate_rate_x2);
        try std.testing.expectEqual(@as(u64, 0), em.gate_word_off);
        try std.testing.expectEqual(@as(u32, 0), em.gate_sc_off);
        try std.testing.expectEqual(@as(u32, 0), em.flags & 0b11);
        try std.testing.expect(tfq5.validRateX2(em.up_rate_x2));
        try std.testing.expect(tfq5.validRateX2(em.down_rate_x2));
    }
    try std.testing.expectEqualDeep(ergo_metas[1], ergo_ud[0]);
    try std.testing.expectEqualDeep(ergo_metas[2], ergo_ud[1]);

    // Verify moeExpertRef(.relu2) matches manual up -> bf16(relu(f32(u))^2) -> down
    var x: [128]f32 = undefined;
    for (0..128) |i| x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.02;
    var y_ergo: [128]f64 = undefined;
    try tfq5.mixed.moeExpertRef(alloc, ergo_shard.weights, ergo_shard.scales, ergo_shard.su_sv, ergo_metas[2], hidden, inter, &pw.lut_fp16, &x, .relu2, 0.0, 0.0, &y_ergo);
    // SwiGLU mode must fail on gate-less expert metadata
    try std.testing.expectError(error.InvalidTfq5Geometry, tfq5.mixed.moeExpertRef(alloc, ergo_shard.weights, ergo_shard.scales, ergo_shard.su_sv, ergo_metas[2], hidden, inter, &pw.lut_fp16, &x, .swiglu_plain, 0.0, 0.0, &y_ergo));

    // Manual verification of expert 2
    const em2 = ergo_metas[2];
    const u_wc: usize = @intCast(try tfq5.tensorU32Words(inter, hidden, em2.up_rate_x2));
    const d_wc: usize = @intCast(try tfq5.tensorU32Words(hidden, inter, em2.down_rate_x2));
    var u_ref: [128]f64 = undefined;
    try tfq5.matvecRef(ergo_shard.weights[@intCast(em2.up_word_off)..][0..u_wc], ergo_shard.scales[em2.up_sc_off..][0..1], inter, hidden, em2.up_rate_x2, &pw.lut_fp16, ergo_shard.su_sv[em2.up_su_off..][0..hidden], ergo_shard.su_sv[em2.up_sv_off..][0..inter], &x, &u_ref);
    var act_ref: [128]f32 = undefined;
    for (0..128) |i| {
        const uf: f32 = @floatCast(u_ref[i]);
        const r: f32 = @max(uf, 0.0);
        act_ref[i] = @floatCast(tfq5.mixed.roundBf16F64(@as(f64, r * r)));
    }
    var y_manual: [128]f64 = undefined;
    try tfq5.matvecRef(ergo_shard.weights[@intCast(em2.down_word_off)..][0..d_wc], ergo_shard.scales[em2.down_sc_off..][0..1], hidden, inter, em2.down_rate_x2, &pw.lut_fp16, ergo_shard.su_sv[em2.down_su_off..][0..inter], ergo_shard.su_sv[em2.down_sv_off..][0..hidden], &act_ref, &y_manual);
    for (0..128) |i| try std.testing.expectApproxEqAbs(y_manual[i], y_ergo[i], 1e-12);

    // Reject stray .gate tensor masquerading in a 2-projection shard
    const bad_ergo = try alloc.dupe(u8, ergo_raw);
    defer alloc.free(bad_ergo);
    const m0: *align(1) tfq5.Tfp5TensorMeta = @ptrCast(bad_ergo[64..][0..128]);
    @memset(&m0.name, 0);
    @memcpy(m0.name[0.."e000.gate".len], "e000.gate");
    const bad_shard = try tfq5.validateTfp5Shard(bad_ergo);
    try std.testing.expectError(error.InvalidTfq5Shard, tfq5.mixed.buildMoeMetas(alloc, bad_shard, num_experts, hidden, inter, 0, num_experts));

    // 2. 3-projection SwiGLU shard remains 100% backwards-compatible
    const swiglu_raw = try buildSyntheticMoeShard(alloc, num_experts, hidden, inter, true, 0x53574947);
    defer alloc.free(swiglu_raw);
    const swiglu_shard = try tfq5.validateTfp5Shard(swiglu_raw);
    try std.testing.expectEqual(true, try tfq5.mixed.shardHasGate(swiglu_shard, num_experts));
    try std.testing.expectError(error.InvalidTfq5Shard, tfq5.mixed.buildMoeMetasUpDown(alloc, swiglu_shard, num_experts, hidden, inter, 0, num_experts));
    const swiglu_metas = try tfq5.mixed.buildMoeMetas(alloc, swiglu_shard, num_experts, hidden, inter, 0, num_experts);
    defer alloc.free(swiglu_metas);
    for (swiglu_metas) |em| try std.testing.expect(em.hasGate());
    var y_swi: [128]f64 = undefined;
    try tfq5.mixed.moeExpertRef(alloc, swiglu_shard.weights, swiglu_shard.scales, swiglu_shard.su_sv, swiglu_metas[0], hidden, inter, &pw.lut_fp16, &x, .swiglu_plain, 0.0, 0.0, &y_swi);
    for (y_swi) |v| try std.testing.expect(std.math.isFinite(v));
}

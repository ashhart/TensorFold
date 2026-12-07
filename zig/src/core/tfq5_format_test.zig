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
}

/// Two 128-column dense tensors at rate 6: A first, B's words, scales, su and sv at the offsets given.
fn twoDense(alloc: std.mem.Allocator, r: u32, b_word: u64, b_sc: u32, b_su: u32, b_sv: u32) ![]u8 {
    const wc = try tfq5.tensorU32Words(r, 128, 6);
    const sc = tfq5.matScales(r, 128);
    const off_meta: u64 = 64;
    const off_scales: u64 = tfq5.align_16k;
    const off_su_sv: u64 = 2 * tfq5.align_16k;
    const off_weights: u64 = 3 * tfq5.align_16k;
    const total_w = @max(wc, b_word + wc);
    const total_sc = @max(sc, @as(u64, b_sc) + sc);
    const buf = try alloc.alloc(u8, @intCast(off_weights + total_w * 4));
    @memset(buf, 0);
    var prng = std.Random.DefaultPrng.init(0x54465135);
    const rng = prng.random();
    const words = @as([*]align(4) u32, @ptrCast(@alignCast(buf.ptr + @as(usize, @intCast(off_weights)))))[0..@intCast(total_w)];
    for (words) |*w| w.* = rng.int(u32);
    const hdr: tfq5.Tfp5Header = .{ .magic = tfq5.magic_tfp5, .version = tfq5.format_version, .num_tensors = 2, .flags = 0, .off_meta = off_meta, .off_scales = off_scales, .off_su_sv = off_su_sv, .off_weights = off_weights, .total_scale_halfs = total_sc, .total_weight_words = total_w };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    for ([_][]const u8{ "layers.0.a", "layers.0.b" }, [_]u64{ 0, b_word }, [_]u32{ 0, b_sc }, [_]u32{ 0, b_su }, [_]u32{ 128, b_sv }, 0..) |name, word, s, su, sv, i| {
        var m: tfq5.Tfp5TensorMeta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
        @memcpy(m.name[0..name.len], name);
        m.r = r;
        m.c = 128;
        m.orig_r = r;
        m.orig_c = 128;
        m.rate_x2 = 6;
        m.flags = tfq5.flag_has_su | tfq5.flag_has_sv;
        m.sc_off = s;
        m.su_off = su;
        m.sv_off = sv;
        m.snr_db = 21.5;
        m.word_off = word;
        m.word_count = wc;
        m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words[@intCast(word)..][0..@intCast(wc)]));
        m.block_meta_off = 0;
        @memcpy(buf[@intCast(off_meta + 128 * i)..][0..128], std.mem.asBytes(&m));
    }
    return buf;
}

test "TFQ5: two tensors' weight words, scales or su/sv may not partly share; one exact copy is a dedup and stays" {
    const alloc = std.testing.allocator;
    const wc = try tfq5.tensorU32Words(128, 128, 6);
    const wc256 = try tfq5.tensorU32Words(256, 128, 6);
    const Case = struct { r: u32, word: u64, sc: u32, su: u32, sv: u32, ok: bool };
    const cases = [_]Case{
        .{ .r = 128, .word = wc, .sc = 1, .su = 128, .sv = 256, .ok = true }, // apart
        .{ .r = 128, .word = 0, .sc = 0, .su = 0, .sv = 128, .ok = true }, // every range one exact copy: a dedup
        .{ .r = 128, .word = 8, .sc = 1, .su = 128, .sv = 256, .ok = false }, // B's words start 8 words into A's
        .{ .r = 256, .word = wc256, .sc = 1, .su = 128, .sv = 384, .ok = false }, // B's scales start 1 half into A's two
        .{ .r = 128, .word = wc, .sc = 1, .su = 64, .sv = 256, .ok = false }, // B's su starts 64 halfs into A's
    };
    for (cases) |case| {
        const buf = try twoDense(alloc, case.r, case.word, case.sc, case.su, case.sv);
        defer alloc.free(buf);
        if (case.ok) {
            _ = try tfq5.validateTfp5Shard(buf);
        } else if (tfq5.validateTfp5Shard(buf)) |_| {
            return error.SharedPayloadAccepted;
        } else |err| try std.testing.expectEqualStrings("Tfq5SharedRange", @errorName(err));
    }
}

test {
    _ = @import("tfq5_moe_format_test.zig");
}

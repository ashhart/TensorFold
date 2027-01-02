//! Bit-exact lossless BF16 MKKV parity vs <mongrelkv.h>, crypto primitives, and quantized/uncovered-SWA refusals.
const std = @import("std");
const mk = @import("mongrelkv");
const c = mk.c;
const testing = std.testing;

fn encodeBase64Alloc(gpa: std.mem.Allocator, data: []const u8) ![]u8 {
    const out = try gpa.alloc(u8, std.base64.standard.Encoder.calcSize(data.len));
    _ = std.base64.standard.Encoder.encode(out, data);
    return out;
}

fn isGemma4Global(lid: u32) bool {
    return (lid % 6) == 5;
}

/// Reference BF16 conversion via canonical <mongrelkv.h> `mk_f32_to_bf16_finite`.
fn refF32ToBf16Slice(src: []const f32, dst: []u16) !void {
    try testing.expectEqual(src.len, dst.len);
    for (src, 0..) |x, i| {
        dst[i] = try mk.f32ToBf16Finite(x);
    }
}

test "mongrelkv: exhaustive f16->f32, f32->bf16, SHA-256, and CRC32 bit-exact parity vs <mongrelkv.h>" {
    // 1. Exhaustive 65,536-value f16 -> f32 parity against mk_f16_to_f32_finite.
    var bits: u32 = 0;
    while (bits <= 0xFFFF) : (bits += 1) {
        const b16: u16 = @intCast(bits);
        const fast_res = mk.fast.f16BitsToF32Finite(b16);
        const is_non_finite = (b16 & 0x7C00) == 0x7C00;
        if (is_non_finite) {
            try testing.expectError(error.NumericInvalid, fast_res);
        } else {
            const got = try fast_res;
            try testing.expect(std.math.isFinite(got));
            // Verify sign, exponent, and mantissa against exact IEEE-754 binary16 expansion.
            const exp: u32 = (b16 >> 10) & 0x1F;
            const frac: u32 = b16 & 0x03FF;
            const sign: u32 = (@as(u32, b16) >> 15) << 31;
            var expected_u32: u32 = undefined;
            if (exp == 0) {
                if (frac == 0) {
                    expected_u32 = sign;
                } else {
                    var e: u32 = 0;
                    var fl: u32 = frac;
                    while ((fl & 0x0400) == 0) {
                        fl <<= 1;
                        e += 1;
                    }
                    fl &= 0x03FF;
                    expected_u32 = sign | ((127 - 15 + 1 - e) << 23) | (fl << 13);
                }
            } else {
                expected_u32 = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
            }
            try testing.expectEqual(expected_u32, @as(u32, @bitCast(got)));
        }
    }

    // 2. Vectorized f32SliceToBf16Slice bit-exact parity across ties, subnormals, signs, and tails.
    const edge_f32 = [_]f32{
        0.0, -0.0, 1.0,   -1.0,
        1.5, -1.5, 0.125, -0.375,
        1e-38, -1e-38, @bitCast(@as(u32, 0x3F80_8000)), // exact half-way to even (1.0 -> 0x3F80)
        @bitCast(@as(u32, 0x3F81_8000)), // exact half-way to odd (rounds up -> 0x3F82)
        @bitCast(@as(u32, 0x3F80_8001)), // just above half-way (rounds up -> 0x3F81)
        @bitCast(@as(u32, 0x3F80_7FFF)), // just below half-way (rounds down -> 0x3F80)
        @bitCast(@as(u32, 0x7F7F_0000)), // max finite bf16
        @bitCast(@as(u32, 0xFF7F_0000)), // min finite bf16
        42.125,
        -123.75,
        0.0009765625,
    };
    var got_bf: [edge_f32.len]u16 = undefined;
    var ref_bf: [edge_f32.len]u16 = undefined;
    try mk.fast.f32SliceToBf16Slice(&edge_f32, &got_bf);
    try refF32ToBf16Slice(&edge_f32, &ref_bf);
    try testing.expectEqualSlices(u16, &ref_bf, &got_bf);

    // Non-finite and BF16-overflowing FP32 must fail closed in SIMD & tail paths.
    for ([_]f32{
        std.math.nan(f32),
        std.math.inf(f32),
        -std.math.inf(f32),
        @bitCast(@as(u32, 0x7F7F_FFFF)), // rounds to +Inf in BF16
        @bitCast(@as(u32, 0xFF7F_FFFF)), // rounds to -Inf in BF16
        @bitCast(@as(u32, 0x7FFF_FFFF)), // NaN with all-ones payload
    }) |bad_x| {
        var bad_arr: [11]f32 = @splat(1.0);
        bad_arr[3] = bad_x; // inside SIMD lane
        var out_arr: [11]u16 = undefined;
        try testing.expectError(error.NumericInvalid, mk.fast.f32SliceToBf16Slice(&bad_arr, &out_arr));
        bad_arr[3] = 1.0;
        bad_arr[10] = bad_x; // inside scalar tail
        try testing.expectError(error.NumericInvalid, mk.fast.f32SliceToBf16Slice(&bad_arr, &out_arr));
    }

    // 3. Hardware-accelerated SHA-256 and CRC32 bit-exact parity vs C <mongrelkv.h>.
    if (comptime !mk.build_enabled) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]usize{ 0, 1, 31, 63, 64, 65, 1023, 4097, 65536 }) |len| {
        const buf = try gpa.alloc(u8, len);
        defer gpa.free(buf);
        for (buf, 0..) |*b, idx| b.* = @truncate((idx *% 131) ^ (idx >> 3));

        const got_crc = mk.computeCrc32(buf);
        const ref_crc = c.mk_crc32(if (buf.len > 0) buf.ptr else null, buf.len);
        try testing.expectEqual(ref_crc, got_crc);

        const got_sha = mk.computeSha256Hex(buf);
        var dig: [32]u8 = undefined;
        c.mk_sha256(if (buf.len > 0) buf.ptr else null, buf.len, &dig);
        var ref_hex: [65]u8 = @splat(0);
        c.mk_hex_encode(&dig, 32, &ref_hex);
        try testing.expectEqualStrings(ref_hex[0..64], &got_sha);
    }
}

test "mongrelkv: bit-exact lossless full-layer BF16 parity vs <mongrelkv.h> and quantized/RoPE/SWA refusals" {
    if (comptime !mk.build_enabled) return error.SkipZigTest;
    const gpa = testing.allocator;
    var diag: mk.Diag = .{};

    const n_tok: u32 = 9;
    const n_kvh: u16 = 2;
    const hd: u16 = 64;
    const elems: usize = @as(usize, n_tok) * n_kvh * hd;

    const k_src = try gpa.alloc(f32, elems);
    defer gpa.free(k_src);
    const v_src = try gpa.alloc(f32, elems);
    defer gpa.free(v_src);
    for (0..elems) |i| {
        const f: f32 = @floatFromInt(@as(i32, @intCast(i % 97)) - 48);
        k_src[i] = f * 0.0625 + @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.5;
        v_src[i] = -f * 0.03125 + @cos(@as(f32, @floatFromInt(i)) * 0.19) * 0.5;
    }

    const spec_g4: mk.Gemma4Spec = .{
        .n_layers = 24,
        .global_kv_heads = n_kvh,
        .sliding_kv_heads = n_kvh,
        .global_head_dim = hd,
        .sliding_head_dim = hd,
        .global_rope_dim = 32,
        .global_rope_theta = 1_000_000.0,
        .context = 4096,
        .is_global_fn = isGemma4Global,
    };

    // 1. Full 24-layer (all SWA + global, uncovered_swa == 0, delta_pos == 0) v1 and v2 BF16 bit-exact parity.
    for ([_]u16{ c.MK_MKKV_VERSION_V1, c.MK_MKKV_VERSION_V2 }) |ver| {
        var enc_layers: [24]mk.MkkvLayer = undefined;
        for (0..24) |lid| {
            enc_layers[lid] = .{
                .layer_id = @intCast(lid),
                .head_dim = hd,
                .is_global = isGemma4Global(@intCast(lid)),
                .quant = c.MK_MKKV_QUANT_BF16,
                .k_f32 = k_src,
                .v_f32 = v_src,
            };
        }
        const syn_page: mk.MkkvPage = .{
            .version = ver,
            .scope = c.MK_SCOPE_FULL_0_23,
            .n_kv_heads = n_kvh,
            .n_tokens = n_tok,
            .layers = &enc_layers,
        };
        const wire = try mk.encodeMkkv(gpa, &syn_page, false, &diag);
        defer gpa.free(wire);
        const b64 = try encodeBase64Alloc(gpa, wire);
        defer gpa.free(b64);

        // Non-zero pos_offset / delta_pos fails closed with RopeForbidden.
        try testing.expectError(error.RopeForbidden, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{
            .page_b64 = b64,
            .pos_offset = 37,
            .expected_crc32 = mk.computeCrc32(wire),
            .expected_sha256_hex = &mk.computeSha256Hex(wire),
        }, &diag));

        var staged = try mk.loadAndStage(gpa, .{ .allow_inline = true }, .{
            .page_b64 = b64,
            .pos_offset = 0,
            .expected_crc32 = mk.computeCrc32(wire),
            .expected_sha256_hex = &mk.computeSha256Hex(wire),
        }, &diag);
        defer staged.deinit(gpa);
        for (staged.payload.mkkv.layers) |l| {
            try testing.expectEqual(@as(usize, 0), l.k_f32.len);
            try testing.expectEqual(@as(usize, 0), l.v_f32.len);
            try testing.expect(l.k_wire.len > 0 and l.v_wire.len > 0);
        }

        var hyd = try mk.stageGemma4Mkkv(gpa, &staged, spec_g4, &diag);
        defer hyd.deinit(gpa);

        var c_page: c.mk_mkkv_page_t = .{};
        try testing.expectEqual(c.MK_OK, c.mk_mkkv_parse(wire.ptr, wire.len, 0, &c_page));
        defer c.mk_mkkv_page_free(&c_page);

        const ref_k = try gpa.alloc(f32, elems);
        defer gpa.free(ref_k);
        const ref_v = try gpa.alloc(f32, elems);
        defer gpa.free(ref_v);
        const ref_k_bf = try gpa.alloc(u16, elems);
        defer gpa.free(ref_k_bf);
        const ref_v_bf = try gpa.alloc(u16, elems);
        defer gpa.free(ref_v_bf);

        for (0..24) |li| {
            try testing.expectEqual(c.MK_OK, c.mk_mkkv_dequantize_layer(&c_page, li, ref_k.ptr, ref_v.ptr, elems));
            try refF32ToBf16Slice(ref_k, ref_k_bf);
            try refF32ToBf16Slice(ref_v, ref_v_bf);
            try testing.expectEqualSlices(u16, ref_k_bf, hyd.layers[li].k_bf16);
            try testing.expectEqualSlices(u16, ref_v_bf, hyd.layers[li].v_bf16);
        }

        // Direct `stageGemma4MkkvInto` sub-range slicing (`row_start = 3, row_count = 5`) bit-exact parity.
        const sub_start: u32 = 3;
        const sub_count: u32 = 5;
        const sub_elems = @as(usize, sub_count) * n_kvh * hd;
        const flat = try gpa.alloc(u16, 24 * 2 * sub_elems);
        defer gpa.free(flat);
        var tgts: [24]mk.Gemma4LayerTarget = undefined;
        for (0..24) |li| {
            tgts[li] = .{
                .layer_id = @intCast(li),
                .row_start = sub_start,
                .row_count = sub_count,
                .k_bf16 = flat[(li * 2) * sub_elems ..][0..sub_elems],
                .v_bf16 = flat[(li * 2 + 1) * sub_elems ..][0..sub_elems],
            };
        }
        try mk.stageGemma4MkkvInto(gpa, &staged, spec_g4, &tgts, &diag);
        const start_el = @as(usize, sub_start) * n_kvh * hd;
        for (0..24) |li| {
            try testing.expectEqualSlices(u16, hyd.layers[li].k_bf16[start_el..][0..sub_elems], tgts[li].k_bf16);
            try testing.expectEqualSlices(u16, hyd.layers[li].v_bf16[start_el..][0..sub_elems], tgts[li].v_bf16);
        }
    }

    // 2. Quantized MKKV (INT8_G32, INT4_G32, mixed v2) refused by BOTH encodeMkkv and loadAndStage.
    const g_lids = [_]u16{ 5, 11, 17, 23 };
    const QCase = struct { version: u16, quants: [4]c.mk_mkkv_quant_t };
    const qcases = [_]QCase{
        .{ .version = c.MK_MKKV_VERSION_V1, .quants = .{ c.MK_MKKV_QUANT_INT8_G32, c.MK_MKKV_QUANT_INT8_G32, c.MK_MKKV_QUANT_INT8_G32, c.MK_MKKV_QUANT_INT8_G32 } },
        .{ .version = c.MK_MKKV_VERSION_V1, .quants = .{ c.MK_MKKV_QUANT_INT4_G32, c.MK_MKKV_QUANT_INT4_G32, c.MK_MKKV_QUANT_INT4_G32, c.MK_MKKV_QUANT_INT4_G32 } },
        .{ .version = c.MK_MKKV_VERSION_V2, .quants = .{ c.MK_MKKV_QUANT_INT4_G32, c.MK_MKKV_QUANT_INT8_G32, c.MK_MKKV_QUANT_BF16, c.MK_MKKV_QUANT_INT8_G32 } },
    };
    for (qcases) |qc| {
        var enc_layers: [4]mk.MkkvLayer = undefined;
        var c_layers: [4]c.mk_mkkv_layer_input_t = undefined;
        for (g_lids, 0..) |lid, i| {
            enc_layers[i] = .{ .layer_id = lid, .head_dim = hd, .is_global = true, .quant = qc.quants[i], .k_f32 = k_src, .v_f32 = v_src };
            c_layers[i] = .{ .layer_id = lid, .head_dim = hd, .is_global = 1, .quant = qc.quants[i], .k_f32 = k_src.ptr, .v_f32 = v_src.ptr };
        }
        const syn_page: mk.MkkvPage = .{ .version = qc.version, .scope = 4, .n_kv_heads = n_kvh, .n_tokens = n_tok, .layers = &enc_layers };
        try testing.expectError(error.UnsupportedQuantization, mk.encodeMkkv(gpa, &syn_page, false, &diag));

        // Build canonical C quantized wire bytes and verify loadAndStage refuses them with UnsupportedQuantization.
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        const st = if (qc.version == c.MK_MKKV_VERSION_V1)
            c.mk_mkkv_encode_v1(4, qc.quants[0], n_tok, n_kvh, &c_layers, 4, 0, &raw_ptr, &raw_len)
        else
            c.mk_mkkv_encode_v2(4, n_tok, n_kvh, &c_layers, 4, 0, &raw_ptr, &raw_len);
        try testing.expectEqual(c.MK_OK, st);
        defer c.mk_free(raw_ptr.?);
        const wire = raw_ptr.?[0..raw_len];
        const b64 = try encodeBase64Alloc(gpa, wire);
        defer gpa.free(b64);
        try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{
            .page_b64 = b64,
            .expected_crc32 = mk.computeCrc32(wire),
            .expected_sha256_hex = &mk.computeSha256Hex(wire),
        }, &diag));
    }

    // 3. Global-only BF16 page (4 of 24 layers, uncovered_swa = 20 > 0) fails closed on Gemma 4 staging.
    {
        var enc_layers: [4]mk.MkkvLayer = undefined;
        for (g_lids, 0..) |lid, i| {
            enc_layers[i] = .{ .layer_id = lid, .head_dim = hd, .is_global = true, .quant = c.MK_MKKV_QUANT_BF16, .k_f32 = k_src, .v_f32 = v_src };
        }
        const sparse_page: mk.MkkvPage = .{ .version = c.MK_MKKV_VERSION_V1, .scope = 4, .n_kv_heads = n_kvh, .n_tokens = n_tok, .layers = &enc_layers };
        const wire = try mk.encodeMkkv(gpa, &sparse_page, false, &diag);
        defer gpa.free(wire);
        const b64 = try encodeBase64Alloc(gpa, wire);
        defer gpa.free(b64);
        var staged = try mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = b64 }, &diag);
        defer staged.deinit(gpa);
        try testing.expectError(error.GeometryMismatch, mk.stageGemma4Mkkv(gpa, &staged, spec_g4, &diag));
    }
}

//! MHSP/CHSP lossless admission refusals, C codec sanity, and damaged/non-finite MKKV negative tests.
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

fn isQwen4Qsa(lid: u32) bool {
    return lid == 0 or lid == 2;
}

test "mongrelkv: lossless admission refuses MHSP/CHSP F16 and Q8_0 while C codec decodes" {
    if (comptime !mk.build_enabled) return error.SkipZigTest;
    const gpa = testing.allocator;
    var diag: mk.Diag = .{};

    // 1. MHSP parity across kv_type=F16 (0) and kv_type=Q8_0 (1).
    const n_pos: u32 = 8;
    const n_layers: u32 = 4;
    const kvh: u32 = 2;
    const hdim: u32 = 64;
    const idx_hd: u32 = 16;
    const idx_kpool: u32 = 2;
    const hidden: u32 = 32;
    const hc: u32 = 2;
    const gdn_nk: u32 = 2;
    const gdn_nv: u32 = 4;
    const gdn_dk: u32 = 16;
    const gdn_dv: u32 = 16;
    const gdn_dconv: u32 = 4;
    const ple_k: u32 = 3;
    const ple_ng: u32 = 2;
    const vocab: u32 = 1000;
    const kv_elems: usize = @as(usize, n_pos) * kvh * hdim;

    const k_f32_src = try gpa.alloc(f32, kv_elems);
    defer gpa.free(k_f32_src);
    const v_f32_src = try gpa.alloc(f32, kv_elems);
    defer gpa.free(v_f32_src);
    for (0..kv_elems) |i| {
        k_f32_src[i] = @sin(@as(f32, @floatFromInt(i)) * 0.17) * 3.5;
        v_f32_src[i] = @cos(@as(f32, @floatFromInt(i)) * 0.23) * 2.75;
    }

    const conv_len: usize = (gdn_dconv - 1) * (2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv);
    const rec_len: usize = @as(usize, gdn_nv) * gdn_dv * gdn_dk;
    const ring_len: usize = 64 * idx_hd;
    const pool_len: usize = (n_pos / idx_kpool) * idx_hd;
    const ple_len: usize = (ple_k - 1) * ple_ng * hc * hidden;
    const conv_f = try gpa.alloc(f32, conv_len);
    defer gpa.free(conv_f);
    const rec_f = try gpa.alloc(f32, rec_len);
    defer gpa.free(rec_f);
    const ring_f = try gpa.alloc(f32, ring_len);
    defer gpa.free(ring_f);
    const pool_f = try gpa.alloc(f32, pool_len);
    defer gpa.free(pool_f);
    const ple_f = try gpa.alloc(f32, ple_len);
    defer gpa.free(ple_f);
    const nextn_f = try gpa.alloc(f32, hc * hidden);
    defer gpa.free(nextn_f);
    for (conv_f, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.11);
    for (rec_f, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i)) * 0.07);
    for (ring_f, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.13);
    for (pool_f, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i)) * 0.19);
    for (ple_f, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.29);
    @memset(nextn_f, 0.25);

    var tok_hist: [n_pos]i32 = undefined;
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    for (0..n_pos) |i| {
        tok_hist[i] = @intCast(10 + i * 3);
        var le: [4]u8 = undefined;
        std.mem.writeInt(u32, &le, @bitCast(tok_hist[i]), .little);
        sha.update(&le);
    }
    var psha: [32]u8 = undefined;
    sha.final(&psha);

    const wire_f16: u8 = 0;
    const wire_q8: u8 = 1;
    for ([_]u8{ wire_f16, wire_q8 }) |kv_type| {
        var k_wire: []u8 = undefined;
        var v_wire: []u8 = undefined;
        if (kv_type == wire_f16) {
            k_wire = try gpa.alloc(u8, kv_elems * 2);
            v_wire = try gpa.alloc(u8, kv_elems * 2);
            for (0..kv_elems) |i| {
                const kf: f16 = @floatCast(k_f32_src[i]);
                const vf: f16 = @floatCast(v_f32_src[i]);
                std.mem.writeInt(u16, k_wire[i * 2 ..][0..2], @bitCast(kf), .little);
                std.mem.writeInt(u16, v_wire[i * 2 ..][0..2], @bitCast(vf), .little);
            }
        } else {
            const n_blocks = kv_elems / 32;
            k_wire = try gpa.alloc(u8, n_blocks * 34);
            v_wire = try gpa.alloc(u8, n_blocks * 34);
            for (0..n_blocks) |b| {
                const ks: f16 = @floatCast(0.0625 * @as(f32, @floatFromInt((b % 7) + 1)));
                const vs: f16 = @floatCast(-0.03125 * @as(f32, @floatFromInt((b % 5) + 1)));
                std.mem.writeInt(u16, k_wire[b * 34 ..][0..2], @bitCast(ks), .little);
                std.mem.writeInt(u16, v_wire[b * 34 ..][0..2], @bitCast(vs), .little);
                for (0..32) |j| {
                    // Exercise full signed i8 range including -128 (valid in Q8_0!).
                    const qk: i8 = if (j == 0 and b == 0) -128 else @intCast(@as(i32, @intCast((b * 13 + j * 7) % 255)) - 127);
                    const qv: i8 = @intCast(@as(i32, @intCast((b * 11 + j * 5) % 255)) - 127);
                    k_wire[b * 34 + 2 + j] = @bitCast(qk);
                    v_wire[b * 34 + 2 + j] = @bitCast(qv);
                }
            }
        }
        defer gpa.free(k_wire);
        defer gpa.free(v_wire);

        var mlayers: [n_layers]mk.MhspLayer = undefined;
        for (0..n_layers) |li| {
            if (isQwen4Qsa(@intCast(li))) {
                mlayers[li] = .{
                    .row = .{
                        .layer_id = @intCast(li),
                        .layer_type = c.MK_MHSP_LAYER_TYPE_QSA,
                        .presence = c.MK_MHSP_PRESENCE_KV | c.MK_MHSP_PRESENCE_INDEXER,
                        .pool_stride = idx_kpool,
                        .n_pool = n_pos / idx_kpool,
                    },
                    .k_bytes = k_wire,
                    .v_bytes = v_wire,
                    .indexer_ring = ring_f,
                    .indexer_pooled_keys = pool_f,
                };
            } else {
                mlayers[li] = .{
                    .row = .{
                        .layer_id = @intCast(li),
                        .layer_type = c.MK_MHSP_LAYER_TYPE_GDN,
                        .presence = c.MK_MHSP_PRESENCE_CONV | c.MK_MHSP_PRESENCE_GDN,
                        .pool_stride = 1,
                        .n_pool = n_pos,
                    },
                    .gdn_conv_state = conv_f,
                    .gdn_state = rec_f,
                };
            }
        }
        const mpage: mk.MhspPage = .{
            .envelope = .{ .n_pos = n_pos, .tmax = 64, .prefix_token_sha256 = psha },
            .header = .{
                .hidden = hidden,
                .n_layers = n_layers,
                .n_qsa = 2,
                .n_gdn = 2,
                .n_kv_heads = kvh,
                .head_dim = hdim,
                .idx_hd = idx_hd,
                .idx_kpool = idx_kpool,
                .ple_index = 1,
                .hc = hc,
                .gdn_nk = gdn_nk,
                .gdn_nv = gdn_nv,
                .gdn_dk = gdn_dk,
                .gdn_dv = gdn_dv,
                .gdn_dconv = gdn_dconv,
                .ple_conv_k = ple_k,
                .ple_ngram = ple_ng,
                .vocab = vocab,
                .kv_type = kv_type,
            },
            .layers = &mlayers,
            .ple_conv = ple_f,
            .tok_hist = &tok_hist,
            .last_h_nextn = nextn_f,
        };
        try testing.expectError(error.UnsupportedQuantization, mk.encodeMhsp(gpa, &mpage, c.MK_RECURRENT_INT8_G32, &diag));
        var c_mlayers: [n_layers]c.mk_mhsp_layer_t = undefined;
        for (mlayers, 0..) |lr, li| {
            c_mlayers[li] = .{
                .row = lr.row,
                .k_bytes = if (lr.k_bytes.len > 0) lr.k_bytes.ptr else null,
                .v_bytes = if (lr.v_bytes.len > 0) lr.v_bytes.ptr else null,
                .kv_bytes_len = lr.k_bytes.len,
                .indexer_ring = if (lr.indexer_ring.len > 0) lr.indexer_ring.ptr else null,
                .indexer_ring_len = lr.indexer_ring.len,
                .indexer_pooled_keys = if (lr.indexer_pooled_keys.len > 0) lr.indexer_pooled_keys.ptr else null,
                .indexer_pooled_len = lr.indexer_pooled_keys.len,
                .gdn_conv_state = if (lr.gdn_conv_state.len > 0) lr.gdn_conv_state.ptr else null,
                .gdn_conv_len = lr.gdn_conv_state.len,
                .gdn_state = if (lr.gdn_state.len > 0) lr.gdn_state.ptr else null,
                .gdn_state_len = lr.gdn_state.len,
            };
        }
        var c_mpage: c.mk_mhsp_page_t = .{
            .envelope = mpage.envelope,
            .header = mpage.header,
            .layers = &c_mlayers,
            .n_layer_rows = n_layers,
            .ple_conv = ple_f.ptr,
            .ple_conv_len = ple_f.len,
            .tok_hist = &tok_hist,
            .tok_hist_len = tok_hist.len,
            .last_h_nextn = nextn_f.ptr,
            .last_h_nextn_len = nextn_f.len,
        };
        var mwire_ptr: ?[*]u8 = null;
        var mwire_len: usize = 0;
        try testing.expectEqual(c.MK_OK, c.mk_mhsp_encode(&c_mpage, c.MK_RECURRENT_INT8_G32, &mwire_ptr, &mwire_len));
        defer c.mk_free(mwire_ptr.?);
        const mwire = mwire_ptr.?[0..mwire_len];
        const mb64 = try encodeBase64Alloc(gpa, mwire);
        defer gpa.free(mb64);
        try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = mb64 }, &diag));

        var c_mhsp: c.mk_mhsp_page_t = .{};
        try testing.expectEqual(c.MK_OK, c.mk_mhsp_decode(mwire.ptr, mwire.len, &c_mhsp));
        defer c.mk_mhsp_page_free(&c_mhsp);
        try testing.expectEqual(n_pos, c_mhsp.envelope.n_pos);
        try testing.expectError(error.UnsupportedQuantization, mk.fast.hybridKvWireToBf16(k_wire, kv_type, kv_elems, @constCast(&[_]u16{0})[0..0]));

        // CHSP parity with exact same F16 / Q8_0 wire bytes.
        const m_heads: u32 = 4;
        const m_hd: u32 = 16;
        const groups: u32 = 2;
        const state_sz: u32 = 16;
        const conv_k: u32 = 4;
        const cd: usize = @as(usize, m_heads) * m_hd + 2 * @as(usize, groups) * state_sz;
        const ch_conv = try gpa.alloc(f32, (conv_k - 1) * cd);
        defer gpa.free(ch_conv);
        const ch_ssm = try gpa.alloc(f32, @as(usize, m_heads) * m_hd * state_sz);
        defer gpa.free(ch_ssm);
        const ch_lh = try gpa.alloc(f32, hidden);
        defer gpa.free(ch_lh);
        for (ch_conv, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.31);
        for (ch_ssm, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i)) * 0.21);
        @memset(ch_lh, 0.5);

        var c_ml = [_]mk.ChspMambaLayer{
            .{ .conv_state = ch_conv, .ssm_state = ch_ssm },
            .{ .conv_state = ch_conv, .ssm_state = ch_ssm },
        };
        var c_al = [_]mk.ChspAttnLayer{
            .{ .k_bytes = k_wire, .v_bytes = v_wire },
            .{ .k_bytes = k_wire, .v_bytes = v_wire },
        };
        const kinds = [_]mk.NemotronLayerKind{ .mamba, .attention, .mamba, .attention };
        const cpage: mk.ChspPage = .{
            .envelope = .{ .n_pos = n_pos, .tmax = 64 },
            .header = .{
                .hidden = hidden,
                .n_mamba = 2,
                .n_attn = 2,
                .n_heads = 4,
                .n_kv_heads = kvh,
                .head_dim = hdim,
                .rope_dim = 0,
                .ssm_conv_kernel = conv_k,
                .ssm_inner_size = m_heads * m_hd,
                .ssm_n_groups = groups,
                .ssm_state_size = state_sz,
                .ssm_n_heads = m_heads,
                .ssm_head_dim = m_hd,
                .kv_type = kv_type,
                .last_hidden_valid = 1,
            },
            .position_contract = @constCast("pure_nope"),
            .layer_pattern = @constCast("MAMA"),
            .mamba_layers = &c_ml,
            .attn_layers = &c_al,
            .last_hidden = ch_lh,
        };
        try testing.expectError(error.UnsupportedQuantization, mk.encodeChsp(gpa, &cpage, c.MK_RECURRENT_BF16, &diag));
        var c_cmamba = [_]c.mk_chsp_mamba_layer_t{
            .{ .conv_state = ch_conv.ptr, .conv_len = ch_conv.len, .ssm_state = ch_ssm.ptr, .ssm_len = ch_ssm.len },
            .{ .conv_state = ch_conv.ptr, .conv_len = ch_conv.len, .ssm_state = ch_ssm.ptr, .ssm_len = ch_ssm.len },
        };
        var c_cattn = [_]c.mk_chsp_attn_layer_t{
            .{ .k_bytes = k_wire.ptr, .v_bytes = v_wire.ptr, .kv_bytes_len = k_wire.len },
            .{ .k_bytes = k_wire.ptr, .v_bytes = v_wire.ptr, .kv_bytes_len = k_wire.len },
        };
        var c_cpage: c.mk_chsp_page_t = .{
            .envelope = cpage.envelope,
            .header = cpage.header,
            .mamba_layers = &c_cmamba,
            .n_mamba_layers = 2,
            .attn_layers = &c_cattn,
            .n_attn_layers = 2,
            .last_hidden = ch_lh.ptr,
            .last_hidden_len = ch_lh.len,
        };
        c_cpage.header.position_contract = @constCast("pure_nope");
        c_cpage.header.position_contract_len = 9;
        c_cpage.header.layer_pattern = @constCast("MAMA");
        c_cpage.header.layer_pattern_len = 4;
        var cwire_ptr: ?[*]u8 = null;
        var cwire_len: usize = 0;
        try testing.expectEqual(c.MK_OK, c.mk_chsp_encode(&c_cpage, c.MK_RECURRENT_BF16, &cwire_ptr, &cwire_len));
        defer c.mk_free(cwire_ptr.?);
        const cwire = cwire_ptr.?[0..cwire_len];
        const cb64 = try encodeBase64Alloc(gpa, cwire);
        defer gpa.free(cb64);
        try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = cb64 }, &diag));

        var c_chsp: c.mk_chsp_page_t = .{};
        try testing.expectEqual(c.MK_OK, c.mk_chsp_decode(cwire.ptr, cwire.len, &c_chsp));
        defer c.mk_chsp_page_free(&c_chsp);
        try testing.expectEqual(n_pos, c_chsp.envelope.n_pos);
        _ = kinds;
    }
}

test "mongrelkv: damaged and non-finite MKKV/MHSP/CHSP inputs fail closed on fast paths" {
    const gpa = testing.allocator;
    var diag: mk.Diag = .{};

    const n_tok: u32 = 2;
    const n_kvh: u16 = 2;
    const hd: u16 = 64;
    const elems: usize = @as(usize, n_tok) * n_kvh * hd;
    const kv = try gpa.alloc(f32, elems);
    defer gpa.free(kv);
    @memset(kv, 0.25);
    const g_lids = [_]u16{ 5, 11, 17, 23 };

    // 1. Non-finite FP32 in manually constructed MKKV pages (verified_finite=false) fails closed during staging.
    {
        const bad_f = try gpa.alloc(f32, elems);
        defer gpa.free(bad_f);
        @memset(bad_f, 0.25);
        bad_f[17] = std.math.nan(f32);
        const all_global = [_]bool{ true, true, true, true };
        var bad_layers: [4]mk.MkkvLayer = undefined;
        for (0..4) |i| {
            bad_layers[i] = .{ .layer_id = @intCast(i), .head_dim = hd, .is_global = true, .quant = c.MK_MKKV_QUANT_BF16, .k_f32 = bad_f, .v_f32 = kv };
        }
        const bad_staged: mk.StagedPage = .{
            .format = .mkkv,
            .payload = .{ .mkkv = .{ .version = 2, .scope = c.MK_SCOPE_GENERIC_GLOBAL, .n_kv_heads = n_kvh, .n_tokens = n_tok, .layers = &bad_layers } },
            .n_tokens = n_tok,
        };
        try testing.expectError(error.NumericInvalid, mk.stageGemma4Mkkv(gpa, &bad_staged, .{
            .n_layers = 4,
            .global_kv_heads = n_kvh,
            .global_head_dim = hd,
            .global_rope_dim = 32,
            .context = 64,
            .is_global_fn = isGemma4Global,
            .is_global_slice = &all_global,
        }, &diag));
    }

    // 2. F16 (wire tag 0) and Q8_0 (wire tag 1) rejected with UnsupportedQuantization by hybridKvWireToBf16.
    {
        var bad_f16: [32]u8 = @splat(0);
        std.mem.writeInt(u16, bad_f16[6..8], 0x7C00, .little); // F16 +Inf
        var dst: [16]u16 = undefined;
        try testing.expectError(error.UnsupportedQuantization, mk.fast.hybridKvWireToBf16(&bad_f16, 0, 16, &dst));

        var bad_q8: [34]u8 = @splat(0);
        std.mem.writeInt(u16, bad_q8[0..2], 0x7E00, .little); // F16 NaN scale
        var dst32: [32]u16 = undefined;
        try testing.expectError(error.UnsupportedQuantization, mk.fast.hybridKvWireToBf16(&bad_q8, 1, 32, &dst32));
    }

    // 3. Corrupt valid MKKV BF16 and C-encoded INT8/INT4 wire payloads fail closed on loadAndStage and encodeMkkv.
    if (comptime !mk.build_enabled) return error.SkipZigTest;
    for ([_]c.mk_mkkv_quant_t{ c.MK_MKKV_QUANT_BF16, c.MK_MKKV_QUANT_INT8_G32, c.MK_MKKV_QUANT_INT4_G32 }) |q| {
        var layers: [4]mk.MkkvLayer = undefined;
        var c_layers: [4]c.mk_mkkv_layer_input_t = undefined;
        for (g_lids, 0..) |lid, i| {
            layers[i] = .{ .layer_id = lid, .head_dim = hd, .is_global = true, .quant = q, .k_f32 = kv, .v_f32 = kv };
            c_layers[i] = .{ .layer_id = lid, .head_dim = hd, .is_global = 1, .quant = q, .k_f32 = kv.ptr, .v_f32 = kv.ptr };
        }
        const page: mk.MkkvPage = .{ .version = c.MK_MKKV_VERSION_V1, .scope = 4, .n_kv_heads = n_kvh, .n_tokens = n_tok, .layers = &layers };
        if (q != c.MK_MKKV_QUANT_BF16) {
            try testing.expectError(error.UnsupportedQuantization, mk.encodeMkkv(gpa, &page, false, &diag));
            var raw_ptr: ?[*]u8 = null;
            var raw_len: usize = 0;
            try testing.expectEqual(c.MK_OK, c.mk_mkkv_encode_v1(4, q, n_tok, n_kvh, &c_layers, 4, 0, &raw_ptr, &raw_len));
            defer c.mk_free(raw_ptr.?);
            const q_b64 = try encodeBase64Alloc(gpa, raw_ptr.?[0..raw_len]);
            defer gpa.free(q_b64);
            try testing.expectError(error.UnsupportedQuantization, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = q_b64 }, &diag));
            continue;
        }
        const wire = try mk.encodeMkkv(gpa, &page, false, &diag);
        defer gpa.free(wire);

        // CRC32 & SHA-256 mismatch fail closed.
        const b64_ok = try encodeBase64Alloc(gpa, wire);
        defer gpa.free(b64_ok);
        try testing.expectError(error.IntegrityMismatch, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{
            .page_b64 = b64_ok,
            .expected_crc32 = mk.computeCrc32(wire) ^ 1,
        }, &diag));
        var bad_sha = mk.computeSha256Hex(wire);
        bad_sha[0] = if (bad_sha[0] == 'a') 'b' else 'a';
        try testing.expectError(error.IntegrityMismatch, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{
            .page_b64 = b64_ok,
            .expected_sha256_hex = &bad_sha,
        }, &diag));

        // Truncated wire fails closed.
        const trunc_b64 = try encodeBase64Alloc(gpa, wire[0 .. wire.len - 1]);
        defer gpa.free(trunc_b64);
        try testing.expectError(error.WireInvalid, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = trunc_b64 }, &diag));

        // Trailing byte fails closed.
        const extra = try gpa.alloc(u8, wire.len + 1);
        defer gpa.free(extra);
        @memcpy(extra[0..wire.len], wire);
        extra[wire.len] = 0;
        const extra_b64 = try encodeBase64Alloc(gpa, extra);
        defer gpa.free(extra_b64);
        try testing.expectError(error.WireInvalid, mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = extra_b64 }, &diag));

        // Poison BF16 payload with NaN and verify loadAndStage fails closed.
        const poisoned = try gpa.dupe(u8, wire);
        defer gpa.free(poisoned);
        const first_payload = c.MK_MKKV_HEADER_BYTES + c.MK_MKKV_V1_LAYER_DESC_BYTES;
        std.mem.writeInt(u16, poisoned[first_payload..][0..2], 0x7FC0, .little); // BF16 NaN
        const poison_b64 = try encodeBase64Alloc(gpa, poisoned);
        defer gpa.free(poison_b64);
        const res = mk.loadAndStage(gpa, .{ .allow_inline = true }, .{ .page_b64 = poison_b64 }, &diag);
        try testing.expect(std.meta.isError(res));
    }
}

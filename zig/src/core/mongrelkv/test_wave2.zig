//! Wave 2 MongrelKV tests: scope_id=8, overlap/RoPE refusal, caches, and lossless BF16 admission.
const std = @import("std");
const mk = @import("mongrelkv");
const testing = std.testing;

fn isGemma4Global(lid: u32) bool {
    return (lid % 6) == 5;
}

fn fillPatternF32(buf: []f32, seed: u32) void {
    for (buf, 0..) |*v, i| {
        const x: f32 = @floatFromInt((i * 17 + seed * 31) % 97);
        v.* = (x - 48.0) * 0.015625;
    }
}

pub fn buildGenericGlobalMkkvWire(
    gpa: std.mem.Allocator,
    layer_ids: []const u32,
    quants: []const mk.c.mk_mkkv_quant_t,
    n_kv_heads: u16,
    head_dim: u16,
    n_tokens: u32,
    v2: bool,
) ![]u8 {
    const c = mk.c;
    const desc_bytes: usize = if (v2) c.MK_MKKV_V2_LAYER_DESC_BYTES else c.MK_MKKV_V1_LAYER_DESC_BYTES;
    const n_el: usize = @as(usize, n_tokens) * @as(usize, n_kv_heads) * @as(usize, head_dim);
    var total: usize = c.MK_MKKV_HEADER_BYTES;
    for (quants) |q| {
        const dlen: usize = switch (q) {
            c.MK_MKKV_QUANT_BF16 => n_el * 2,
            c.MK_MKKV_QUANT_INT8_G32 => n_el,
            c.MK_MKKV_QUANT_INT4_G32 => n_el / 2,
            else => unreachable,
        };
        const slen: usize = if (q == c.MK_MKKV_QUANT_BF16) 0 else (n_el / 32) * 2;
        total += desc_bytes + 2 * dlen + 2 * slen;
    }

    const out = try gpa.alloc(u8, total);
    errdefer gpa.free(out);
    @memset(out, 0);
    @memcpy(out[0..4], "MKKV");
    std.mem.writeInt(u16, out[4..6], if (v2) c.MK_MKKV_VERSION_V2 else c.MK_MKKV_VERSION_V1, .little);
    out[6] = @intCast(c.MK_SCOPE_GENERIC_GLOBAL);
    out[7] = if (v2) c.MK_MKKV_QUANT_MIXED_V2 else @intCast(quants[0]);
    const hdr_gs: u16 = if (!v2 and quants[0] != c.MK_MKKV_QUANT_BF16) c.MK_MKKV_GROUP_SIZE else 0;
    std.mem.writeInt(u16, out[8..10], hdr_gs, .little);
    std.mem.writeInt(u16, out[10..12], n_kv_heads, .little);
    std.mem.writeInt(u32, out[12..16], n_tokens, .little);
    std.mem.writeInt(u16, out[16..18], @intCast(layer_ids.len), .little);
    std.mem.writeInt(u16, out[18..20], 0, .little);

    var pos: usize = c.MK_MKKV_HEADER_BYTES;
    for (layer_ids, quants) |lid, q| {
        const dlen: usize = switch (q) {
            c.MK_MKKV_QUANT_BF16 => n_el * 2,
            c.MK_MKKV_QUANT_INT8_G32 => n_el,
            c.MK_MKKV_QUANT_INT4_G32 => n_el / 2,
            else => unreachable,
        };
        const slen: usize = if (q == c.MK_MKKV_QUANT_BF16) 0 else (n_el / 32) * 2;
        std.mem.writeInt(u16, out[pos..][0..2], @intCast(lid), .little);
        std.mem.writeInt(u16, out[pos + 2 ..][0..2], head_dim, .little);
        if (v2) {
            out[pos + 4] = switch (q) {
                c.MK_MKKV_QUANT_BF16 => 1,
                c.MK_MKKV_QUANT_INT8_G32 => 2,
                c.MK_MKKV_QUANT_INT4_G32 => 3,
                else => unreachable,
            };
            out[pos + 5] = if (q == c.MK_MKKV_QUANT_BF16) 0 else @intCast(c.MK_MKKV_GROUP_SIZE);
            std.mem.writeInt(u32, out[pos + 8 ..][0..4], @intCast(dlen), .little);
            std.mem.writeInt(u32, out[pos + 12 ..][0..4], @intCast(dlen), .little);
            std.mem.writeInt(u32, out[pos + 16 ..][0..4], @intCast(slen), .little);
            std.mem.writeInt(u32, out[pos + 20 ..][0..4], @intCast(slen), .little);
        } else {
            out[pos + 4] = 1;
            out[pos + 5] = 0;
            std.mem.writeInt(u32, out[pos + 6 ..][0..4], @intCast(dlen), .little);
            std.mem.writeInt(u32, out[pos + 10 ..][0..4], @intCast(dlen), .little);
            std.mem.writeInt(u32, out[pos + 14 ..][0..4], @intCast(slen), .little);
            std.mem.writeInt(u32, out[pos + 18 ..][0..4], @intCast(slen), .little);
        }
        pos += desc_bytes;
        const k_dst = out[pos..][0..dlen];
        pos += dlen;
        const v_dst = out[pos..][0..dlen];
        pos += dlen;
        const ks_dst = out[pos..][0..slen];
        pos += slen;
        const vs_dst = out[pos..][0..slen];
        pos += slen;
        if (q == c.MK_MKKV_QUANT_BF16) {
            const kf = try gpa.alloc(f32, n_el);
            defer gpa.free(kf);
            const vf = try gpa.alloc(f32, n_el);
            defer gpa.free(vf);
            fillPatternF32(kf, lid * 2 + 1);
            fillPatternF32(vf, lid * 2 + 2);
            for (0..n_el) |i| {
                std.mem.writeInt(u16, k_dst[i * 2 ..][0..2], try mk.f32ToBf16Finite(kf[i]), .little);
                std.mem.writeInt(u16, v_dst[i * 2 ..][0..2], try mk.f32ToBf16Finite(vf[i]), .little);
            }
        } else {
            var g: usize = 0;
            while (g * 2 < slen) : (g += 1) {
                std.mem.writeInt(u16, ks_dst[g * 2 ..][0..2], 0x3C00, .little);
                std.mem.writeInt(u16, vs_dst[g * 2 ..][0..2], 0x3C00, .little);
            }
        }
    }
    return out;
}

fn buildGenericGlobalBf16Staged(
    gpa: std.mem.Allocator,
    layer_ids: []const u32,
    n_kv_heads: u16,
    head_dim: u16,
    n_tokens: u32,
    pos_offset: u32,
    captured_origin: u32,
    v2: bool,
) !mk.StagedPage {
    const quants = try gpa.alloc(mk.c.mk_mkkv_quant_t, layer_ids.len);
    defer gpa.free(quants);
    @memset(quants, mk.c.MK_MKKV_QUANT_BF16);
    const raw = try buildGenericGlobalMkkvWire(gpa, layer_ids, quants, n_kv_heads, head_dim, n_tokens, v2);
    errdefer gpa.free(raw);

    const layers = try gpa.alloc(mk.MkkvLayer, layer_ids.len);
    errdefer gpa.free(layers);
    const desc_bytes: usize = if (v2) mk.c.MK_MKKV_V2_LAYER_DESC_BYTES else mk.c.MK_MKKV_V1_LAYER_DESC_BYTES;
    const dlen: usize = @as(usize, n_tokens) * @as(usize, n_kv_heads) * @as(usize, head_dim) * 2;
    var pos: usize = mk.c.MK_MKKV_HEADER_BYTES;
    for (layer_ids, 0..) |lid, i| {
        pos += desc_bytes;
        const k_wire = raw[pos..][0..dlen];
        pos += dlen;
        const v_wire = raw[pos..][0..dlen];
        pos += dlen;
        layers[i] = .{
            .layer_id = lid,
            .head_dim = head_dim,
            .is_global = true,
            .quant = mk.c.MK_MKKV_QUANT_BF16,
            .k_wire = k_wire,
            .v_wire = v_wire,
        };
    }
    return .{
        .format = .mkkv,
        .payload = .{ .mkkv = .{
            .version = if (v2) mk.c.MK_MKKV_VERSION_V2 else mk.c.MK_MKKV_VERSION_V1,
            .scope = mk.c.MK_SCOPE_GENERIC_GLOBAL,
            .n_kv_heads = n_kv_heads,
            .n_tokens = n_tokens,
            .captured_token_origin = captured_origin,
            .has_local_swa_layers = false,
            .is_sparse_global_only = true,
            .verified_wire_finite = true,
            .raw_wire = raw,
            .layers = layers,
        } },
        .pos_offset = pos_offset,
        .captured_token_origin = captured_origin,
        .n_tokens = n_tokens,
        .is_sparse_global_only = true,
    };
}

test "mongrelkv: scope_id=8 generic_global v1/v2 BF16 metadata, full-layer coverage, and uncovered_swa refusal" {
    const gpa = testing.allocator;
    var diag: mk.Diag = .{};

    // Gemma 4 26B-A4B (30 layers): global-only scope_id=8 omits 25 SWA layers -> metadata parses, staging fails closed.
    const g30_ids = [_]u32{ 5, 11, 17, 23, 29 };
    const g30_bf16: [5]mk.c.mk_mkkv_quant_t = @splat(mk.c.MK_MKKV_QUANT_BF16);
    const raw_v2 = try buildGenericGlobalMkkvWire(gpa, &g30_ids, &g30_bf16, 2, 512, 8, true);
    defer gpa.free(raw_v2);

    var meta = try mk.parseMkkvMetadata(raw_v2, &diag);
    defer meta.deinit(gpa);
    try testing.expectEqual(mk.Format.mkkv, meta.format);
    try testing.expectEqual(@as(u32, 8), meta.n_tokens);
    try testing.expectEqual(@as(u32, 5), meta.n_layers);
    try testing.expectEqual(mk.c.MK_SCOPE_GENERIC_GLOBAL, meta.mkkv_scope);
    try testing.expect(meta.is_sparse_global_only);
    try testing.expect(!meta.has_local_swa_layers);

    var staged = try buildGenericGlobalBf16Staged(gpa, &g30_ids, 2, 512, 8, 4, 4, true);
    defer staged.deinit(gpa);

    const spec30: mk.Gemma4Spec = .{
        .n_layers = 30,
        .global_kv_heads = 2,
        .global_head_dim = 512,
        .global_rope_dim = 128,
        .global_rope_theta = 1_000_000.0,
        .context = 4096,
        .k_eq_v = true,
        .is_global_fn = isGemma4Global,
    };
    // Uncovered SWA layers (25 > 0) must fail closed under zero-lossy import.
    try testing.expectError(error.GeometryMismatch, mk.validateGemma4Mkkv(gpa, &staged, spec30, &diag));

    // Complete all-global 5-layer model (uncovered_swa == 0, delta_pos == 0) succeeds cleanly.
    const all_g5_ids = [_]u32{ 0, 1, 2, 3, 4 };
    const all_g5_mask: [5]bool = @splat(true);
    var staged_allg = try buildGenericGlobalBf16Staged(gpa, &all_g5_ids, 2, 512, 8, 4, 4, true);
    defer staged_allg.deinit(gpa);
    const spec_allg5: mk.Gemma4Spec = .{
        .n_layers = 5,
        .global_kv_heads = 2,
        .global_head_dim = 512,
        .global_rope_dim = 128,
        .global_rope_theta = 1_000_000.0,
        .context = 4096,
        .is_global_fn = isGemma4Global,
        .is_global_slice = &all_g5_mask,
    };
    const val_allg = try mk.validateGemma4Mkkv(gpa, &staged_allg, spec_allg5, &diag);
    try testing.expectEqual(@as(u32, 8), val_allg.n_tokens);
    try testing.expectEqual(@as(i64, 0), val_allg.delta_pos);

    // v_only=true fails closed.
    var spec_vonly = spec_allg5;
    spec_vonly.v_only = true;
    try testing.expectError(error.UnsupportedArchitecture, mk.validateGemma4Mkkv(gpa, &staged_allg, spec_vonly, &diag));

    // Non-zero delta_pos fails closed under lossless KV import.
    var staged_shift = staged_allg;
    staged_shift.pos_offset = 5;
    try testing.expectError(error.RopeForbidden, mk.validateGemma4Mkkv(gpa, &staged_shift, spec_allg5, &diag));

    // Full 6-layer SWA+global BF16 page (uncovered_swa == 0, pos_offset == 0) succeeds; dropping 1 SWA layer fails.
    {
        const n_tok: u32 = 4;
        const n_kvh: u32 = 2;
        const g_hd: u32 = 512;
        const s_hd: u32 = 256;
        const gk = try gpa.alloc(u8, @as(usize, n_tok) * n_kvh * g_hd * 2);
        defer gpa.free(gk);
        const sk = try gpa.alloc(u8, @as(usize, n_tok) * n_kvh * s_hd * 2);
        defer gpa.free(sk);
        @memset(gk, 0);
        @memset(sk, 0);
        var full6: [6]mk.MkkvLayer = undefined;
        for (0..6) |lid| {
            const is_g = isGemma4Global(@intCast(lid));
            full6[lid] = .{
                .layer_id = @intCast(lid),
                .head_dim = if (is_g) g_hd else s_hd,
                .is_global = is_g,
                .quant = mk.c.MK_MKKV_QUANT_BF16,
                .k_wire = if (is_g) gk else sk,
                .v_wire = if (is_g) gk else sk,
            };
        }
        const spec6_full: mk.Gemma4Spec = .{
            .n_layers = 6,
            .global_kv_heads = n_kvh,
            .sliding_kv_heads = n_kvh,
            .global_head_dim = g_hd,
            .sliding_head_dim = s_hd,
            .context = 4096,
            .is_global_fn = isGemma4Global,
        };
        const full_staged: mk.StagedPage = .{
            .format = .mkkv,
            .payload = .{ .mkkv = .{
                .version = mk.c.MK_MKKV_VERSION_V2,
                .scope = mk.c.MK_SCOPE_FULL_0_23,
                .n_kv_heads = n_kvh,
                .n_tokens = n_tok,
                .has_local_swa_layers = true,
                .verified_wire_finite = true,
                .layers = &full6,
            } },
            .n_tokens = n_tok,
        };
        const val_full = try mk.validateGemma4Mkkv(gpa, &full_staged, spec6_full, &diag);
        try testing.expectEqual(@as(u32, 4), val_full.n_tokens);
        try testing.expectEqual(@as(i64, 0), val_full.delta_pos);

        // Missing even one SWA layer (layers 1..5 -> uncovered_swa == 1) fails closed.
        var missing_one = full_staged;
        missing_one.payload.mkkv.layers = full6[1..];
        try testing.expectError(error.GeometryMismatch, mk.validateGemma4Mkkv(gpa, &missing_one, spec6_full, &diag));

        // Mismatched sliding_kv_heads or sliding_head_dim fails closed.
        var bad_shd = spec6_full;
        bad_shd.sliding_head_dim = 128;
        try testing.expectError(error.GeometryMismatch, mk.validateGemma4Mkkv(gpa, &full_staged, bad_shd, &diag));
        var bad_skvh = spec6_full;
        bad_skvh.sliding_kv_heads = 8;
        try testing.expectError(error.GeometryMismatch, mk.validateGemma4Mkkv(gpa, &full_staged, bad_skvh, &diag));
    }

    // Gemma 4 31B (60 layers): global-only v1 BF16 omits 50 SWA layers -> fails closed with GeometryMismatch.
    const g60_ids = [_]u32{ 5, 11, 17, 23, 29, 35, 41, 47, 53, 59 };
    const g60_bf16: [10]mk.c.mk_mkkv_quant_t = @splat(mk.c.MK_MKKV_QUANT_BF16);
    const raw60 = try buildGenericGlobalMkkvWire(gpa, &g60_ids, &g60_bf16, 1, 512, 4, false);
    defer gpa.free(raw60);
    var meta60 = try mk.parseMkkvMetadata(raw60, &diag);
    defer meta60.deinit(gpa);
    try testing.expectEqual(@as(u32, 10), meta60.n_layers);

    var staged60 = try buildGenericGlobalBf16Staged(gpa, &g60_ids, 1, 512, 4, 0, 0, false);
    defer staged60.deinit(gpa);
    const spec60: mk.Gemma4Spec = .{
        .n_layers = 60,
        .global_kv_heads = 1,
        .global_head_dim = 512,
        .global_rope_dim = 128,
        .global_rope_theta = 1_000_000.0,
        .context = 4096,
        .k_eq_v = true,
        .is_global_fn = isGemma4Global,
    };
    try testing.expectError(error.GeometryMismatch, mk.validateGemma4Mkkv(gpa, &staged60, spec60, &diag));

    // Missing global layer fails closed.
    try testing.expectError(error.GeometryMismatch, mk.validateGemma4Mkkv(gpa, &staged, spec60, &diag));

    // SWA layer smuggled into scope_id=8 fails closed.
    const bad_swa_ids = [_]u32{ 4, 5, 11, 17, 23, 29 };
    var staged_bad = try buildGenericGlobalBf16Staged(gpa, &bad_swa_ids, 2, 512, 4, 0, 0, true);
    defer staged_bad.deinit(gpa);
    try testing.expectError(error.GeometryMismatch, mk.validateGemma4Mkkv(gpa, &staged_bad, spec30, &diag));

    // Non-ascending layer IDs in scope_id=8 wire bytes fail closed.
    const corrupt = try gpa.dupe(u8, raw_v2);
    defer gpa.free(corrupt);
    std.mem.writeInt(u16, corrupt[20..22], 11, .little);
    try testing.expectError(error.WireInvalid, mk.parseMkkvMetadata(corrupt, &diag));

    // Non-BF16 v1 and v2 quantizations fail closed with UnsupportedQuantization in default builds.
    for ([_]mk.c.mk_mkkv_quant_t{ mk.c.MK_MKKV_QUANT_INT8_G32, mk.c.MK_MKKV_QUANT_INT4_G32 }) |q| {
        const q_v1: [5]mk.c.mk_mkkv_quant_t = @splat(q);
        const w_v1 = try buildGenericGlobalMkkvWire(gpa, &g30_ids, &q_v1, 2, 512, 4, false);
        defer gpa.free(w_v1);
        try testing.expectError(error.UnsupportedQuantization, mk.parseMkkvMetadata(w_v1, &diag));

        const q_v2 = [_]mk.c.mk_mkkv_quant_t{
            mk.c.MK_MKKV_QUANT_BF16,
            q,
            mk.c.MK_MKKV_QUANT_BF16,
            mk.c.MK_MKKV_QUANT_BF16,
            mk.c.MK_MKKV_QUANT_BF16,
        };
        const w_v2 = try buildGenericGlobalMkkvWire(gpa, &g30_ids, &q_v2, 2, 512, 4, true);
        defer gpa.free(w_v2);
        try testing.expectError(error.UnsupportedQuantization, mk.parseMkkvMetadata(w_v2, &diag));
    }
}

test "mongrelkv: Issue 4 planMkkvOverlap & stageGemma4MkkvSlice enforce exact lossless slicing" {
    const gpa = testing.allocator;
    var diag: mk.Diag = .{};

    // Non-zero delta_pos (pos_offset=12 != captured_token_origin=5) fails closed with RopeForbidden.
    try testing.expectError(error.RopeForbidden, mk.planMkkvOverlap(12, 10, 5, 12, 1, true, &diag));

    // Left gap (local_len=8 < pos_offset=12) fails closed.
    try testing.expectError(error.InvalidRequest, mk.planMkkvOverlap(12, 10, 12, 8, 1, true, &diag));

    // Exact boundary (local_len=12 == pos_offset, delta_pos=0) -> full_load.
    const p_full = try mk.planMkkvOverlap(12, 10, 12, 12, 1, true, &diag);
    try testing.expectEqual(mk.MkkvOverlapKind.full_load, p_full.kind);
    try testing.expectEqual(@as(u32, 0), p_full.src_token_start);
    try testing.expectEqual(@as(u32, 12), p_full.dst_token_start);
    try testing.expectEqual(@as(u32, 10), p_full.load_tokens);
    try testing.expectEqual(@as(i64, 0), p_full.delta_pos);

    // Partial overlap (local_len=16 in (12, 22), delta_pos=0) -> partial_slice [4..10) -> dst [16..22).
    const p_part = try mk.planMkkvOverlap(12, 10, 12, 16, 1, true, &diag);
    try testing.expectEqual(mk.MkkvOverlapKind.partial_slice, p_part.kind);
    try testing.expectEqual(@as(u32, 4), p_part.src_token_start);
    try testing.expectEqual(@as(u32, 16), p_part.dst_token_start);
    try testing.expectEqual(@as(u32, 6), p_part.load_tokens);
    try testing.expectEqual(@as(u32, 22), p_part.end_token);
    try testing.expectEqual(@as(i64, 0), p_part.delta_pos);

    // Sub-block tail and already_covered checks.
    try testing.expectEqual(mk.MkkvOverlapKind.tail_prefill_only, (try mk.planMkkvOverlap(12, 10, 12, 16, 16, true, &diag)).kind);
    try testing.expectEqual(mk.MkkvOverlapKind.already_covered, (try mk.planMkkvOverlap(12, 10, 12, 22, 1, true, &diag)).kind);
    try testing.expectEqual(mk.MkkvOverlapKind.already_covered, (try mk.planMkkvOverlap(12, 10, 12, 28, 1, true, &diag)).kind);
    try testing.expectError(error.RopeForbidden, mk.planMkkvOverlap(12, 10, 12, 16, 1, false, &diag));

    // Uncovered SWA page (layers 0..4 absent on 6-layer SWA+global model) fails closed with GeometryMismatch.
    const g6_ids = [_]u32{5};
    var staged_uncovered = try buildGenericGlobalBf16Staged(gpa, &g6_ids, 2, 512, 10, 12, 12, true);
    defer staged_uncovered.deinit(gpa);

    const spec6: mk.Gemma4Spec = .{
        .n_layers = 6,
        .global_kv_heads = 2,
        .global_head_dim = 512,
        .global_rope_dim = 128,
        .global_rope_theta = 1_000_000.0,
        .context = 4096,
        .is_global_fn = isGemma4Global,
    };
    const row_elems: usize = 2 * 512;
    const full_k = try gpa.alloc(u16, 10 * row_elems);
    defer gpa.free(full_k);
    const full_v = try gpa.alloc(u16, 10 * row_elems);
    defer gpa.free(full_v);
    var full_t = [_]mk.Gemma4LayerTarget{.{ .layer_id = 5, .row_start = 0, .row_count = 10, .k_bf16 = full_k, .v_bf16 = full_v }};
    try testing.expectError(error.GeometryMismatch, mk.stageGemma4MkkvInto(gpa, &staged_uncovered, spec6, &full_t, &diag));
    try testing.expectError(error.GeometryMismatch, mk.stageGemma4MkkvSlice(gpa, &staged_uncovered, spec6, 16, 1, &diag));

    // Complete pure-global page performs exact BF16 partial-overlap slicing when delta_pos == 0.
    const g1_ids = [_]u32{0};
    var staged_global = try buildGenericGlobalBf16Staged(gpa, &g1_ids, 2, 512, 10, 12, 12, true);
    defer staged_global.deinit(gpa);
    const all_global = [_]bool{true};
    const spec_global: mk.Gemma4Spec = .{
        .n_layers = 1,
        .global_kv_heads = 2,
        .global_head_dim = 512,
        .global_rope_dim = 128,
        .global_rope_theta = 1_000_000.0,
        .context = 4096,
        .is_global_fn = isGemma4Global,
        .is_global_slice = &all_global,
    };
    var full_g = [_]mk.Gemma4LayerTarget{.{ .layer_id = 0, .row_start = 0, .row_count = 10, .k_bf16 = full_k, .v_bf16 = full_v }};
    try mk.stageGemma4MkkvInto(gpa, &staged_global, spec_global, &full_g, &diag);

    const slice_res = try mk.stageGemma4MkkvSlice(gpa, &staged_global, spec_global, 16, 1, &diag);
    var hyd = slice_res.hydration orelse return error.TestUnexpectedResult;
    defer hyd.deinit(gpa);
    try testing.expectEqual(mk.MkkvOverlapKind.partial_slice, slice_res.plan.kind);
    try testing.expectEqual(@as(u32, 4), slice_res.plan.src_token_start);
    try testing.expectEqual(@as(u32, 16), slice_res.plan.dst_token_start);
    try testing.expectEqual(@as(u32, 6), slice_res.plan.load_tokens);
    try testing.expectEqual(@as(i64, 0), slice_res.plan.delta_pos);
    try testing.expectEqualSlices(u16, full_k[4 * row_elems ..], hyd.layers[0].k_bf16);
    try testing.expectEqualSlices(u16, full_v[4 * row_elems ..], hyd.layers[0].v_bf16);

    var staged_shifted = staged_global;
    staged_shifted.captured_token_origin = 5;
    staged_shifted.payload.mkkv.captured_token_origin = 5;
    try testing.expectError(error.RopeForbidden, mk.stageGemma4MkkvInto(gpa, &staged_shifted, spec_global, &full_g, &diag));
    try testing.expectError(error.RopeForbidden, mk.stageGemma4MkkvSlice(gpa, &staged_shifted, spec_global, 16, 1, &diag));
}

test "mongrelkv: Issue 6 RuntimeCache pure-Zig LRU, policy digest, and immutable invalidation" {
    const gpa = testing.allocator;
    const raw_key = "pure-zig-hmac-key";
    var diag: mk.Diag = .{};
    const cfg: mk.Config = .{
        .hmac_key_raw = raw_key,
        .immutable_page_cache = true,
        .digest_cache_max_entries = 1,
        .immutable_cache_max_entries = 1,
    };
    var rc = try mk.RuntimeCache.init(gpa, cfg, &diag);
    defer rc.deinit();
    const eff = rc.applyToConfig(cfg);
    try testing.expectEqualStrings(raw_key, eff.cached_hmac_key.?);

    const sum1: mk.VerifiedSummary = .{ .format = .mkkv, .n_tokens = 4, .n_layers = 1, .n_kv_heads = 2, .crc32 = 11, .page_sha256 = @splat('a') };
    const sum2: mk.VerifiedSummary = .{ .format = .mkkv, .n_tokens = 8, .n_layers = 1, .n_kv_heads = 2, .crc32 = 22, .page_sha256 = @splat('b') };
    const dk1: mk.DigestKey = .{ .page_sha256 = @splat('a'), .crc32 = 11, .manifest_sha256 = @splat(0), .raw_sha256 = @splat(0), .has_manifest = false, .has_raw = false, .policy_digest = rc.policy_digest };
    const dk2: mk.DigestKey = .{ .page_sha256 = @splat('b'), .crc32 = 22, .manifest_sha256 = @splat(0), .raw_sha256 = @splat(0), .has_manifest = false, .has_raw = false, .policy_digest = rc.policy_digest };
    try rc.putDigest(dk1, &sum1);
    var got1 = (try rc.getDigest(gpa, dk1)) orelse return error.TestUnexpectedResult;
    defer got1.deinit(gpa);
    try testing.expectEqual(@as(u32, 11), got1.crc32);
    try rc.putDigest(dk2, &sum2);
    try testing.expect((try rc.getDigest(gpa, dk1)) == null);
    var got2 = (try rc.getDigest(gpa, dk2)) orelse return error.TestUnexpectedResult;
    defer got2.deinit(gpa);
    try testing.expectEqual(@as(u32, 22), got2.crc32);

    try rc.putImmutable("t1", "p.mkkv", "", &sum1);
    var imm = (try rc.getImmutable(gpa, "t1", "p.mkkv", "")) orelse return error.TestUnexpectedResult;
    defer imm.deinit(gpa);
    try testing.expectEqual(@as(u32, 4), imm.n_tokens);
    try testing.expect((try rc.getImmutable(gpa, "t2", "p.mkkv", "")) == null);
    rc.invalidateImmutableCache();
    try testing.expect((try rc.getImmutable(gpa, "t1", "p.mkkv", "")) == null);
}

fn dummyQsa(_: u32) bool {
    return false;
}

test "mongrelkv: Issue 7 lossless refusal guards & bounded refcounted HydratedCache isolation" {
    const gpa = testing.allocator;

    // 1. Refuse quantized MKKV INT8_G32 and INT4_G32 on checked & already_verified paths.
    var qbytes: [64]u8 = @splat(127);
    var q4bytes: [32]u8 = @splat(0x77);
    var scales: [4]u8 = undefined;
    std.mem.writeInt(u16, scales[0..2], 0x3C01, .little);
    std.mem.writeInt(u16, scales[2..4], 0x3C00, .little);
    var out_bf16: [64]u16 = undefined;
    try testing.expectError(error.UnsupportedQuantization, mk.fast_kernels.sliceMkkvWireRange(&qbytes, &scales, mk.c.MK_MKKV_QUANT_INT8_G32, 0, 64));
    try testing.expectError(error.UnsupportedQuantization, mk.fast_kernels.sliceMkkvWireRange(&q4bytes, &scales, mk.c.MK_MKKV_QUANT_INT4_G32, 0, 64));
    for ([_]bool{ false, true }) |already_verified| {
        try testing.expectError(error.UnsupportedQuantization, mk.fast_kernels.mkkvWireRangeToBf16(&qbytes, &scales, mk.c.MK_MKKV_QUANT_INT8_G32, 0, &out_bf16, already_verified));
        try testing.expectError(error.UnsupportedQuantization, mk.fast_kernels.mkkvWireRangeToBf16(&q4bytes, &scales, mk.c.MK_MKKV_QUANT_INT4_G32, 0, &out_bf16, already_verified));
    }

    // 2. Refuse hybrid F16 (wire tag 0) and Q8_0 (wire tag 1) imports; reject unknown kv_type as WireInvalid.
    const wire_f16: u8 = 0;
    const wire_q8: u8 = 1;
    var f16_wire: [4]u8 = undefined;
    std.mem.writeInt(u16, f16_wire[0..2], 0x3C00, .little);
    std.mem.writeInt(u16, f16_wire[2..4], 0x3C01, .little);
    var dst2: [2]u16 = undefined;
    try testing.expectError(error.UnsupportedQuantization, mk.fast_kernels.hybridKvWireToBf16(&f16_wire, wire_f16, 2, &dst2));
    var q8_wire: [34]u8 = @splat(0);
    std.mem.writeInt(u16, q8_wire[0..2], 0x3C00, .little);
    var dst32: [32]u16 = undefined;
    try testing.expectError(error.UnsupportedQuantization, mk.fast_kernels.hybridKvWireToBf16(&q8_wire, wire_q8, 32, &dst32));
    try testing.expectError(error.WireInvalid, mk.fast_kernels.hybridKvWireToBf16(&f16_wire, 2, 2, &dst2));

    // Direct MHSP/CHSP staging validators refuse F16 and Q8_0 in default builds too.
    var diag: mk.Diag = .{};
    for ([_]u8{ wire_f16, wire_q8 }) |kv_type| {
        const mhsp_bad: mk.StagedPage = .{ .format = .mhsp, .payload = .{ .mhsp = .{ .header = .{ .kv_type = kv_type } } } };
        const q4_spec: mk.Qwen4Spec = .{ .hidden = 16, .layers = 1, .n_qsa = 1, .n_gdn = 0, .kv_heads = 1, .head_dim = 16, .index_dim = 8, .index_ratio = 2, .streams = 1, .key_heads = 1, .value_heads = 1, .key_dim = 8, .value_dim = 8, .conv = 2, .ple_conv = 2, .ngram = 1, .ple_index = 0, .vocab = 16, .context = 32, .is_qsa_fn = dummyQsa };
        try testing.expectError(error.UnsupportedQuantization, mk.stageQwen4Mhsp(gpa, &mhsp_bad, q4_spec, &diag));

        const chsp_bad: mk.StagedPage = .{ .format = .chsp, .payload = .{ .chsp = .{ .header = .{ .kv_type = kv_type } } } };
        const nem_kinds = [_]mk.NemotronLayerKind{.attention};
        const nem_spec: mk.NemotronSpec = .{ .hidden = 16, .layers = 1, .n_mamba = 0, .n_attn = 1, .mamba_heads = 1, .mamba_head_dim = 8, .groups = 1, .state = 8, .conv_kernel = 2, .heads = 1, .kv_heads = 1, .head_dim = 16, .vocab = 16, .context = 32, .layer_kinds = &nem_kinds };
        try testing.expectError(error.UnsupportedQuantization, mk.stageNemotronChsp(gpa, &chsp_bad, nem_spec, &diag));
    }

    // 3. Exact BF16 wire copy succeeds, non-empty scales rejected, NaN rejected when unchecked.
    var bf_wire: [4]u8 = undefined;
    std.mem.writeInt(u16, bf_wire[0..2], 0x3F80, .little);
    std.mem.writeInt(u16, bf_wire[2..4], 0xBF40, .little);
    try mk.fast_kernels.mkkvWireRangeToBf16(&bf_wire, &.{}, mk.c.MK_MKKV_QUANT_BF16, 0, &dst2, false);
    try testing.expectEqual(@as(u16, 0x3F80), dst2[0]);
    try testing.expectEqual(@as(u16, 0xBF40), dst2[1]);
    try testing.expectError(error.WireInvalid, mk.fast_kernels.mkkvWireRangeToBf16(&bf_wire, scales[0..2], mk.c.MK_MKKV_QUANT_BF16, 0, &dst2, false));
    std.mem.writeInt(u16, bf_wire[0..2], 0x7FC0, .little);
    try testing.expectError(error.NumericInvalid, mk.fast_kernels.mkkvWireRangeToBf16(&bf_wire, &.{}, mk.c.MK_MKKV_QUANT_BF16, 0, &dst2, false));

    // 4. Non-zero RoPE rebase refused by rebaseMkkvRope; delta_pos == 0 is a no-op.
    var mk_page: mk.MkkvPage = .{ .captured_token_origin = 0 };
    try testing.expectError(error.RopeForbidden, mk.rebaseMkkvRope(&mk_page, 4, mk.c.MK_ROPE_PROPORTIONAL, 16, 1_000_000.0, 1.0, false, 0.0, &diag));
    try mk.rebaseMkkvRope(&mk_page, 0, mk.c.MK_ROPE_PROPORTIONAL, 16, 1_000_000.0, 1.0, false, 0.0, &diag);

    // 5. Bounded refcounted HydratedCache: pinning, LRU eviction, and tenant/RoPE key isolation.
    const DropTracker = struct {
        dropped: std.ArrayList(usize) = .empty,
        fn drop(self: *@This(), v: usize) void {
            self.dropped.append(testing.allocator, v) catch {};
        }
    };
    var tracker: DropTracker = .{};
    defer tracker.dropped.deinit(gpa);

    var hcache = mk.HydratedCache(usize).init(gpa, 200, 2);
    defer hcache.deinit(&tracker, DropTracker.drop);

    const k1: mk.HydratedKey = .{
        .page_sha256 = @splat('a'),
        .crc32 = 1,
        .cache_salt = @splat('1'),
        .pos_offset = 0,
        .captured_token_origin = 0,
        .format = .mkkv,
    };
    var k2 = k1;
    k2.cache_salt[0] = '2';
    var k3 = k1;
    k3.pos_offset = 4;

    try testing.expect(try hcache.insertAndAcquire(k1, 101, 8, 100, &tracker, DropTracker.drop));
    try testing.expect(hcache.acquire(k2) == null);
    try testing.expect(hcache.acquire(k3) == null);
    try testing.expect(try hcache.insertAndAcquire(k2, 202, 8, 100, &tracker, DropTracker.drop));
    try testing.expect(!try hcache.insertAndAcquire(k3, 303, 8, 100, &tracker, DropTracker.drop));
    try testing.expect(hcache.release(101, &tracker, DropTracker.drop));
    try testing.expect(try hcache.insertAndAcquire(k3, 303, 8, 100, &tracker, DropTracker.drop));
    try testing.expectEqual(@as(usize, 1), tracker.dropped.items.len);
    try testing.expectEqual(@as(usize, 101), tracker.dropped.items[0]);
    try testing.expect(hcache.acquire(k1) == null);
    try testing.expect(hcache.acquire(k3) != null);
    _ = hcache.release(303, &tracker, DropTracker.drop);
    _ = hcache.release(303, &tracker, DropTracker.drop);
    _ = hcache.release(202, &tracker, DropTracker.drop);
}

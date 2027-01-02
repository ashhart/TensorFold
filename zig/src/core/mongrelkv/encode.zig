//! Thin wrappers over canonical <mongrelkv.h> encoders for lossless BF16 MKKV v1/v2, MHSP v1/v2, and CHSP v1/v2.
const std = @import("std");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const fk = @import("fast_kernels.zig");
const meta = @import("decode_meta.zig");
const c = types.c;
const build_enabled = @import("mongrelkv_build").enabled;

const disabled_msg = "mongrelkv: disabled at build time (rebuild with -Dmongrelkv=true or -Dmongrelkv-include-dir)";

pub fn encodeMkkv(
    gpa: Allocator,
    page: *const types.MkkvPage,
    strict_bolt_geometry: bool,
    diag: ?*types.Diag,
) types.Error![]u8 {
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    if (page.layers.len == 0) {
        return types.fail(diag, error.WireInvalid, "mongrelkv: cannot encode MKKV page with zero layers", .{});
    }
    const c_layers = try gpa.alloc(c.mk_mkkv_layer_input_t, page.layers.len);
    defer gpa.free(c_layers);
    const temp_k = try gpa.alloc([]f32, page.layers.len);
    defer gpa.free(temp_k);
    const temp_v = try gpa.alloc([]f32, page.layers.len);
    defer gpa.free(temp_v);
    var temp_built: usize = 0;
    defer {
        for (0..temp_built) |ti| {
            if (temp_k[ti].len > 0) gpa.free(temp_k[ti]);
            if (temp_v[ti].len > 0) gpa.free(temp_v[ti]);
        }
    }
    for (page.layers, 0..) |l, i| {
        try meta.validateLosslessMkkvQuant(l.quant, diag);
        if (l.layer_id > std.math.maxInt(u16) or l.head_dim > std.math.maxInt(u16)) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV layer_id or head_dim exceeds u16", .{});
        }
        const elems_tmp = std.math.mul(usize, @as(usize, page.n_tokens), @as(usize, page.n_kv_heads)) catch {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV layer element count overflow", .{});
        };
        const elems = std.math.mul(usize, elems_tmp, @as(usize, l.head_dim)) catch {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV layer element count overflow", .{});
        };
        var k_ptr: [*]const f32 = undefined;
        var v_ptr: [*]const f32 = undefined;
        if (l.k_f32.len > 0 or l.v_f32.len > 0) {
            if (l.k_f32.len != elems or l.v_f32.len != elems) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV layer FP32 slice length mismatch", .{});
            }
            temp_k[i] = &.{};
            temp_v[i] = &.{};
            k_ptr = l.k_f32.ptr;
            v_ptr = l.v_f32.ptr;
        } else {
            const kb = try gpa.alloc(f32, elems);
            errdefer gpa.free(kb);
            const vb = try gpa.alloc(f32, elems);
            errdefer gpa.free(vb);
            fk.bf16WireToF32(l.k_wire, kb) catch |err| {
                return types.fail(diag, err, "mongrelkv: failed materializing BF16 wire K for MKKV encode", .{});
            };
            fk.bf16WireToF32(l.v_wire, vb) catch |err| {
                return types.fail(diag, err, "mongrelkv: failed materializing BF16 wire V for MKKV encode", .{});
            };
            temp_k[i] = kb;
            temp_v[i] = vb;
            k_ptr = kb.ptr;
            v_ptr = vb.ptr;
        }
        temp_built = i + 1;
        c_layers[i] = .{
            .layer_id = @intCast(l.layer_id),
            .head_dim = @intCast(l.head_dim),
            .is_global = if (page.scope == c.MK_SCOPE_GENERIC_GLOBAL)
                @intFromBool(l.is_global)
            else
                @intFromBool(c.mk_mkkv_is_global_layer(@intCast(l.layer_id)) != 0),
            .quant = l.quant,
            .k_f32 = k_ptr,
            .v_f32 = v_ptr,
        };
    }
    var raw: ?[*]u8 = null;
    var raw_len: usize = 0;
    if (page.n_kv_heads > std.math.maxInt(u16)) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV n_kv_heads exceeds u16", .{});
    }
    const st = if (page.version == c.MK_MKKV_VERSION_V1)
        c.mk_mkkv_encode_v1(
            page.scope,
            page.layers[0].quant,
            page.n_tokens,
            @intCast(page.n_kv_heads),
            c_layers.ptr,
            c_layers.len,
            @intFromBool(strict_bolt_geometry),
            &raw,
            &raw_len,
        )
    else
        c.mk_mkkv_encode_v2(
            page.scope,
            page.n_tokens,
            @intCast(page.n_kv_heads),
            c_layers.ptr,
            c_layers.len,
            @intFromBool(strict_bolt_geometry),
            &raw,
            &raw_len,
        );
    if (st != c.MK_OK or raw == null or raw_len == 0) {
        if (raw) |p| c.mk_free(p);
        // Pure-Zig fallback encoder for scope_id=8 (generic_global) when v1.0.0 C header rejects scope 8.
        if (page.scope == c.MK_SCOPE_GENERIC_GLOBAL and !strict_bolt_geometry and
            (st == c.MK_ERR_BAD_HEADER or st == c.MK_ERR_INVALID_ARG or st == c.MK_ERR_UNSUPPORTED))
        {
            return encodeGenericGlobalMkkvZig(gpa, page, c_layers, diag);
        }
        return types.fail(diag, if (st == c.MK_ERR_ALLOC) error.OutOfMemory else error.WireInvalid, "mongrelkv: canonical MKKV encode failed ({s})", .{std.mem.span(c.mk_status_str(st))});
    }
    defer c.mk_free(raw.?);
    return try gpa.dupe(u8, raw.?[0..raw_len]);
}

fn encodeGenericGlobalMkkvZig(
    gpa: Allocator,
    page: *const types.MkkvPage,
    c_layers: []const c.mk_mkkv_layer_input_t,
    diag: ?*types.Diag,
) types.Error![]u8 {
    if (page.n_tokens == 0 or page.n_kv_heads == 0 or c_layers.len == 0 or c_layers.len > c.MK_MKKV_MAX_GENERIC_LAYERS) {
        return types.fail(diag, error.WireInvalid, "mongrelkv: invalid generic_global MKKV header", .{});
    }
    const is_v1 = (page.version == c.MK_MKKV_VERSION_V1);
    const is_v2 = (page.version == c.MK_MKKV_VERSION_V2);
    if (!is_v1 and !is_v2) return types.fail(diag, error.WireInvalid, "mongrelkv: unsupported MKKV version", .{});

    const desc_bytes: usize = if (is_v1) c.MK_MKKV_V1_LAYER_DESC_BYTES else c.MK_MKKV_V2_LAYER_DESC_BYTES;
    var total_wire: u64 = c.MK_MKKV_HEADER_BYTES;
    var expanded_fp32: u64 = 0;
    var prev_lid: u16 = 0;

    for (c_layers, 0..) |li, i| {
        try meta.validateLosslessMkkvQuant(li.quant, diag);
        if ((i > 0 and li.layer_id <= prev_lid) or li.is_global != 1 or li.head_dim == 0 or li.k_f32 == null or li.v_f32 == null) {
            return types.fail(diag, error.WireInvalid, "mongrelkv: invalid generic_global MKKV layer", .{});
        }
        prev_lid = li.layer_id;
        const n_el: u64 = @as(u64, page.n_tokens) * @as(u64, page.n_kv_heads) * @as(u64, li.head_dim);
        const lfp32 = std.math.mul(u64, n_el, 8) catch return error.SizeLimit;
        expanded_fp32 = std.math.add(u64, expanded_fp32, lfp32) catch return error.SizeLimit;
        if (expanded_fp32 > types.max_page_bytes) return error.SizeLimit;
        const dlen: u64 = n_el * 2;
        total_wire = std.math.add(u64, total_wire, desc_bytes + 2 * dlen) catch return error.SizeLimit;
        if (total_wire > types.max_page_bytes) return error.SizeLimit;
    }

    const out = try gpa.alloc(u8, @intCast(total_wire));
    errdefer gpa.free(out);
    @memcpy(out[0..4], "MKKV");
    std.mem.writeInt(u16, out[4..6], @intCast(page.version), .little);
    out[6] = @intCast(c.MK_SCOPE_GENERIC_GLOBAL);
    out[7] = if (is_v1) @intCast(c.MK_MKKV_QUANT_BF16) else c.MK_MKKV_QUANT_MIXED_V2;
    std.mem.writeInt(u16, out[8..10], 0, .little);
    std.mem.writeInt(u16, out[10..12], @intCast(page.n_kv_heads), .little);
    std.mem.writeInt(u32, out[12..16], page.n_tokens, .little);
    std.mem.writeInt(u16, out[16..18], @intCast(c_layers.len), .little);
    std.mem.writeInt(u16, out[18..20], 0, .little);

    var pos: usize = c.MK_MKKV_HEADER_BYTES;
    for (c_layers) |li| {
        const n_el: usize = @as(usize, page.n_tokens) * @as(usize, page.n_kv_heads) * @as(usize, li.head_dim);
        const dlen: usize = n_el * 2;
        std.mem.writeInt(u16, out[pos..][0..2], li.layer_id, .little);
        std.mem.writeInt(u16, out[pos + 2 ..][0..2], li.head_dim, .little);
        if (is_v1) {
            out[pos + 4] = 1;
            out[pos + 5] = 0;
            std.mem.writeInt(u32, out[pos + 6 ..][0..4], @intCast(dlen), .little);
            std.mem.writeInt(u32, out[pos + 10 ..][0..4], @intCast(dlen), .little);
            std.mem.writeInt(u32, out[pos + 14 ..][0..4], 0, .little);
            std.mem.writeInt(u32, out[pos + 18 ..][0..4], 0, .little);
        } else {
            out[pos + 4] = 1;
            out[pos + 5] = 0;
            out[pos + 6] = 0;
            out[pos + 7] = 0;
            std.mem.writeInt(u32, out[pos + 8 ..][0..4], @intCast(dlen), .little);
            std.mem.writeInt(u32, out[pos + 12 ..][0..4], @intCast(dlen), .little);
            std.mem.writeInt(u32, out[pos + 16 ..][0..4], 0, .little);
            std.mem.writeInt(u32, out[pos + 20 ..][0..4], 0, .little);
        }
        pos += desc_bytes;
        const k_dst = out[pos..][0..dlen];
        pos += dlen;
        const v_dst = out[pos..][0..dlen];
        pos += dlen;

        const kf = li.k_f32.?[0..n_el];
        const vf = li.v_f32.?[0..n_el];
        for (0..n_el) |e| {
            std.mem.writeInt(u16, k_dst[e * 2 ..][0..2], try types.f32ToBf16Finite(kf[e]), .little);
            std.mem.writeInt(u16, v_dst[e * 2 ..][0..2], try types.f32ToBf16Finite(vf[e]), .little);
        }
    }
    return out;
}

pub fn encodeMhsp(
    gpa: Allocator,
    page: *const types.MhspPage,
    recurrent_quant: c.mk_hybrid_recurrent_quant_t,
    diag: ?*types.Diag,
) types.Error![]u8 {
    try meta.validateLosslessHybridKvType(page.header.kv_type, diag);
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    const c_layers = try gpa.alloc(c.mk_mhsp_layer_t, page.layers.len);
    defer gpa.free(c_layers);
    for (page.layers, 0..) |lr, i| {
        if (lr.k_bytes.len != lr.v_bytes.len) {
            return types.fail(diag, error.WireInvalid, "mongrelkv: MHSP layer k_bytes/v_bytes length mismatch", .{});
        }
        c_layers[i] = .{
            .row = lr.row,
            .k_bytes = if (lr.k_bytes.len > 0) @constCast(lr.k_bytes.ptr) else null,
            .v_bytes = if (lr.v_bytes.len > 0) @constCast(lr.v_bytes.ptr) else null,
            .kv_bytes_len = lr.k_bytes.len,
            .indexer_ring = if (lr.indexer_ring.len > 0) @constCast(lr.indexer_ring.ptr) else null,
            .indexer_ring_len = lr.indexer_ring.len,
            .indexer_pooled_keys = if (lr.indexer_pooled_keys.len > 0) @constCast(lr.indexer_pooled_keys.ptr) else null,
            .indexer_pooled_len = lr.indexer_pooled_keys.len,
            .gdn_conv_state = if (lr.gdn_conv_state.len > 0) @constCast(lr.gdn_conv_state.ptr) else null,
            .gdn_conv_len = lr.gdn_conv_state.len,
            .gdn_state = if (lr.gdn_state.len > 0) @constCast(lr.gdn_state.ptr) else null,
            .gdn_state_len = lr.gdn_state.len,
        };
    }
    var c_page: c.mk_mhsp_page_t = .{
        .envelope = page.envelope,
        .header = page.header,
        .layers = if (c_layers.len > 0) c_layers.ptr else null,
        .n_layer_rows = c_layers.len,
        .ple_conv = if (page.ple_conv.len > 0) @constCast(page.ple_conv.ptr) else null,
        .ple_conv_len = page.ple_conv.len,
        .tok_hist = if (page.tok_hist.len > 0) @constCast(page.tok_hist.ptr) else null,
        .tok_hist_len = page.tok_hist.len,
        .last_h_nextn = if (page.last_h_nextn.len > 0) @constCast(page.last_h_nextn.ptr) else null,
        .last_h_nextn_len = page.last_h_nextn.len,
    };

    var raw: ?[*]u8 = null;
    var raw_len: usize = 0;
    const st = c.mk_mhsp_encode(&c_page, recurrent_quant, &raw, &raw_len);
    if (st != c.MK_OK or raw == null or raw_len == 0) {
        if (raw) |p| c.mk_free(p);
        return types.fail(diag, if (st == c.MK_ERR_ALLOC) error.OutOfMemory else error.WireInvalid, "mongrelkv: canonical MHSP encode failed ({s})", .{std.mem.span(c.mk_status_str(st))});
    }
    defer c.mk_free(raw.?);
    return try gpa.dupe(u8, raw.?[0..raw_len]);
}

pub fn encodeChsp(
    gpa: Allocator,
    page: *const types.ChspPage,
    recurrent_quant: c.mk_hybrid_recurrent_quant_t,
    diag: ?*types.Diag,
) types.Error![]u8 {
    try meta.validateLosslessHybridKvType(page.header.kv_type, diag);
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    if (page.position_contract.len > std.math.maxInt(u16) or page.layer_pattern.len > std.math.maxInt(u16)) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP position_contract or layer_pattern exceeds u16", .{});
    }
    const c_mamba = try gpa.alloc(c.mk_chsp_mamba_layer_t, page.mamba_layers.len);
    defer gpa.free(c_mamba);
    for (page.mamba_layers, 0..) |ml, i| {
        c_mamba[i] = .{
            .conv_state = if (ml.conv_state.len > 0) @constCast(ml.conv_state.ptr) else null,
            .conv_len = ml.conv_state.len,
            .ssm_state = if (ml.ssm_state.len > 0) @constCast(ml.ssm_state.ptr) else null,
            .ssm_len = ml.ssm_state.len,
        };
    }
    const c_attn = try gpa.alloc(c.mk_chsp_attn_layer_t, page.attn_layers.len);
    defer gpa.free(c_attn);
    for (page.attn_layers, 0..) |al, i| {
        if (al.k_bytes.len != al.v_bytes.len) {
            return types.fail(diag, error.WireInvalid, "mongrelkv: CHSP attn layer k_bytes/v_bytes length mismatch", .{});
        }
        c_attn[i] = .{
            .k_bytes = if (al.k_bytes.len > 0) @constCast(al.k_bytes.ptr) else null,
            .v_bytes = if (al.v_bytes.len > 0) @constCast(al.v_bytes.ptr) else null,
            .kv_bytes_len = al.k_bytes.len,
        };
    }
    var c_page: c.mk_chsp_page_t = .{
        .envelope = page.envelope,
        .header = page.header,
        .mamba_layers = if (c_mamba.len > 0) c_mamba.ptr else null,
        .n_mamba_layers = c_mamba.len,
        .attn_layers = if (c_attn.len > 0) c_attn.ptr else null,
        .n_attn_layers = c_attn.len,
        .last_hidden = if (page.last_hidden.len > 0) @constCast(page.last_hidden.ptr) else null,
        .last_hidden_len = page.last_hidden.len,
    };
    c_page.header.position_contract = if (page.position_contract.len > 0) @constCast(page.position_contract.ptr) else null;
    c_page.header.position_contract_len = @intCast(page.position_contract.len);
    c_page.header.layer_pattern = if (page.layer_pattern.len > 0) @constCast(page.layer_pattern.ptr) else null;
    c_page.header.layer_pattern_len = @intCast(page.layer_pattern.len);

    var raw: ?[*]u8 = null;
    var raw_len: usize = 0;
    const st = c.mk_chsp_encode(&c_page, recurrent_quant, &raw, &raw_len);
    if (st != c.MK_OK or raw == null or raw_len == 0) {
        if (raw) |p| c.mk_free(p);
        return types.fail(diag, if (st == c.MK_ERR_ALLOC) error.OutOfMemory else error.WireInvalid, "mongrelkv: canonical CHSP encode failed ({s})", .{std.mem.span(c.mk_status_str(st))});
    }
    defer c.mk_free(raw.?);
    return try gpa.dupe(u8, raw.?[0..raw_len]);
}

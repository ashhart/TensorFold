//! Zero-dequant MongrelKV metadata parsers for MKKV (scopes 0..=8), MHSP, and CHSP wire bundles.
const std = @import("std");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const c = types.c;
const build_enabled = @import("mongrelkv_build").enabled;

const disabled_msg = "mongrelkv: disabled at build time (rebuild with -Dmongrelkv=true or -Dmongrelkv-include-dir)";

pub fn mkkvQuantFromV1(b: u8) ?c.mk_mkkv_quant_t {
    return switch (b) {
        0 => c.MK_MKKV_QUANT_BF16,
        1 => c.MK_MKKV_QUANT_INT8_G32,
        2 => c.MK_MKKV_QUANT_INT4_G32,
        else => null,
    };
}

pub fn mkkvQuantFromV2(b: u8) ?c.mk_mkkv_quant_t {
    return switch (b) {
        1 => c.MK_MKKV_QUANT_BF16,
        2 => c.MK_MKKV_QUANT_INT8_G32,
        3 => c.MK_MKKV_QUANT_INT4_G32,
        else => null,
    };
}

pub const LayerLens = struct {
    n_el: usize,
    data_len: usize,
    scales_len: usize,
};

pub fn validateLosslessMkkvQuant(q: c.mk_mkkv_quant_t, diag: ?*types.Diag) types.Error!void {
    if (q == c.MK_MKKV_QUANT_BF16) return;
    if (q == c.MK_MKKV_QUANT_INT8_G32 or q == c.MK_MKKV_QUANT_INT4_G32) {
        return types.fail(diag, error.UnsupportedQuantization, "mongrelkv: lossless KV import accepts BF16 only (refusing quantized MKKV)", .{});
    }
    return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV quantization id", .{});
}

/// MongrelKV v1.0.0 defines only wire tags 0 (F16) and 1 (Q8_0) for hybrid KV, so lossless admission refuses both.
pub fn validateLosslessHybridKvType(kv_type: u8, diag: ?*types.Diag) types.Error!void {
    if (kv_type == 0 or kv_type == 1) {
        return types.fail(diag, error.UnsupportedQuantization, "mongrelkv: lossless KV import accepts BF16 only (refusing F16/Q8_0 hybrid KV)", .{});
    }
    return types.fail(diag, error.WireInvalid, "mongrelkv: invalid hybrid KV type", .{});
}

pub fn mkkvExpectedLayerLens(
    quant: c.mk_mkkv_quant_t,
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
) types.Error!LayerLens {
    if (quant == c.MK_MKKV_QUANT_INT8_G32 or quant == c.MK_MKKV_QUANT_INT4_G32) {
        return error.UnsupportedQuantization;
    }
    if (quant != c.MK_MKKV_QUANT_BF16) return error.WireInvalid;
    if (n_tokens == 0 or n_kv_heads == 0 or head_dim == 0) return error.WireInvalid;
    const tmp = std.math.mul(u64, n_tokens, n_kv_heads) catch return error.WireInvalid;
    const n_el64 = std.math.mul(u64, tmp, head_dim) catch return error.WireInvalid;
    if (n_el64 > std.math.maxInt(usize)) return error.WireInvalid;
    const n_el: usize = @intCast(n_el64);
    const dlen64 = std.math.mul(u64, n_el64, 2) catch return error.SizeLimit;
    if (dlen64 > types.max_page_bytes) return error.SizeLimit;
    return .{ .n_el = n_el, .data_len = @intCast(dlen64), .scales_len = 0 };
}

/// Zero-dequant MKKV metadata parser supporting scopes 0..=7 and generic_global scope_id=8.
pub fn parseMkkvMetadata(raw: []const u8, diag: ?*types.Diag) types.Error!types.PageMetadata {
    if (raw.len > types.max_page_bytes) {
        return types.fail(diag, error.SizeLimit, "mongrelkv: MKKV page exceeds 256 MiB ceiling", .{});
    }
    if (raw.len < c.MK_MKKV_HEADER_BYTES or !std.mem.eql(u8, raw[0..4], "MKKV")) {
        return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV header or magic", .{});
    }

    const version = std.mem.readInt(u16, raw[4..6], .little);
    const scope_byte = raw[6];
    const quant_byte = raw[7];
    const group_size = std.mem.readInt(u16, raw[8..10], .little);
    const n_kv_heads = std.mem.readInt(u16, raw[10..12], .little);
    const n_tokens = std.mem.readInt(u32, raw[12..16], .little);
    const n_layers = std.mem.readInt(u16, raw[16..18], .little);
    const flags = std.mem.readInt(u16, raw[18..20], .little);

    if (flags != 0) return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV non-zero header flags", .{});
    if (scope_byte > @as(u8, @intCast(c.MK_SCOPE_GENERIC_GLOBAL))) {
        return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV scope byte", .{});
    }
    const scope: c.mk_mkkv_scope_t = @intCast(scope_byte);
    const is_generic_global = (scope == c.MK_SCOPE_GENERIC_GLOBAL);
    var exp_layers: []const u16 = &.{};
    var exp_count: usize = 0;
    if (is_generic_global) {
        if (n_tokens == 0 or n_kv_heads == 0 or n_layers == 0 or @as(usize, n_layers) > c.MK_MKKV_MAX_GENERIC_LAYERS) {
            return types.fail(diag, error.WireInvalid, "mongrelkv: invalid generic_global MKKV header dimensions or layer count", .{});
        }
        exp_count = @as(usize, n_layers);
    } else {
        if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
        var exp_layers_ptr: ?[*]const u16 = null;
        if (c.mk_mkkv_scope_layers(scope, &exp_layers_ptr, &exp_count) != c.MK_OK or exp_layers_ptr == null) {
            return types.fail(diag, error.WireInvalid, "mongrelkv: unknown MKKV scope", .{});
        }
        exp_layers = exp_layers_ptr.?[0..exp_count];
        if (n_tokens == 0 or n_kv_heads == 0 or @as(usize, n_layers) != exp_count) {
            return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV header dimensions or layer count", .{});
        }
    }

    var page_quant: c.mk_mkkv_quant_t = c.MK_MKKV_QUANT_BF16;
    if (version == c.MK_MKKV_VERSION_V1) {
        page_quant = mkkvQuantFromV1(quant_byte) orelse return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV v1 quant", .{});
        try validateLosslessMkkvQuant(page_quant, diag);
        if (group_size != 0) {
            return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV v1 group_size", .{});
        }
    } else if (version == c.MK_MKKV_VERSION_V2) {
        if (quant_byte != c.MK_MKKV_QUANT_MIXED_V2 or group_size != 0) {
            return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV v2 quant or group_size", .{});
        }
    } else {
        return types.fail(diag, error.WireInvalid, "mongrelkv: unsupported MKKV version", .{});
    }

    var pos: usize = c.MK_MKKV_HEADER_BYTES;
    var expanded_fp32_bytes: u64 = 0;
    var any_local = false;
    var prev_lid: u16 = 0;
    const desc_bytes: usize = if (version == c.MK_MKKV_VERSION_V1) c.MK_MKKV_V1_LAYER_DESC_BYTES else c.MK_MKKV_V2_LAYER_DESC_BYTES;

    for (0..exp_count) |i| {
        const desc_end = std.math.add(usize, pos, desc_bytes) catch return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV descriptor overflow", .{});
        if (desc_end > raw.len) return types.fail(diag, error.WireInvalid, "mongrelkv: truncated MKKV descriptor", .{});
        const d = raw[pos..desc_end];
        pos = desc_end;

        const lid = std.mem.readInt(u16, d[0..2], .little);
        const head_dim = std.mem.readInt(u16, d[2..4], .little);
        if (is_generic_global) {
            if (i > 0 and lid <= prev_lid) return types.fail(diag, error.WireInvalid, "mongrelkv: generic_global MKKV layer_id must be strictly ascending", .{});
            prev_lid = lid;
        } else {
            if (lid != exp_layers[i]) return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV layer_id does not match scope order", .{});
        }

        const exp_global: bool = if (is_generic_global) true else blk: {
            if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
            break :blk c.mk_mkkv_is_global_layer(lid) != 0;
        };
        var is_global: bool = false;
        var lq: c.mk_mkkv_quant_t = page_quant;
        var k_len: u32 = 0;
        var v_len: u32 = 0;
        var ks_len: u32 = 0;
        var vs_len: u32 = 0;
        if (version == c.MK_MKKV_VERSION_V1) {
            if (d[4] > 1 or d[5] != 0) return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV v1 layer flags", .{});
            is_global = d[4] != 0;
            k_len = std.mem.readInt(u32, d[6..10], .little);
            v_len = std.mem.readInt(u32, d[10..14], .little);
            ks_len = std.mem.readInt(u32, d[14..18], .little);
            vs_len = std.mem.readInt(u32, d[18..22], .little);
        } else {
            lq = mkkvQuantFromV2(d[4]) orelse return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV v2 layer quant", .{});
            try validateLosslessMkkvQuant(lq, diag);
            if (d[5] != 0 or d[6] != 0 or d[7] != 0) {
                return types.fail(diag, error.WireInvalid, "mongrelkv: invalid MKKV v2 layer group_size or reserved bytes", .{});
            }
            is_global = exp_global;
            k_len = std.mem.readInt(u32, d[8..12], .little);
            v_len = std.mem.readInt(u32, d[12..16], .little);
            ks_len = std.mem.readInt(u32, d[16..20], .little);
            vs_len = std.mem.readInt(u32, d[20..24], .little);
        }
        if (is_global != exp_global) {
            return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV layer is_global contradicts canonical layer table", .{});
        }
        if (!is_global) any_local = true;

        const lens = mkkvExpectedLayerLens(lq, n_tokens, n_kv_heads, head_dim) catch |err| {
            return types.fail(diag, err, "mongrelkv: invalid MKKV layer geometry or ceiling exceeded", .{});
        };
        if (@as(usize, k_len) != lens.data_len or @as(usize, v_len) != lens.data_len or
            @as(usize, ks_len) != lens.scales_len or @as(usize, vs_len) != lens.scales_len)
        {
            return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV layer payload lengths mismatch geometry", .{});
        }

        const layer_fp32 = std.math.mul(u64, @as(u64, lens.n_el), 8) catch return types.fail(diag, error.SizeLimit, "mongrelkv: MKKV expanded FP32 size overflow", .{});
        expanded_fp32_bytes = std.math.add(u64, expanded_fp32_bytes, layer_fp32) catch return types.fail(diag, error.SizeLimit, "mongrelkv: MKKV expanded FP32 size overflow", .{});
        if (expanded_fp32_bytes > types.max_page_bytes) {
            return types.fail(diag, error.SizeLimit, "mongrelkv: MKKV total expanded FP32 size exceeds 256 MiB ceiling", .{});
        }

        const layer_wire_bytes = (std.math.add(usize, lens.data_len, lens.data_len) catch return error.WireInvalid) +
            (std.math.add(usize, lens.scales_len, lens.scales_len) catch return error.WireInvalid);
        const end_off = std.math.add(usize, pos, layer_wire_bytes) catch return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV offset overflow", .{});
        if (end_off > raw.len) return types.fail(diag, error.WireInvalid, "mongrelkv: truncated MKKV payload", .{});
        pos = end_off;
    }

    if (pos != raw.len) {
        return types.fail(diag, error.WireInvalid, "mongrelkv: trailing bytes in MKKV payload", .{});
    }

    return .{
        .format = .mkkv,
        .n_tokens = n_tokens,
        .n_layers = @intCast(exp_count),
        .n_kv_heads = n_kv_heads,
        .mkkv_version = version,
        .mkkv_scope = scope,
        .has_local_swa_layers = any_local,
        .is_sparse_global_only = !any_local and exp_count > 0,
    };
}

/// Zero-dequant metadata parser for MKKV, MHSP, and CHSP (zero CPU FP32 tensor expansion).
pub fn parsePageMetadata(gpa: Allocator, raw: []const u8, diag: ?*types.Diag) types.Error!types.PageMetadata {
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    if (raw.len < 4) return types.fail(diag, error.WireInvalid, "mongrelkv: truncated page magic", .{});
    const fmt = c.mk_detect_format(raw.ptr, raw.len);
    return switch (fmt) {
        c.MK_FORMAT_MKKV => parseMkkvMetadata(raw, diag),
        c.MK_FORMAT_MHSP => blk: {
            var env: c.mk_hybrid_envelope_t = .{};
            var hdr: c.mk_mhsp_header_t = .{};
            var n_rows: usize = 0;
            var tok_off: usize = 0;
            var tok_len: usize = 0;
            const st = c.mk_tf_mhsp_decode_metadata(raw.ptr, raw.len, &env, &hdr, &n_rows, &tok_off, &tok_len);
            if (st != c.MK_OK) {
                const err_out: types.Error = switch (st) {
                    c.MK_ERR_SIZE_LIMIT => error.SizeLimit,
                    c.MK_ERR_ALLOC => error.OutOfMemory,
                    c.MK_ERR_DIGEST_MISMATCH => error.IntegrityMismatch,
                    else => error.WireInvalid,
                };
                return types.fail(diag, err_out, "mongrelkv: invalid MHSP metadata ({s})", .{std.mem.span(c.mk_status_str(st))});
            }
            if (tok_off > raw.len or tok_len > raw.len - tok_off) return error.WireInvalid;
            try validateLosslessHybridKvType(hdr.kv_type, diag);
            const tok_le32: []u8 = if (tok_len > 0) try gpa.dupe(u8, raw[tok_off..][0..tok_len]) else &.{};
            break :blk .{
                .format = .mhsp,
                .n_tokens = env.n_pos,
                .n_layers = @intCast(n_rows),
                .n_kv_heads = hdr.n_kv_heads,
                .has_hybrid_envelope = true,
                .envelope_model_fp = env.model_fingerprint,
                .envelope_tokenizer_fp = env.tokenizer_fingerprint,
                .envelope_adapter_fp = env.adapter_fingerprint,
                .envelope_prefix_sha = env.prefix_token_sha256,
                .mhsp_tok_hist_le32 = tok_le32,
            };
        },
        c.MK_FORMAT_CHSP => blk: {
            var env: c.mk_hybrid_envelope_t = .{};
            var hdr: c.mk_chsp_header_t = .{};
            const st = c.mk_tf_chsp_decode_metadata(raw.ptr, raw.len, &env, &hdr);
            if (st != c.MK_OK) {
                const err_out: types.Error = switch (st) {
                    c.MK_ERR_SIZE_LIMIT => error.SizeLimit,
                    c.MK_ERR_ALLOC => error.OutOfMemory,
                    else => error.WireInvalid,
                };
                return types.fail(diag, err_out, "mongrelkv: invalid CHSP metadata ({s})", .{std.mem.span(c.mk_status_str(st))});
            }
            try validateLosslessHybridKvType(hdr.kv_type, diag);
            break :blk .{
                .format = .chsp,
                .n_tokens = env.n_pos,
                .n_layers = hdr.n_mamba + hdr.n_attn,
                .n_kv_heads = hdr.n_kv_heads,
                .has_hybrid_envelope = true,
                .envelope_model_fp = env.model_fingerprint,
                .envelope_tokenizer_fp = env.tokenizer_fingerprint,
                .envelope_adapter_fp = env.adapter_fingerprint,
                .envelope_prefix_sha = env.prefix_token_sha256,
            };
        },
        else => types.fail(diag, error.WireInvalid, "mongrelkv: unknown or unsupported binary page magic", .{}),
    };
}

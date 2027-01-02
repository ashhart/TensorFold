//! MKKV, MHSP, and CHSP binary page decoders (lazy zero-copy lossless BF16 MKKV wire + SIMD validation).
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const sec = @import("security.zig");
const fk = @import("fast_kernels.zig");
const c = types.c;

fn verifyPrefixSha(toks: []const u32, n_pos: u32, expected: *const [32]u8) bool {
    if (toks.len < n_pos) return false;
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    if (comptime builtin.cpu.arch.endian() == .little) {
        sha.update(std.mem.sliceAsBytes(toks[0..n_pos]));
    } else {
        var buf: [256]u8 = undefined;
        var i: usize = 0;
        while (i < n_pos) {
            const chunk = @min(@as(usize, n_pos) - i, 64);
            for (0..chunk) |j| {
                std.mem.writeInt(u32, buf[j * 4 ..][0..4], toks[i + j], .little);
            }
            sha.update(buf[0 .. chunk * 4]);
            i += chunk;
        }
    }
    var dig: [32]u8 = undefined;
    sha.final(&dig);
    return sec.ctEqBytes32(dig, expected.*);
}

fn verifyHybridEnvelopeFps(env: *const c.mk_hybrid_envelope_t, req: *const types.RequestSpec, diag: ?*types.Diag) types.Error!void {
    if (req.expected_model_fp != null and req.expected_tokenizer_fp != null) {
        const exp_a: ?[*]const u8 = if (req.expected_adapter_fp) |*a| a else null;
        const st = c.mk_hybrid_envelope_verify_fingerprints(env, &req.expected_model_fp.?, &req.expected_tokenizer_fp.?, exp_a);
        if (st != c.MK_OK) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid envelope fingerprint mismatch ({s})", .{std.mem.span(c.mk_status_str(st))});
        }
        return;
    }
    if (req.expected_model_fp) |fp| {
        if (!sec.ctEqBytes32(env.model_fingerprint, fp)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid envelope model_fingerprint mismatch", .{});
        }
    }
    if (req.expected_tokenizer_fp) |fp| {
        if (!sec.ctEqBytes32(env.tokenizer_fingerprint, fp)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid envelope tokenizer_fingerprint mismatch", .{});
        }
    }
    if (req.expected_adapter_fp) |fp| {
        if (!sec.ctEqBytes32(env.adapter_fingerprint, fp)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid envelope adapter_fingerprint mismatch", .{});
        }
    }
}

const meta = @import("decode_meta.zig");
const mkkvQuantFromV1 = meta.mkkvQuantFromV1;
const mkkvQuantFromV2 = meta.mkkvQuantFromV2;
const mkkvExpectedLayerLens = meta.mkkvExpectedLayerLens;
pub const parseMkkvMetadata = meta.parseMkkvMetadata;
pub const parsePageMetadata = meta.parsePageMetadata;

/// Zero-copy lazy MKKV v1/v2 decoder with parallel SIMD validation; takes ownership of `raw_owned`.
pub fn decodeMkkv(
    gpa: Allocator,
    raw_owned: []u8,
    raw_wire_c_owned: bool,
    req: types.RequestSpec,
    captured_origin: u32,
    crc32: u32,
    page_sha: [64]u8,
    salt_sys: []const u8,
    salt_bf: []const u8,
    manifest_summary: ?types.ManifestSummary,
    diag: ?*types.Diag,
) types.Error!types.StagedPage {
    errdefer {
        if (raw_owned.len > 0) {
            if (raw_wire_c_owned) c.mk_free(raw_owned.ptr) else gpa.free(raw_owned);
        }
    }
    const raw: []const u8 = raw_owned;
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
        try meta.validateLosslessMkkvQuant(page_quant, diag);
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

    const layers = try gpa.alloc(types.MkkvLayer, exp_count);
    errdefer gpa.free(layers);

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

        const exp_global: bool = if (is_generic_global) true else (c.mk_mkkv_is_global_layer(lid) != 0);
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
            try meta.validateLosslessMkkvQuant(lq, diag);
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

        const k_end = std.math.add(usize, pos, lens.data_len) catch return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV K offset overflow", .{});
        if (k_end > raw.len) return types.fail(diag, error.WireInvalid, "mongrelkv: truncated MKKV K payload", .{});
        const k_wire = raw[pos..k_end];
        pos = k_end;

        const v_end = std.math.add(usize, pos, lens.data_len) catch return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV V offset overflow", .{});
        if (v_end > raw.len) return types.fail(diag, error.WireInvalid, "mongrelkv: truncated MKKV V payload", .{});
        const v_wire = raw[pos..v_end];
        pos = v_end;

        const ks_end = std.math.add(usize, pos, lens.scales_len) catch return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV K scales offset overflow", .{});
        if (ks_end > raw.len) return types.fail(diag, error.WireInvalid, "mongrelkv: truncated MKKV K scales", .{});
        const k_scales = raw[pos..ks_end];
        pos = ks_end;

        const vs_end = std.math.add(usize, pos, lens.scales_len) catch return types.fail(diag, error.WireInvalid, "mongrelkv: MKKV V scales offset overflow", .{});
        if (vs_end > raw.len) return types.fail(diag, error.WireInvalid, "mongrelkv: truncated MKKV V scales", .{});
        const v_scales = raw[pos..vs_end];
        pos = vs_end;

        layers[i] = .{
            .layer_id = lid,
            .head_dim = head_dim,
            .is_global = is_global,
            .quant = lq,
            .k_wire = k_wire,
            .v_wire = v_wire,
            .k_scales_f16 = k_scales,
            .v_scales_f16 = v_scales,
        };
    }

    if (pos != raw.len) {
        return types.fail(diag, error.WireInvalid, "mongrelkv: trailing bytes in MKKV payload", .{});
    }

    // Parallel SIMD BF16 wire finiteness validation across all 2 * n_layers planes.
    const ValCtx = struct { layers: []const types.MkkvLayer };
    fk.parallelFor(layers.len * 2, ValCtx{ .layers = layers }, struct {
        fn work(ctx: ValCtx, task_idx: usize) types.Error!void {
            const l = ctx.layers[task_idx >> 1];
            if ((task_idx & 1) == 0) {
                try fk.bf16WireValidateFinite(l.k_wire);
            } else {
                try fk.bf16WireValidateFinite(l.v_wire);
            }
        }
    }.work) catch |err| {
        return types.fail(diag, err, "mongrelkv: MKKV BF16 wire validation failed (non-finite value)", .{});
    };

    if (any_local and (req.pos_offset > 0 or captured_origin != 0)) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: MKKV pages containing local SWA layers require pos_offset == 0 and captured_token_origin == 0", .{});
    }
    if (req.pos_offset != captured_origin) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: lossless KV import refuses non-zero RoPE delta_pos", .{});
    }

    const sha_list = [1][]const u8{&page_sha};
    const salt = try sec.deriveCacheSalt(gpa, req.tenant_id, req.pos_offset, salt_sys, salt_bf, &sha_list);
    const mkkv: types.MkkvPage = .{
        .version = version,
        .scope = scope,
        .n_kv_heads = n_kv_heads,
        .n_tokens = n_tokens,
        .captured_token_origin = captured_origin,
        .has_local_swa_layers = any_local,
        .is_sparse_global_only = !any_local and exp_count > 0,
        .verified_wire_finite = true,
        .raw_wire_c_owned = raw_wire_c_owned,
        .raw_wire = raw_owned,
        .layers = layers,
    };
    return .{
        .format = .mkkv,
        .payload = .{ .mkkv = mkkv },
        .crc32 = crc32,
        .page_sha256 = page_sha,
        .pos_offset = req.pos_offset,
        .captured_token_origin = captured_origin,
        .n_tokens = n_tokens,
        .is_sparse_global_only = mkkv.is_sparse_global_only,
        .cache_salt = salt,
        .manifest = manifest_summary,
    };
}

pub fn decodeMhsp(
    gpa: Allocator,
    raw: []const u8,
    req: types.RequestSpec,
    captured_origin: u32,
    crc32: u32,
    page_sha: [64]u8,
    salt_sys: []const u8,
    salt_bf_buf: *[64]u8,
    salt_bf_in: []const u8,
    manifest_summary: ?types.ManifestSummary,
    diag: ?*types.Diag,
) types.Error!types.StagedPage {
    if (req.pos_offset != 0 or captured_origin != 0) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: MHSP pages require pos_offset == 0 and captured_token_origin == 0", .{});
    }
    var page: c.mk_mhsp_page_t = .{};
    const mst = c.mk_mhsp_decode(raw.ptr, raw.len, &page);
    if (mst != c.MK_OK) return types.fail(diag, if (mst == c.MK_ERR_ALLOC) error.OutOfMemory else error.WireInvalid, "mongrelkv: invalid MHSP page ({s})", .{std.mem.span(c.mk_status_str(mst))});
    var moved = false;
    errdefer if (!moved) c.mk_mhsp_page_free(&page);

    try meta.validateLosslessHybridKvType(page.header.kv_type, diag);
    try verifyHybridEnvelopeFps(&page.envelope, &req, diag);
    // `mk_mhsp_decode` already verified `tok_hist` SHA-256 and finiteness; only hash caller `req.prefix_tokens`.
    if (req.prefix_tokens.len > 0 and !verifyPrefixSha(req.prefix_tokens, page.envelope.n_pos, &page.envelope.prefix_token_sha256)) {
        return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: MHSP prefix_token_sha256 mismatch", .{});
    }
    // Zero-dupe ownership transfer: MhspPage owns `page` (`c_owned_page`) and slices point directly into it.
    const layers = try gpa.alloc(types.MhspLayer, page.n_layer_rows);
    errdefer gpa.free(layers);
    for (0..page.n_layer_rows) |i| {
        const src = page.layers.?[i];
        layers[i] = .{
            .row = src.row,
            .k_bytes = if (src.k_bytes != null and src.kv_bytes_len > 0) src.k_bytes.?[0..src.kv_bytes_len] else &.{},
            .v_bytes = if (src.v_bytes != null and src.kv_bytes_len > 0) src.v_bytes.?[0..src.kv_bytes_len] else &.{},
            .indexer_ring = if (src.indexer_ring != null and src.indexer_ring_len > 0) src.indexer_ring.?[0..src.indexer_ring_len] else &.{},
            .indexer_pooled_keys = if (src.indexer_pooled_keys != null and src.indexer_pooled_len > 0) src.indexer_pooled_keys.?[0..src.indexer_pooled_len] else &.{},
            .gdn_conv_state = if (src.gdn_conv_state != null and src.gdn_conv_len > 0) src.gdn_conv_state.?[0..src.gdn_conv_len] else &.{},
            .gdn_state = if (src.gdn_state != null and src.gdn_state_len > 0) src.gdn_state.?[0..src.gdn_state_len] else &.{},
        };
    }

    var salt_bf = salt_bf_in;
    if (salt_bf.len == 0) {
        salt_bf_buf.* = std.fmt.bytesToHex(page.envelope.model_fingerprint, .lower);
        salt_bf = salt_bf_buf;
    }
    const sha_list = [1][]const u8{&page_sha};
    const salt = try sec.deriveCacheSalt(gpa, req.tenant_id, 0, salt_sys, salt_bf, &sha_list);
    const mhsp: types.MhspPage = .{
        .envelope = page.envelope,
        .header = page.header,
        .verified_finite = true,
        .c_owned_page = page,
        .layers = layers,
        .ple_conv = if (page.ple_conv != null and page.ple_conv_len > 0) page.ple_conv.?[0..page.ple_conv_len] else &.{},
        .tok_hist = if (page.tok_hist != null and page.tok_hist_len > 0) page.tok_hist.?[0..page.tok_hist_len] else &.{},
        .last_h_nextn = if (page.last_h_nextn != null and page.last_h_nextn_len > 0) page.last_h_nextn.?[0..page.last_h_nextn_len] else &.{},
    };
    moved = true;
    return .{
        .format = .mhsp,
        .payload = .{ .mhsp = mhsp },
        .crc32 = crc32,
        .page_sha256 = page_sha,
        .n_tokens = mhsp.envelope.n_pos,
        .cache_salt = salt,
        .manifest = manifest_summary,
    };
}

pub fn decodeChsp(
    gpa: Allocator,
    raw: []const u8,
    req: types.RequestSpec,
    captured_origin: u32,
    crc32: u32,
    page_sha: [64]u8,
    salt_sys: []const u8,
    salt_bf_buf: *[64]u8,
    salt_bf_in: []const u8,
    manifest_summary: ?types.ManifestSummary,
    diag: ?*types.Diag,
) types.Error!types.StagedPage {
    if (req.pos_offset != 0 or captured_origin != 0) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: CHSP pages require pos_offset == 0 and captured_token_origin == 0", .{});
    }
    var page: c.mk_chsp_page_t = .{};
    const cst = c.mk_chsp_decode(raw.ptr, raw.len, &page);
    if (cst != c.MK_OK) return types.fail(diag, if (cst == c.MK_ERR_ALLOC) error.OutOfMemory else error.WireInvalid, "mongrelkv: invalid CHSP page ({s})", .{std.mem.span(c.mk_status_str(cst))});
    var moved = false;
    errdefer if (!moved) c.mk_chsp_page_free(&page);

    try meta.validateLosslessHybridKvType(page.header.kv_type, diag);
    try verifyHybridEnvelopeFps(&page.envelope, &req, diag);
    if (req.prefix_tokens.len > 0 and !verifyPrefixSha(req.prefix_tokens, page.envelope.n_pos, &page.envelope.prefix_token_sha256)) {
        return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: CHSP prefix_token_sha256 mismatch", .{});
    }
    // Zero-dupe ownership transfer: ChspPage owns `page` (`c_owned_page`) and slices point directly into it.
    const m_layers = try gpa.alloc(types.ChspMambaLayer, page.n_mamba_layers);
    errdefer gpa.free(m_layers);
    for (0..page.n_mamba_layers) |i| {
        const src = page.mamba_layers.?[i];
        m_layers[i] = .{
            .ssm_state = if (src.ssm_state != null and src.ssm_len > 0) src.ssm_state.?[0..src.ssm_len] else &.{},
            .conv_state = if (src.conv_state != null and src.conv_len > 0) src.conv_state.?[0..src.conv_len] else &.{},
        };
    }
    const a_layers = try gpa.alloc(types.ChspAttnLayer, page.n_attn_layers);
    errdefer gpa.free(a_layers);
    for (0..page.n_attn_layers) |i| {
        const src = page.attn_layers.?[i];
        a_layers[i] = .{
            .k_bytes = if (src.k_bytes != null and src.kv_bytes_len > 0) src.k_bytes.?[0..src.kv_bytes_len] else &.{},
            .v_bytes = if (src.v_bytes != null and src.kv_bytes_len > 0) src.v_bytes.?[0..src.kv_bytes_len] else &.{},
        };
    }

    var salt_bf = salt_bf_in;
    if (salt_bf.len == 0) {
        salt_bf_buf.* = std.fmt.bytesToHex(page.envelope.model_fingerprint, .lower);
        salt_bf = salt_bf_buf;
    }
    const sha_list = [1][]const u8{&page_sha};
    const salt = try sec.deriveCacheSalt(gpa, req.tenant_id, 0, salt_sys, salt_bf, &sha_list);
    var chsp: types.ChspPage = .{
        .envelope = page.envelope,
        .header = page.header,
        .verified_finite = true,
        .c_owned_page = page,
        .position_contract = if (page.header.position_contract != null and page.header.position_contract_len > 0) page.header.position_contract.?[0..page.header.position_contract_len] else &.{},
        .layer_pattern = if (page.header.layer_pattern != null and page.header.layer_pattern_len > 0) page.header.layer_pattern.?[0..page.header.layer_pattern_len] else &.{},
        .mamba_layers = m_layers,
        .attn_layers = a_layers,
        .last_hidden = if (page.last_hidden != null and page.last_hidden_len > 0) page.last_hidden.?[0..page.last_hidden_len] else &.{},
    };
    chsp.header.position_contract = null;
    chsp.header.layer_pattern = null;
    moved = true;
    return .{
        .format = .chsp,
        .payload = .{ .chsp = chsp },
        .crc32 = crc32,
        .page_sha256 = page_sha,
        .n_tokens = chsp.envelope.n_pos,
        .cache_salt = salt,
        .manifest = manifest_summary,
    };
}

/// Refuses non-zero RoPE rebasing under lossless KV import; delta_pos == 0 is a no-op.
pub fn rebaseMkkvRope(
    page: *types.MkkvPage,
    pos_offset: u32,
    style: c.mk_rope_style_t,
    rope_dim: usize,
    rope_base: f64,
    freq_scale: f64,
    has_k_norm_after_rope: bool,
    yarn_ext_factor: f64,
    diag: ?*types.Diag,
) types.Error!void {
    _ = style;
    _ = rope_dim;
    _ = rope_base;
    _ = freq_scale;
    _ = has_k_norm_after_rope;
    _ = yarn_ext_factor;
    const delta_pos: i64 = @as(i64, pos_offset) - @as(i64, page.captured_token_origin);
    if (delta_pos == 0) return;
    return types.fail(diag, error.RopeForbidden, "mongrelkv: lossless KV import refuses non-zero RoPE delta_pos", .{});
}

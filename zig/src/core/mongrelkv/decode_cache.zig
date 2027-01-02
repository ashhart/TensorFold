//! MongrelKV cached summary provenance checks, summary extraction, and lazy metadata-only materialization.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const sec = @import("security.zig");
const fmts = @import("decode_formats.zig");
const cache_mod = @import("cache.zig");
const c = types.c;
const build_enabled = @import("mongrelkv_build").enabled;

const disabled_msg = "mongrelkv: disabled at build time (rebuild with -Dmongrelkv=true or -Dmongrelkv-include-dir)";

pub const ProvenancePolicy = struct {
    server_vo_buf: [64]u8 = @splat(0),
    has_server_vo: bool = false,
    server_folded: ?bool = null,
    req_vo_buf: [64]u8 = @splat(0),
    has_req_vo: bool = false,
    req_folded: ?bool = null,
};

pub fn resolveProvenancePolicy(gpa: Allocator, cfg: types.Config, req: types.RequestSpec, diag: ?*types.Diag) types.Error!ProvenancePolicy {
    var p: ProvenancePolicy = .{ .server_folded = cfg.runtime_oscar_rv_folded, .req_folded = req.expected_is_oscar_rv_folded };
    if (cfg.expected_vo_basis_sha256) |vo| {
        if (!types.normalizeHex64(vo, &p.server_vo_buf)) {
            return types.fail(diag, error.InvalidRequest, "mongrelkv: invalid server expected_vo_basis_sha256", .{});
        }
        p.has_server_vo = true;
    }
    if (cfg.cached_base_fingerprint) |bf| {
        if (p.has_server_vo and !sec.ctEqHex64(&p.server_vo_buf, &bf.vo_basis_sha256)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: base_fingerprint_file contradicts server vo_basis_sha256", .{});
        }
        p.server_vo_buf = bf.vo_basis_sha256;
        p.has_server_vo = true;
        if (p.server_folded) |sf| {
            if (sf != bf.is_oscar_rv_folded) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: base_fingerprint is_oscar_rv_folded contradicts runtime policy", .{});
            }
        } else p.server_folded = bf.is_oscar_rv_folded;
    } else if (cfg.base_fingerprint_file) |bfp_path| {
        const sp = types.splitParentAndName(bfp_path);
        var roots_buf: [1][]const u8 = .{sp.dir};
        const roots = if (sp.dir.len > 0) roots_buf[0..] else cfg.allowed_dirs;
        const bfp_bytes = try sec.readConfinedMulti(gpa, roots, sp.name, types.max_manifest_bytes, null, diag);
        defer gpa.free(bfp_bytes);
        const bf = try sec.parseBaseFingerprintJson(bfp_bytes, diag);
        if (p.has_server_vo and !sec.ctEqHex64(&p.server_vo_buf, &bf.vo_basis_sha256)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: base_fingerprint_file contradicts server vo_basis_sha256", .{});
        }
        p.server_vo_buf = bf.vo_basis_sha256;
        p.has_server_vo = true;
        if (p.server_folded) |sf| {
            if (sf != bf.is_oscar_rv_folded) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: base_fingerprint is_oscar_rv_folded contradicts runtime policy", .{});
            }
        } else p.server_folded = bf.is_oscar_rv_folded;
    }
    if (req.expected_base_fingerprint_hex) |vo| {
        if (!types.normalizeHex64(vo, &p.req_vo_buf)) {
            return types.fail(diag, error.InvalidRequest, "mongrelkv: invalid request expected_base_fingerprint_hex", .{});
        }
        p.has_req_vo = true;
    }
    if (req.base_fingerprint_path) |bfp_rel| {
        const bfp_bytes = try sec.readConfinedMulti(gpa, cfg.allowed_dirs, bfp_rel, types.max_manifest_bytes, null, diag);
        defer gpa.free(bfp_bytes);
        const rbf = try sec.parseBaseFingerprintJson(bfp_bytes, diag);
        if (p.has_req_vo and !sec.ctEqHex64(&p.req_vo_buf, &rbf.vo_basis_sha256)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: request base_fingerprint_path contradicts expected_base_fingerprint", .{});
        }
        p.req_vo_buf = rbf.vo_basis_sha256;
        p.has_req_vo = true;
        if (p.req_folded) |rf| {
            if (rf != rbf.is_oscar_rv_folded) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: request base_fingerprint_path contradicts expected_is_oscar_rv_folded", .{});
            }
        } else p.req_folded = rbf.is_oscar_rv_folded;
    }
    if (p.has_server_vo and p.has_req_vo and !sec.ctEqHex64(&p.server_vo_buf, &p.req_vo_buf)) {
        return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: request base_fingerprint contradicts server policy", .{});
    }
    if (p.server_folded != null and p.req_folded != null and p.server_folded.? != p.req_folded.?) {
        return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: request is_oscar_rv_folded contradicts server policy", .{});
    }
    return p;
}

pub fn checkProvenanceBindings(
    cfg: types.Config,
    req: types.RequestSpec,
    prov: *const ProvenancePolicy,
    manifest_summary: ?types.ManifestSummary,
    diag: ?*types.Diag,
) types.Error!void {
    var eff_sys_sha_buf: [64]u8 = @splat(0);
    var has_eff_sys_sha = false;
    if (req.effective_system_prompt) |esp| {
        eff_sys_sha_buf = sec.computeSystemPromptSha256(esp);
        has_eff_sys_sha = true;
    }
    if (req.expected_system_prompt_sha256) |req_sp| {
        var norm_req_sp: [64]u8 = undefined;
        if (!types.normalizeHex64(req_sp, &norm_req_sp)) {
            return types.fail(diag, error.InvalidRequest, "mongrelkv: invalid expected_system_prompt_sha256", .{});
        }
        if (has_eff_sys_sha and !sec.ctEqHex64(&eff_sys_sha_buf, &norm_req_sp)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: request system_prompt_sha256 does not match effective system prompt", .{});
        }
    }
    const manifest_has_sys = if (manifest_summary) |mf| mf.has_system_prompt_sha256 else false;
    const need_sys = cfg.require_system_prompt_sha256 or cfg.expected_system_prompt_sha256 != null or
        req.expected_system_prompt_sha256 != null or manifest_has_sys;
    if (need_sys) {
        if (!manifest_has_sys) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: missing verified manifest system_prompt_sha256 provenance", .{});
        }
        const mf_sys = &manifest_summary.?.system_prompt_sha256;
        if (cfg.expected_system_prompt_sha256) |exp_s| {
            var norm: [64]u8 = undefined;
            if (!types.normalizeHex64(exp_s, &norm) or !sec.ctEqHex64(mf_sys, &norm)) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: manifest system_prompt_sha256 mismatches server policy", .{});
            }
        }
        if (req.expected_system_prompt_sha256) |exp_s| {
            var norm: [64]u8 = undefined;
            if (!types.normalizeHex64(exp_s, &norm) or !sec.ctEqHex64(mf_sys, &norm)) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: manifest system_prompt_sha256 mismatches request", .{});
            }
        }
        if (has_eff_sys_sha and !sec.ctEqHex64(mf_sys, &eff_sys_sha_buf)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: manifest system_prompt_sha256 mismatches effective request system prompt", .{});
        }
    }
    const need_bf = cfg.require_base_fingerprint or prov.has_server_vo or prov.has_req_vo or
        prov.server_folded != null or prov.req_folded != null;
    if (need_bf) {
        if (manifest_summary == null or !manifest_summary.?.has_base_fingerprint) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: missing verified manifest base_fingerprint provenance", .{});
        }
        const mf = manifest_summary.?;
        if (prov.has_server_vo and !sec.ctEqHex64(&mf.vo_basis_sha256, &prov.server_vo_buf)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: base_fingerprint vo_basis_sha256 mismatches server policy", .{});
        }
        if (prov.has_req_vo and !sec.ctEqHex64(&mf.vo_basis_sha256, &prov.req_vo_buf)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: base_fingerprint vo_basis_sha256 mismatches request", .{});
        }
        if (prov.server_folded) |sf| if (mf.is_oscar_rv_folded != sf) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: base_fingerprint is_oscar_rv_folded mismatches server policy", .{});
        };
        if (prov.req_folded) |rf| if (mf.is_oscar_rv_folded != rf) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: base_fingerprint is_oscar_rv_folded mismatches request", .{});
        };
    }
}

fn verifyPrefixShaLocal(toks: []const u32, n_pos: u32, expected: *const [32]u8) bool {
    if (toks.len < n_pos) return false;
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    if (comptime builtin.cpu.arch.endian() == .little) {
        sha.update(std.mem.sliceAsBytes(toks[0..n_pos]));
    } else {
        var buf: [256]u8 = undefined;
        var i: usize = 0;
        while (i < n_pos) {
            const chunk = @min(@as(usize, n_pos) - i, 64);
            for (0..chunk) |j| std.mem.writeInt(u32, buf[j * 4 ..][0..4], toks[i + j], .little);
            sha.update(buf[0 .. chunk * 4]);
            i += chunk;
        }
    }
    var dig: [32]u8 = undefined;
    sha.final(&dig);
    return sec.ctEqBytes32(dig, expected.*);
}

pub fn verifySummaryConstraintsAndBuildStaged(
    gpa: Allocator,
    cfg: types.Config,
    req: types.RequestSpec,
    prov: *const ProvenancePolicy,
    summary: *const cache_mod.VerifiedSummary,
    deferred_raw: []u8,
    deferred_raw_c_owned: bool,
    diag: ?*types.Diag,
) types.Error!types.StagedPage {
    errdefer {
        if (deferred_raw.len > 0) {
            if (deferred_raw_c_owned) c.mk_free(deferred_raw.ptr) else gpa.free(deferred_raw);
        }
    }
    // Re-enforce per-request integrity pins, provenance, hybrid fingerprints, and RoPE/offset rules.
    if (req.expected_crc32) |exp_crc| {
        if (summary.crc32 != exp_crc) {
            return types.fail(diag, error.IntegrityMismatch, "mongrelkv: bundle verification failed (CRC32 mismatch)", .{});
        }
    }
    if (req.expected_sha256_hex) |exp_sha| {
        var norm_exp: [64]u8 = undefined;
        if (!types.normalizeHex64(exp_sha, &norm_exp) or !sec.ctEqHex64(&summary.page_sha256, &norm_exp)) {
            return types.fail(diag, error.IntegrityMismatch, "mongrelkv: bundle verification failed (SHA-256 mismatch)", .{});
        }
    }
    try checkProvenanceBindings(cfg, req, prov, summary.manifest, diag);

    const captured_origin: u32 = if (summary.manifest) |mf| mf.captured_token_origin else 0;
    switch (summary.format) {
        .mkkv => {
            if (summary.has_local_swa_layers and (req.pos_offset > 0 or captured_origin != 0)) {
                return types.fail(diag, error.RopeForbidden, "mongrelkv: MKKV pages containing local SWA layers require pos_offset == 0 and captured_token_origin == 0", .{});
            }
            if (req.pos_offset != captured_origin) {
                return types.fail(diag, error.RopeForbidden, "mongrelkv: lossless KV import refuses non-zero RoPE delta_pos", .{});
            }
        },
        .mhsp, .chsp => {
            if (req.pos_offset != 0 or captured_origin != 0) {
                return types.fail(diag, error.RopeForbidden, "mongrelkv: hybrid pages require pos_offset == 0 and captured_token_origin == 0", .{});
            }
            if (req.expected_model_fp) |fp| {
                if (!sec.ctEqBytes32(summary.envelope_model_fp, fp)) {
                    return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid envelope model_fingerprint mismatch", .{});
                }
            }
            if (req.expected_tokenizer_fp) |fp| {
                if (!sec.ctEqBytes32(summary.envelope_tokenizer_fp, fp)) {
                    return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid envelope tokenizer_fingerprint mismatch", .{});
                }
            }
            if (req.expected_adapter_fp) |fp| {
                if (!sec.ctEqBytes32(summary.envelope_adapter_fp, fp)) {
                    return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid envelope adapter_fingerprint mismatch", .{});
                }
            }
            if (req.prefix_tokens.len > 0) {
                if (summary.format == .mhsp and summary.mhsp_tok_hist_le32.len == @as(usize, summary.n_tokens) * 4) {
                    if (req.prefix_tokens.len < summary.n_tokens) {
                        return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: MHSP prefix_tokens shorter than n_pos", .{});
                    }
                    for (0..summary.n_tokens) |i| {
                        const got_le = std.mem.readInt(u32, summary.mhsp_tok_hist_le32[i * 4 ..][0..4], .little);
                        if (req.prefix_tokens[i] != got_le) {
                            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: MHSP tok_hist mismatch", .{});
                        }
                    }
                } else if (!verifyPrefixShaLocal(req.prefix_tokens, summary.n_tokens, &summary.envelope_prefix_sha)) {
                    return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid prefix_token_sha256 mismatch", .{});
                }
            }
        },
    }

    const manifest_has_sys = if (summary.manifest) |mf| mf.has_system_prompt_sha256 else false;
    const salt_sys: []const u8 = if (manifest_has_sys)
        &summary.manifest.?.system_prompt_sha256
    else if (req.expected_system_prompt_sha256) |s|
        s
    else
        "";
    var salt_bf_buf: [64]u8 = @splat(0);
    var salt_bf: []const u8 = "";
    if (prov.has_server_vo) {
        salt_bf_buf = prov.server_vo_buf;
        salt_bf = &salt_bf_buf;
    } else if (prov.has_req_vo) {
        salt_bf_buf = prov.req_vo_buf;
        salt_bf = &salt_bf_buf;
    } else if (summary.manifest != null and summary.manifest.?.has_base_fingerprint) {
        salt_bf_buf = summary.manifest.?.vo_basis_sha256;
        salt_bf = &salt_bf_buf;
    } else if (summary.has_hybrid_envelope) {
        salt_bf_buf = std.fmt.bytesToHex(summary.envelope_model_fp, .lower);
        salt_bf = &salt_bf_buf;
    }

    const sha_list = [1][]const u8{&summary.page_sha256};
    const salt = try sec.deriveCacheSalt(gpa, req.tenant_id, req.pos_offset, salt_sys, salt_bf, &sha_list);

    var src_dir: []u8 = &.{};
    errdefer if (src_dir.len > 0) gpa.free(src_dir);
    var src_path: []u8 = &.{};
    errdefer if (src_path.len > 0) gpa.free(src_path);
    if (summary.source_dir.len > 0) src_dir = try gpa.dupe(u8, summary.source_dir);
    if (summary.source_path.len > 0) src_path = try gpa.dupe(u8, summary.source_path);

    const empty_payload: types.Payload = switch (summary.format) {
        .mkkv => .{ .mkkv = .{
            .version = summary.mkkv_version,
            .scope = summary.mkkv_scope,
            .n_kv_heads = summary.n_kv_heads,
            .n_tokens = summary.n_tokens,
            .captured_token_origin = captured_origin,
            .has_local_swa_layers = summary.has_local_swa_layers,
            .is_sparse_global_only = summary.is_sparse_global_only,
        } },
        .mhsp => .{ .mhsp = .{} },
        .chsp => .{ .chsp = .{} },
    };

    return .{
        .format = summary.format,
        .payload = empty_payload,
        .crc32 = summary.crc32,
        .page_sha256 = summary.page_sha256,
        .pos_offset = req.pos_offset,
        .captured_token_origin = captured_origin,
        .n_tokens = summary.n_tokens,
        .is_sparse_global_only = summary.is_sparse_global_only,
        .cache_salt = salt,
        .manifest = summary.manifest,
        .metadata_only = true,
        .deferred_raw = deferred_raw,
        .deferred_raw_c_owned = deferred_raw_c_owned,
        .deferred_source_dir = src_dir,
        .deferred_source_path = src_path,
    };
}

pub fn buildSummaryFromStaged(
    gpa: Allocator,
    staged: *const types.StagedPage,
    matched_dir: []const u8,
    req_page_path: ?[]const u8,
) Allocator.Error!cache_mod.VerifiedSummary {
    var out: cache_mod.VerifiedSummary = .{
        .format = staged.format,
        .n_tokens = staged.n_tokens,
        .n_layers = 0,
        .n_kv_heads = 0,
        .is_sparse_global_only = staged.is_sparse_global_only,
        .crc32 = staged.crc32,
        .page_sha256 = staged.page_sha256,
        .manifest = staged.manifest,
    };
    errdefer out.deinit(gpa);
    switch (staged.payload) {
        .mkkv => |p| {
            out.n_layers = @intCast(p.layers.len);
            out.n_kv_heads = p.n_kv_heads;
            out.mkkv_version = p.version;
            out.mkkv_scope = p.scope;
            out.has_local_swa_layers = p.has_local_swa_layers;
        },
        .mhsp => |p| {
            out.n_layers = @intCast(p.layers.len);
            out.n_kv_heads = p.header.n_kv_heads;
            out.has_hybrid_envelope = true;
            out.envelope_model_fp = p.envelope.model_fingerprint;
            out.envelope_tokenizer_fp = p.envelope.tokenizer_fingerprint;
            out.envelope_adapter_fp = p.envelope.adapter_fingerprint;
            out.envelope_prefix_sha = p.envelope.prefix_token_sha256;
            if (p.tok_hist.len > 0) {
                const le = try gpa.alloc(u8, p.tok_hist.len * 4);
                for (p.tok_hist, 0..) |tok, i| {
                    std.mem.writeInt(u32, le[i * 4 ..][0..4], @bitCast(tok), .little);
                }
                out.mhsp_tok_hist_le32 = le;
            }
        },
        .chsp => |p| {
            out.n_layers = p.header.n_mamba + p.header.n_attn;
            out.n_kv_heads = p.header.n_kv_heads;
            out.has_hybrid_envelope = true;
            out.envelope_model_fp = p.envelope.model_fingerprint;
            out.envelope_tokenizer_fp = p.envelope.tokenizer_fingerprint;
            out.envelope_adapter_fp = p.envelope.adapter_fingerprint;
            out.envelope_prefix_sha = p.envelope.prefix_token_sha256;
        },
    }
    if (matched_dir.len > 0) out.source_dir = try gpa.dupe(u8, matched_dir);
    if (req_page_path) |pp| out.source_path = try gpa.dupe(u8, pp);
    return out;
}

/// Materialize full tensors for a `metadata_only` `StagedPage` on GPU cache miss (re-verifies SHA-256 + CRC32).
pub fn materializeStagedPage(
    gpa: Allocator,
    page: *const types.StagedPage,
    diag: ?*types.Diag,
) types.Error!?types.StagedPage {
    if (!page.metadata_only) return null;
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});

    var owned_raw: []u8 = &.{};
    var owned_c: bool = false;
    errdefer {
        if (owned_raw.len > 0) {
            if (owned_c) c.mk_free(owned_raw.ptr) else gpa.free(owned_raw);
        }
    }

    if (page.deferred_raw.len > 0) {
        owned_raw = try gpa.dupe(u8, page.deferred_raw);
        owned_c = false;
    } else if (page.deferred_source_dir.len > 0 and page.deferred_source_path.len > 0) {
        const dir_z = try gpa.dupeSentinel(u8, page.deferred_source_dir, 0);
        defer gpa.free(dir_z);
        const path_z = try gpa.dupeSentinel(u8, page.deferred_source_path, 0);
        defer gpa.free(path_z);
        var ptr: ?[*]u8 = null;
        var len: usize = 0;
        const st = c.mk_read_file_confined(dir_z.ptr, path_z.ptr, types.max_page_bytes, &ptr, &len);
        if (st != c.MK_OK or ptr == null) {
            if (ptr) |p| c.mk_free(p);
            return types.fail(diag, error.SecurityViolation, "mongrelkv: lazy materialize confined read failed", .{});
        }
        owned_raw = ptr.?[0..len];
        owned_c = true;
        // Re-verify BOTH pinned SHA-256 and IEEE CRC32 before decoding (defense in depth on reload).
        const digs = sec.computeSha256AndCrc32(owned_raw);
        if (digs.crc32 != page.crc32 or !sec.ctEqHex64(&digs.sha256, &page.page_sha256)) {
            return types.fail(diag, error.IntegrityMismatch, "mongrelkv: page modified between admission and materialization", .{});
        }
    } else {
        return types.fail(diag, error.InvalidRequest, "mongrelkv: metadata_only staged page has no raw or source path", .{});
    }

    const synth_req: types.RequestSpec = .{ .pos_offset = page.pos_offset };
    var salt_bf_buf: [64]u8 = @splat(0);
    var mat = switch (page.format) {
        .mkkv => blk: {
            const moved = owned_raw;
            const moved_c = owned_c;
            owned_raw = &.{};
            owned_c = false;
            break :blk try fmts.decodeMkkv(gpa, moved, moved_c, synth_req, page.captured_token_origin, page.crc32, page.page_sha256, "", "", page.manifest, diag);
        },
        .mhsp => blk: {
            defer {
                if (owned_c) c.mk_free(owned_raw.ptr) else gpa.free(owned_raw);
                owned_raw = &.{};
            }
            break :blk try fmts.decodeMhsp(gpa, owned_raw, synth_req, page.captured_token_origin, page.crc32, page.page_sha256, "", &salt_bf_buf, "", page.manifest, diag);
        },
        .chsp => blk: {
            defer {
                if (owned_c) c.mk_free(owned_raw.ptr) else gpa.free(owned_raw);
                owned_raw = &.{};
            }
            break :blk try fmts.decodeChsp(gpa, owned_raw, synth_req, page.captured_token_origin, page.crc32, page.page_sha256, "", &salt_bf_buf, "", page.manifest, diag);
        },
    };
    mat.cache_salt = page.cache_salt;
    return mat;
}

//! Single-pass MongrelKV manifest bundle verifier using precomputed digests and Zig HMAC-SHA256.
const std = @import("std");
const types = @import("types.zig");
const sec = @import("security.zig");
const c = types.c;
const build_enabled = @import("mongrelkv_build").enabled;

const disabled_msg = "mongrelkv: disabled at build time (rebuild with -Dmongrelkv=true or -Dmongrelkv-include-dir)";

pub const BundleVerifyParams = struct {
    is_hybrid_page: bool = false,
    expected_crc32: ?u32 = null,
    expected_page_sha256: ?[]const u8 = null,
    hmac_key: []const u8 = "",
    require_system_prompt_sha256: bool = false,
    expected_system_prompt_sha256: ?[]const u8 = null,
    require_base_fingerprint: bool = false,
    expected_vo_basis_sha256: ?*const [64]u8 = null,
    expected_is_oscar_rv_folded: ?bool = null,
};

/// Single-pass bundle verifier using precomputed CRC32/SHA-256, single `mk_manifest_parse`, and Zig HMAC-SHA256.
pub fn verifyManifestBundleFast(
    page_bytes: []const u8,
    page_crc32: u32,
    page_sha256: *const [64]u8,
    manifest_bytes: ?[]const u8,
    sidecar_raw_bytes: ?[]const u8,
    has_raw_sidecar: bool,
    params: BundleVerifyParams,
    diag: ?*types.Diag,
) types.Error!?types.ManifestSummary {
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});

    if (params.expected_crc32) |exp_crc| {
        if (page_crc32 != exp_crc) {
            return types.fail(diag, error.IntegrityMismatch, "mongrelkv: bundle verification failed (CRC32 mismatch)", .{});
        }
    }
    if (params.expected_page_sha256) |exp_sha| {
        var norm_exp: [64]u8 = undefined;
        if (!types.normalizeHex64(exp_sha, &norm_exp) or !sec.ctEqHex64(page_sha256, &norm_exp)) {
            return types.fail(diag, error.IntegrityMismatch, "mongrelkv: bundle verification failed (SHA-256 mismatch)", .{});
        }
    }

    var hyb_env: c.mk_hybrid_envelope_t = .{};
    var have_hyb_env = false;
    if (params.is_hybrid_page) {
        const est = c.mk_hybrid_envelope_decode(
            if (page_bytes.len > 0) page_bytes.ptr else null,
            page_bytes.len,
            &hyb_env,
        );
        if (est != c.MK_OK) {
            const err_out: types.Error = switch (est) {
                c.MK_ERR_SIZE_LIMIT => error.SizeLimit,
                c.MK_ERR_ALLOC => error.OutOfMemory,
                else => error.WireInvalid,
            };
            return types.fail(diag, err_out, "mongrelkv: bundle verification failed ({s})", .{std.mem.span(c.mk_status_str(est))});
        }
        have_hyb_env = true;
    }

    const need_manifest = (params.hmac_key.len > 0) or
        params.require_system_prompt_sha256 or
        (params.expected_system_prompt_sha256 != null) or
        params.require_base_fingerprint or
        (params.expected_vo_basis_sha256 != null) or
        (params.expected_is_oscar_rv_folded != null);

    const mjson = manifest_bytes orelse {
        if (need_manifest) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: bundle verification failed (manifest required by policy)", .{});
        }
        return null;
    };
    if (mjson.len == 0) {
        if (need_manifest) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: bundle verification failed (empty manifest)", .{});
        }
        return null;
    }

    var m: c.mk_manifest_t = .{};
    const mst = c.mk_manifest_parse(mjson.ptr, mjson.len, &m);
    if (mst != c.MK_OK) {
        const err_out: types.Error = switch (mst) {
            c.MK_ERR_SIZE_LIMIT => error.SizeLimit,
            c.MK_ERR_ALLOC => error.OutOfMemory,
            else => error.ManifestInvalid,
        };
        return types.fail(diag, err_out, "mongrelkv: bundle verification failed ({s})", .{std.mem.span(c.mk_status_str(mst))});
    }
    defer c.mk_manifest_free(&m);

    if (m.has_enable_thinking != 0 and m.enable_thinking != 0) {
        return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: manifest enable_thinking=true is forbidden", .{});
    }
    if (params.is_hybrid_page and m.has_captured_token_origin != 0 and m.captured_token_origin != 0) {
        return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid manifest captured_token_origin must be 0", .{});
    }

    if (params.hmac_key.len > 0) {
        var tag_d: [32]u8 = undefined;
        defer std.crypto.secureZero(u8, &tag_d);
        if (m.has_manifest_hmac_hex == 0 or !sec.decodeHex64(sec.mkStrSlice(m.manifest_hmac_hex), &tag_d)) {
            return types.fail(diag, error.HmacFailed, "mongrelkv: bundle verification failed (missing or invalid manifest_hmac_hex)", .{});
        }
        var canon_ptr: ?[*]u8 = null;
        var canon_len: usize = 0;
        const cst = c.mk_manifest_canonical_signing_json(&m, &canon_ptr, &canon_len);
        if (cst != c.MK_OK or canon_ptr == null) {
            if (canon_ptr) |p| c.mk_free(p);
            return if (cst == c.MK_ERR_ALLOC) error.OutOfMemory else types.fail(diag, error.ManifestInvalid, "mongrelkv: canonical manifest serialization failed", .{});
        }
        defer c.mk_free(canon_ptr.?);
        var act_mac: [32]u8 = undefined;
        defer std.crypto.secureZero(u8, &act_mac);
        std.crypto.auth.hmac.sha2.HmacSha256.create(&act_mac, canon_ptr.?[0..canon_len], params.hmac_key);
        if (!sec.ctEqBytes32(act_mac, tag_d)) {
            return types.fail(diag, error.HmacFailed, "mongrelkv: bundle verification failed (HMAC mismatch)", .{});
        }
    }

    const require_binding = params.hmac_key.len > 0;
    const ch_str = sec.mkStrSlice(m.content_hash);
    const cs_str = sec.mkStrSlice(m.checksum);
    if (require_binding or ch_str.len > 0 or cs_str.len > 0) {
        if (require_binding) {
            var tmp_ch: [32]u8 = undefined;
            var tmp_cs: [32]u8 = undefined;
            if (!sec.decodeHex64(ch_str, &tmp_ch) or !sec.decodeHex64(cs_str, &tmp_cs)) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: bundle verification failed (signed manifest missing content_hash or checksum)", .{});
            }
        }
        if (!has_raw_sidecar) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: bundle verification failed (missing .raw sidecar)", .{});
        }
        const raw_sidecar = sidecar_raw_bytes orelse "";
        if (ch_str.len > 0) {
            var exp_ch: [32]u8 = undefined;
            if (!sec.decodeHex64(ch_str, &exp_ch)) {
                return types.fail(diag, error.IntegrityMismatch, "mongrelkv: invalid manifest content_hash digest", .{});
            }
            const act_raw = sec.computeSha256Bytes(raw_sidecar);
            if (!sec.ctEqBytes32(act_raw, exp_ch)) {
                return types.fail(diag, error.IntegrityMismatch, "mongrelkv: bundle verification failed (content_hash mismatch)", .{});
            }
        }
        if (cs_str.len > 0) {
            var exp_cs: [32]u8 = undefined;
            if (!sec.decodeHex64(cs_str, &exp_cs)) {
                return types.fail(diag, error.IntegrityMismatch, "mongrelkv: invalid manifest checksum digest", .{});
            }
            const act_comb = sec.computeCombinedChecksumBytes(raw_sidecar, page_bytes);
            if (!sec.ctEqBytes32(act_comb, exp_cs)) {
                return types.fail(diag, error.IntegrityMismatch, "mongrelkv: bundle verification failed (combined checksum mismatch)", .{});
            }
        }
    }

    if (params.require_system_prompt_sha256 or params.expected_system_prompt_sha256 != null) {
        var tmp_d: [32]u8 = undefined;
        const sp_str = sec.mkStrSlice(m.system_prompt_sha256);
        if (m.has_system_prompt_sha256 == 0 or !sec.decodeHex64(sp_str, &tmp_d)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: bundle verification failed (missing system_prompt_sha256)", .{});
        }
        if (params.expected_system_prompt_sha256) |exp_s| {
            if (!sec.ctEqHex64(sp_str, exp_s)) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: bundle verification failed (system_prompt_sha256 mismatch)", .{});
            }
        }
    }

    if (params.require_base_fingerprint or params.expected_vo_basis_sha256 != null) {
        var tmp_d: [32]u8 = undefined;
        const vo_str = sec.mkStrSlice(m.base_fingerprint.vo_basis_sha256);
        if (m.has_base_fingerprint == 0 or m.base_fingerprint.has_vo_basis_sha256 == 0 or !sec.decodeHex64(vo_str, &tmp_d)) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: bundle verification failed (missing base_fingerprint.vo_basis_sha256)", .{});
        }
        if (params.expected_vo_basis_sha256) |exp_vo| {
            if (!sec.ctEqHex64(vo_str, exp_vo)) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: bundle verification failed (vo_basis_sha256 mismatch)", .{});
            }
        }
    }
    if (params.expected_is_oscar_rv_folded) |exp_f| {
        if (m.has_base_fingerprint == 0 or m.base_fingerprint.has_is_oscar_rv_folded == 0 or
            (m.base_fingerprint.is_oscar_rv_folded != 0) != exp_f)
        {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: bundle verification failed (is_oscar_rv_folded mismatch)", .{});
        }
    }

    if (have_hyb_env) {
        if (m.has_n_pos != 0 and m.n_pos != hyb_env.n_pos) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid manifest n_pos mismatch", .{});
        }
        if (m.has_tmax != 0 and m.tmax != hyb_env.tmax) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid manifest tmax mismatch", .{});
        }
        if (m.has_family != 0) {
            const exp_fam: []const u8 = if (std.mem.eql(u8, &hyb_env.magic, "MHSP")) "qwen4" else "cascade";
            if (!std.mem.eql(u8, sec.mkStrSlice(m.family), exp_fam)) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid manifest family mismatch", .{});
            }
        }
        var md: [32]u8 = undefined;
        const mfp = sec.mkStrSlice(m.model_fingerprint);
        if (mfp.len > 0 and (!sec.decodeHex64(mfp, &md) or !sec.ctEqBytes32(hyb_env.model_fingerprint, md))) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid manifest model_fingerprint mismatch", .{});
        }
        const tfp = sec.mkStrSlice(m.tokenizer_fingerprint);
        if (tfp.len > 0 and (!sec.decodeHex64(tfp, &md) or !sec.ctEqBytes32(hyb_env.tokenizer_fingerprint, md))) {
            return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid manifest tokenizer_fingerprint mismatch", .{});
        }
        if (m.has_adapter_fingerprint != 0) {
            const afp = sec.mkStrSlice(m.adapter_fingerprint);
            if (afp.len > 0 and (!sec.decodeHex64(afp, &md) or !sec.ctEqBytes32(hyb_env.adapter_fingerprint, md))) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid manifest adapter_fingerprint mismatch", .{});
            }
        }
        if (m.has_prefix_token_sha256 != 0) {
            const psha = sec.mkStrSlice(m.prefix_token_sha256);
            if (!sec.decodeHex64(psha, &md) or !sec.ctEqBytes32(hyb_env.prefix_token_sha256, md)) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: hybrid manifest prefix_token_sha256 mismatch", .{});
            }
        }
    }

    return try sec.extractManifestSummary(&m, diag);
}

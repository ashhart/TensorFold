//! MongrelKV bundle loading, policy/provenance verification, cached admission, and dispatch to MKKV/MHSP/CHSP decoders.
const std = @import("std");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const sec = @import("security.zig");
const fmts = @import("decode_formats.zig");
const cache_mod = @import("cache.zig");
const dc = @import("decode_cache.zig");
const c = types.c;
const build_enabled = @import("mongrelkv_build").enabled;

const disabled_msg = "mongrelkv: disabled at build time (rebuild with -Dmongrelkv=true or -Dmongrelkv-include-dir)";

pub const rebaseMkkvRope = fmts.rebaseMkkvRope;
pub const parsePageMetadata = fmts.parsePageMetadata;
pub const parseMkkvMetadata = fmts.parseMkkvMetadata;
pub const materializeStagedPage = dc.materializeStagedPage;

const LoadedBundle = struct {
    raw: []u8,
    raw_c_owned: bool = false,
    manifest_bytes: ?[]u8 = null,
    manifest_c_owned: bool = false,
    sidecar_raw_bytes: ?[]u8 = null,
    sidecar_raw_c_owned: bool = false,
    has_raw_sidecar: bool = false,
    matched_dir: []const u8 = "",

    fn deinit(self: *LoadedBundle, gpa: Allocator) void {
        if (self.raw.len > 0) {
            if (self.raw_c_owned) c.mk_free(self.raw.ptr) else gpa.free(self.raw);
        }
        if (self.manifest_bytes) |mb| {
            if (mb.len > 0) {
                if (self.manifest_c_owned) c.mk_free(mb.ptr) else gpa.free(mb);
            } else if (!self.manifest_c_owned) gpa.free(mb);
        }
        if (self.sidecar_raw_bytes) |sb| {
            if (sb.len > 0) {
                if (self.sidecar_raw_c_owned) c.mk_free(sb.ptr) else gpa.free(sb);
            } else if (!self.sidecar_raw_c_owned) gpa.free(sb);
        }
    }
};

fn readBundleInput(gpa: Allocator, cfg: types.Config, req: types.RequestSpec, diag: ?*types.Diag) types.Error!LoadedBundle {
    if (req.page_path) |pp| {
        if (cfg.allowed_dirs.len == 0) {
            return types.fail(diag, error.Disabled, "mongrelkv: disk loading disabled (--enable-mongrel-kv-dir required)", .{});
        }
        if (types.hasNul(pp)) return types.fail(diag, error.SecurityViolation, "mongrelkv: path contains NUL byte", .{});
        const pp_z = try gpa.dupeSentinel(u8, pp, 0);
        defer gpa.free(pp_z);
        const page_limit = @min(cfg.max_page_bytes, types.max_page_bytes);
        var last_st: c.mk_status_t = c.MK_ERR_IO;
        for (cfg.allowed_dirs) |dir| {
            if (types.hasNul(dir)) return types.fail(diag, error.SecurityViolation, "mongrelkv: allowlist dir contains NUL", .{});
            const dir_z = try gpa.dupeSentinel(u8, dir, 0);
            defer gpa.free(dir_z);
            var bundle: c.mk_confined_bundle_t = .{};
            const bst = c.mk_read_confined_bundle(dir_z.ptr, pp_z.ptr, page_limit, &bundle);
            if (bst == c.MK_OK) {
                defer c.mk_confined_bundle_free(&bundle);
                // Zero-dupe ownership transfer: move C-allocated buffers out of `bundle` without copying.
                var out: LoadedBundle = .{ .raw = &.{}, .matched_dir = dir };
                errdefer out.deinit(gpa);
                if (bundle.page_bytes != null and bundle.page_len > 0) {
                    out.raw = bundle.page_bytes.?[0..bundle.page_len];
                    out.raw_c_owned = true;
                    bundle.page_bytes = null;
                    bundle.page_len = 0;
                }
                if (req.manifest_path) |mp| {
                    var roots_buf: [1][]const u8 = .{dir};
                    out.manifest_bytes = try sec.readConfinedMulti(gpa, roots_buf[0..], mp, types.max_manifest_bytes, null, diag);
                    out.manifest_c_owned = false;
                } else if (bundle.has_manifest != 0 and bundle.manifest_json != null and bundle.manifest_len > 0) {
                    out.manifest_bytes = bundle.manifest_json.?[0..bundle.manifest_len];
                    out.manifest_c_owned = true;
                    bundle.manifest_json = null;
                    bundle.manifest_len = 0;
                }
                if (bundle.has_raw != 0) {
                    out.has_raw_sidecar = true;
                    if (bundle.raw_bytes != null and bundle.raw_len > 0) {
                        out.sidecar_raw_bytes = bundle.raw_bytes.?[0..bundle.raw_len];
                        out.sidecar_raw_c_owned = true;
                        bundle.raw_bytes = null;
                        bundle.raw_len = 0;
                    }
                }
                return out;
            }
            last_st = bst;
            if (bst == c.MK_ERR_ALLOC) return error.OutOfMemory;
            if (bst == c.MK_ERR_SIZE_LIMIT) return types.fail(diag, error.SizeLimit, "mongrelkv: confined bundle exceeds size ceiling", .{});
            if (bst == c.MK_ERR_SECURITY or bst == c.MK_ERR_INVALID_ARG or bst == c.MK_ERR_UNSUPPORTED) {
                return types.fail(diag, error.SecurityViolation, "mongrelkv: confined bundle read refused ({s})", .{std.mem.span(c.mk_status_str(bst))});
            }
        }
        return types.fail(diag, error.SecurityViolation, "mongrelkv: page not found in allowed directories ({s})", .{std.mem.span(c.mk_status_str(last_st))});
    }
    if (!cfg.allow_inline) {
        return types.fail(diag, error.Disabled, "mongrelkv: inline page payloads are disabled (--mongrel-kv-allow-inline required)", .{});
    }
    const raw = try sec.decodeBase64Strict(gpa, req.page_b64.?, cfg.max_inline_bytes, diag);
    errdefer gpa.free(raw);
    const mf = if (req.manifest_path) |mp| try sec.readConfinedMulti(gpa, cfg.allowed_dirs, mp, types.max_manifest_bytes, null, diag) else null;
    return .{ .raw = raw, .raw_c_owned = false, .manifest_bytes = mf, .manifest_c_owned = false };
}

/// Cached MongrelKV loader using startup key/fp cache, TOCTOU-safe digest LRU, and opt-in immutable path LRU.
pub fn loadAndStageCached(
    gpa: Allocator,
    cfg_in: types.Config,
    runtime_cache: ?*cache_mod.RuntimeCache,
    req: types.RequestSpec,
    diag: ?*types.Diag,
) types.Error!types.StagedPage {
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    if ((req.page_path == null) == (req.page_b64 == null)) {
        return types.fail(diag, error.InvalidRequest, "mongrelkv: specify exactly one of page_path or page_b64", .{});
    }
    if (types.hasNul(req.tenant_id)) return types.fail(diag, error.InvalidRequest, "mongrelkv: tenant_id must not contain NUL bytes", .{});
    if (req.expected_system_prompt_sha256) |s| if (types.hasNul(s)) return types.fail(diag, error.InvalidRequest, "mongrelkv: embedded NUL in system_prompt_sha256", .{});
    if (req.expected_base_fingerprint_hex) |s| if (types.hasNul(s)) return types.fail(diag, error.InvalidRequest, "mongrelkv: embedded NUL in base_fingerprint", .{});

    const cfg = if (runtime_cache) |rc| rc.applyToConfig(cfg_in) else cfg_in;
    const prov = try dc.resolveProvenancePolicy(gpa, cfg, req, diag);

    // Fast path 1: opt-in immutable path cache (zero disk read, SHA-256, or decode; full constraint check).
    if (runtime_cache) |rc| {
        if (rc.immutable_enabled) if (req.page_path) |pp| {
            if (try rc.getImmutable(gpa, req.tenant_id, pp, req.manifest_path orelse "")) |cached_sum| {
                var sum = cached_sum;
                defer sum.deinit(gpa);
                return dc.verifySummaryConstraintsAndBuildStaged(gpa, cfg, req, &prov, &sum, &.{}, false, diag);
            }
        };
    }

    var hmac_key_owned: ?[]u8 = null;
    defer if (hmac_key_owned) |k| {
        std.crypto.secureZero(u8, k);
        gpa.free(k);
    };
    var hmac_key: []const u8 = cfg.cached_hmac_key orelse (cfg.hmac_key_raw orelse "");
    if (cfg.cached_hmac_key == null) if (cfg.hmac_key_file) |kpath| {
        const kbytes = try sec.readHmacKeyFileStrict(gpa, kpath, diag);
        hmac_key_owned = kbytes;
        hmac_key = kbytes;
    };

    var loaded = try readBundleInput(gpa, cfg, req, diag);
    defer loaded.deinit(gpa);
    const raw = loaded.raw;
    const digests = sec.computeSha256AndCrc32(raw);
    const crc32 = digests.crc32;
    const page_sha = digests.sha256;

    // Fast path 2: TOCTOU-safe digest cache (after confined dirfd read + SHA-256 + CRC32 + sidecar digests).
    var digest_key_opt: ?cache_mod.DigestKey = null;
    if (runtime_cache) |rc| {
        const m_sha = if (loaded.manifest_bytes) |mb| sec.computeSha256Bytes(mb) else @as([32]u8, @splat(0));
        const r_sha = if (loaded.has_raw_sidecar) sec.computeSha256Bytes(loaded.sidecar_raw_bytes orelse "") else @as([32]u8, @splat(0));
        const dkey: cache_mod.DigestKey = .{
            .page_sha256 = page_sha,
            .crc32 = crc32,
            .manifest_sha256 = m_sha,
            .raw_sha256 = r_sha,
            .has_manifest = loaded.manifest_bytes != null,
            .has_raw = loaded.has_raw_sidecar,
            .policy_digest = rc.policy_digest,
        };
        digest_key_opt = dkey;
        if (try rc.getDigest(gpa, dkey)) |cached_sum| {
            var sum = cached_sum;
            defer sum.deinit(gpa);
            // Move zero-copy raw wire bytes onto StagedPage so GPU cache misses need zero extra disk read.
            const moved_raw = loaded.raw;
            const moved_c = loaded.raw_c_owned;
            loaded.raw = &.{};
            loaded.raw_c_owned = false;
            return dc.verifySummaryConstraintsAndBuildStaged(gpa, cfg, req, &prov, &sum, moved_raw, moved_c, diag);
        }
    }

    const pre_fmt = c.mk_detect_format(if (raw.len > 0) raw.ptr else null, raw.len);
    const is_hybrid_raw = pre_fmt == c.MK_FORMAT_MHSP or pre_fmt == c.MK_FORMAT_CHSP;

    var exp_sys_buf: [64]u8 = undefined;
    var exp_sys_opt: ?[]const u8 = null;
    if (cfg.expected_system_prompt_sha256) |sp| {
        if (!types.normalizeHex64(sp, &exp_sys_buf)) {
            return types.fail(diag, error.InvalidRequest, "mongrelkv: invalid server expected_system_prompt_sha256", .{});
        }
        exp_sys_opt = &exp_sys_buf;
    }
    const exp_vo_opt: ?*const [64]u8 = if (prov.has_server_vo)
        &prov.server_vo_buf
    else if (prov.has_req_vo)
        &prov.req_vo_buf
    else
        null;
    const eff_folded_pol: ?bool = if (prov.server_folded != null) prov.server_folded else prov.req_folded;

    const manifest_summary = try sec.verifyManifestBundleFast(
        raw,
        crc32,
        &page_sha,
        loaded.manifest_bytes,
        loaded.sidecar_raw_bytes,
        loaded.has_raw_sidecar,
        .{
            .is_hybrid_page = is_hybrid_raw,
            .expected_crc32 = req.expected_crc32,
            .expected_page_sha256 = req.expected_sha256_hex,
            .hmac_key = hmac_key,
            .require_system_prompt_sha256 = cfg.require_system_prompt_sha256,
            .expected_system_prompt_sha256 = exp_sys_opt,
            .require_base_fingerprint = cfg.require_base_fingerprint,
            .expected_vo_basis_sha256 = exp_vo_opt,
            .expected_is_oscar_rv_folded = eff_folded_pol,
        },
        diag,
    );
    try dc.checkProvenanceBindings(cfg, req, &prov, manifest_summary, diag);

    const captured_origin: u32 = if (manifest_summary) |mf| mf.captured_token_origin else 0;
    const manifest_has_sys = if (manifest_summary) |mf| mf.has_system_prompt_sha256 else false;
    const salt_sys: []const u8 = if (manifest_has_sys)
        &manifest_summary.?.system_prompt_sha256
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
    } else if (manifest_summary != null and manifest_summary.?.has_base_fingerprint) {
        salt_bf_buf = manifest_summary.?.vo_basis_sha256;
        salt_bf = &salt_bf_buf;
    }

    var staged = switch (pre_fmt) {
        c.MK_FORMAT_MKKV => blk: {
            // Move `loaded.raw` directly into `MkkvPage.raw_wire` (zero-copy, no `gpa.dupe`, no eager FP32 expansion).
            const moved_raw = loaded.raw;
            const moved_c = loaded.raw_c_owned;
            loaded.raw = &.{};
            loaded.raw_c_owned = false;
            break :blk try fmts.decodeMkkv(gpa, moved_raw, moved_c, req, captured_origin, crc32, page_sha, salt_sys, salt_bf, manifest_summary, diag);
        },
        c.MK_FORMAT_MHSP => try fmts.decodeMhsp(gpa, raw, req, captured_origin, crc32, page_sha, salt_sys, &salt_bf_buf, salt_bf, manifest_summary, diag),
        c.MK_FORMAT_CHSP => try fmts.decodeChsp(gpa, raw, req, captured_origin, crc32, page_sha, salt_sys, &salt_bf_buf, salt_bf, manifest_summary, diag),
        else => return types.fail(diag, error.WireInvalid, "mongrelkv: unknown or unsupported binary page magic", .{}),
    };
    errdefer staged.deinit(gpa);

    if (runtime_cache) |rc| {
        var sum = try dc.buildSummaryFromStaged(gpa, &staged, loaded.matched_dir, req.page_path);
        defer sum.deinit(gpa);
        if (digest_key_opt) |dkey| {
            try rc.putDigest(dkey, &sum);
        }
        if (rc.immutable_enabled) if (req.page_path) |pp| {
            try rc.putImmutable(req.tenant_id, pp, req.manifest_path orelse "", &sum);
        };
    }

    return staged;
}

/// Load, cryptographically verify, and decode a MongrelKV page (`MKKV`, `MHSP`, or `CHSP`) fail-closed.
pub fn loadAndStage(gpa: Allocator, cfg: types.Config, req: types.RequestSpec, diag: ?*types.Diag) types.Error!types.StagedPage {
    return loadAndStageCached(gpa, cfg, null, req, diag);
}

//! MongrelKV hashing, cache-salt derivation, confined POSIX file reads, manifest JSON, and startup policy checks.
const std = @import("std");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const c = types.c;
const build_enabled = @import("mongrelkv_build").enabled;

const disabled_msg = "mongrelkv: disabled at build time (rebuild with -Dmongrelkv=true or -Dmongrelkv-include-dir)";

pub fn mkStrSlice(s: c.mk_str_t) []const u8 {
    if (s.ptr == null or s.len == 0) return "";
    return s.ptr.?[0..s.len];
}

pub fn decodeHex64(raw: []const u8, out: *[32]u8) bool {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len != 64) return false;
    for (0..32) |i| {
        const hi = hexNibble(trimmed[i * 2]) orelse return false;
        const lo = hexNibble(trimmed[i * 2 + 1]) orelse return false;
        out[i] = (hi << 4) | lo;
    }
    return true;
}

fn hexNibble(ch: u8) ?u8 {
    if (ch >= '0' and ch <= '9') return ch - '0';
    if (ch >= 'a' and ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' and ch <= 'F') return ch - 'A' + 10;
    return null;
}

pub fn computeSha256Bytes(data: []const u8) [32]u8 {
    var dig: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &dig, .{});
    return dig;
}

pub fn computeCombinedChecksumBytes(raw: []const u8, page: ?[]const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    if (raw.len > 0) h.update(raw);
    const sep: [1]u8 = .{if (page != null) 0x01 else 0x00};
    h.update(&sep);
    if (page) |p| if (p.len > 0) h.update(p);
    var dig: [32]u8 = undefined;
    h.final(&dig);
    return dig;
}

pub fn computeSha256Hex(data: []const u8) [64]u8 {
    if (comptime !build_enabled) return @splat('0');
    const dig = computeSha256Bytes(data);
    return std.fmt.bytesToHex(dig, .lower);
}

const crc32_slicing8: [8][256]u32 = blk: {
    @setEvalBranchQuota(16000);
    var t: [8][256]u32 = undefined;
    for (0..256) |i| {
        var crc: u32 = @intCast(i);
        for (0..8) |_| {
            crc = (crc >> 1) ^ ((crc & 1) * 0xEDB88320);
        }
        t[0][i] = crc;
    }
    for (1..8) |k| {
        for (0..256) |i| {
            const prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ t[0][prev & 0xFF];
        }
    }
    break :blk t;
};

pub fn computeCrc32(data: []const u8) u32 {
    if (comptime !build_enabled) return 0;
    if (data.len < 64) return std.hash.Crc32.hash(data);
    var crc: u32 = 0xFFFF_FFFF;
    var i: usize = 0;
    while (i + 8 <= data.len) : (i += 8) {
        const one = crc ^ std.mem.readInt(u32, data[i..][0..4], .little);
        const two = std.mem.readInt(u32, data[i + 4 ..][0..4], .little);
        crc = crc32_slicing8[7][one & 0xFF] ^
            crc32_slicing8[6][(one >> 8) & 0xFF] ^
            crc32_slicing8[5][(one >> 16) & 0xFF] ^
            crc32_slicing8[4][(one >> 24) & 0xFF] ^
            crc32_slicing8[3][two & 0xFF] ^
            crc32_slicing8[2][(two >> 8) & 0xFF] ^
            crc32_slicing8[1][(two >> 16) & 0xFF] ^
            crc32_slicing8[0][(two >> 24) & 0xFF];
    }
    while (i < data.len) : (i += 1) {
        crc = crc32_slicing8[0][(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    }
    return crc ^ 0xFFFF_FFFF;
}

/// Compute SHA-256 hex and IEEE CRC32 in parallel across 2 threads for blobs >= 1 MiB (safe join + inline fallback).
pub fn computeSha256AndCrc32(data: []const u8) struct { sha256: [64]u8, crc32: u32 } {
    if (comptime !build_enabled) return .{ .sha256 = @splat('0'), .crc32 = 0 };
    if (data.len < 1024 * 1024 or @import("builtin").single_threaded) {
        return .{ .sha256 = computeSha256Hex(data), .crc32 = computeCrc32(data) };
    }
    const CrcJob = struct {
        data: []const u8,
        out: u32 = 0,
        fn run(self: *@This()) void {
            self.out = computeCrc32(self.data);
        }
    };
    var job: CrcJob = .{ .data = data };
    if (std.Thread.spawn(.{}, CrcJob.run, .{&job})) |t| {
        const sha = computeSha256Hex(data);
        t.join();
        return .{ .sha256 = sha, .crc32 = job.out };
    } else |_| {
        return .{ .sha256 = computeSha256Hex(data), .crc32 = computeCrc32(data) };
    }
}

pub fn computeSystemPromptSha256(prompt: []const u8) [64]u8 {
    return computeSha256Hex(prompt);
}

pub fn ctEqHex64(a: []const u8, b: []const u8) bool {
    var da: [32]u8 = undefined;
    var db: [32]u8 = undefined;
    if (!decodeHex64(a, &da) or !decodeHex64(b, &db)) return false;
    return std.crypto.timing_safe.eql([32]u8, da, db);
}

pub fn ctEqBytes32(a: [32]u8, b: [32]u8) bool {
    return std.crypto.timing_safe.eql([32]u8, a, b);
}

pub fn escapeStandardCacheSalt(gpa: Allocator, raw_salt: []const u8) types.Error![]u8 {
    if (comptime !build_enabled) return error.Disabled;
    if (types.hasNul(raw_salt)) return error.InvalidRequest;
    const raw_z = try gpa.dupeSentinel(u8, raw_salt, 0);
    defer gpa.free(raw_z);
    const out = try gpa.alloc(u8, raw_salt.len + 16);
    errdefer gpa.free(out);
    var written: usize = 0;
    const st = c.mk_escape_standard_cache_salt(raw_z.ptr, out.ptr, out.len, &written);
    if (st != c.MK_OK) return error.InvalidRequest;
    return try gpa.realloc(out, written);
}

pub fn deriveCacheSalt(
    gpa: Allocator,
    tenant_id: []const u8,
    pos_offset: u32,
    system_prompt_sha256: []const u8,
    base_fingerprint_hex: []const u8,
    page_sha256s: []const []const u8,
) types.Error![74]u8 {
    if (comptime !build_enabled) return error.Disabled;
    if (types.hasNul(tenant_id) or types.hasNul(system_prompt_sha256) or types.hasNul(base_fingerprint_hex)) {
        return error.InvalidRequest;
    }
    const tenant_z = try gpa.dupeSentinel(u8, tenant_id, 0);
    defer gpa.free(tenant_z);
    const sys_z = try gpa.dupeSentinel(u8, system_prompt_sha256, 0);
    defer gpa.free(sys_z);
    const bfp_z = try gpa.dupeSentinel(u8, base_fingerprint_hex, 0);
    defer gpa.free(bfp_z);

    var page_zs = try gpa.alloc([:0]u8, page_sha256s.len);
    var made: usize = 0;
    defer {
        for (page_zs[0..made]) |z| gpa.free(z);
        gpa.free(page_zs);
    }
    var page_ptrs = try gpa.alloc([*:0]const u8, page_sha256s.len);
    defer gpa.free(page_ptrs);
    for (page_sha256s, 0..) |p, i| {
        if (types.hasNul(p)) return error.InvalidRequest;
        page_zs[i] = try gpa.dupeSentinel(u8, p, 0);
        made += 1;
        page_ptrs[i] = page_zs[i].ptr;
    }

    var salt_buf: [c.MK_CACHE_SALT_BUF_LEN]u8 = @splat(0);
    const st = c.mk_derive_cache_salt(
        tenant_z.ptr,
        pos_offset,
        sys_z.ptr,
        bfp_z.ptr,
        if (page_ptrs.len > 0) page_ptrs.ptr else null,
        page_ptrs.len,
        &salt_buf,
    );
    if (st != c.MK_OK) return error.InvalidRequest;
    return salt_buf[0..74].*;
}

fn readFileFromDir(gpa: Allocator, dir: []const u8, rel_path: []const u8, max_bytes: usize, out_status: *c.mk_status_t) types.Error![]u8 {
    if (comptime !build_enabled) {
        out_status.* = c.MK_ERR_UNSUPPORTED;
        return error.Disabled;
    }
    if (dir.len == 0 or rel_path.len == 0 or types.hasNul(dir) or types.hasNul(rel_path)) {
        out_status.* = c.MK_ERR_INVALID_ARG;
        return error.SecurityViolation;
    }
    const dir_z = try gpa.dupeSentinel(u8, dir, 0);
    defer gpa.free(dir_z);
    const rel_z = try gpa.dupeSentinel(u8, rel_path, 0);
    defer gpa.free(rel_z);

    var raw_ptr: ?[*]u8 = null;
    var raw_len: usize = 0;
    const st = c.mk_read_file_confined(dir_z.ptr, rel_z.ptr, max_bytes, &raw_ptr, &raw_len);
    out_status.* = st;
    if (st != c.MK_OK) {
        if (raw_ptr) |p| c.mk_free(p);
        return switch (st) {
            c.MK_ERR_SIZE_LIMIT => error.SizeLimit,
            c.MK_ERR_ALLOC => error.OutOfMemory,
            else => error.SecurityViolation,
        };
    }
    defer if (raw_ptr) |p| c.mk_free(p);
    const copy = try gpa.alloc(u8, raw_len);
    if (raw_len > 0) @memcpy(copy, raw_ptr.?[0..raw_len]);
    return copy;
}

pub fn readConfinedMulti(
    gpa: Allocator,
    allowed_dirs: []const []const u8,
    req_path: []const u8,
    max_bytes: usize,
    matched_dir_out: ?*[]const u8,
    diag: ?*types.Diag,
) types.Error![]u8 {
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    if (allowed_dirs.len == 0) {
        return types.fail(diag, error.Disabled, "mongrelkv: disk loading is disabled (--enable-mongrel-kv-dir not configured)", .{});
    }
    if (req_path.len == 0 or types.hasNul(req_path)) {
        return types.fail(diag, error.SecurityViolation, "mongrelkv: invalid or NUL-containing path", .{});
    }
    if (max_bytes == 0 or max_bytes > types.max_page_bytes) {
        return types.fail(diag, error.SizeLimit, "mongrelkv: invalid confined byte limit", .{});
    }
    var last_st: c.mk_status_t = c.MK_ERR_SECURITY;
    for (allowed_dirs) |dir| {
        if (dir.len == 0 or types.hasNul(dir)) continue;
        var st: c.mk_status_t = c.MK_OK;
        if (readFileFromDir(gpa, dir, req_path, max_bytes, &st)) |bytes| {
            if (matched_dir_out) |md| md.* = dir;
            return bytes;
        } else |e| {
            if (e == error.OutOfMemory) return e;
            if (st == c.MK_ERR_SIZE_LIMIT) {
                return types.fail(diag, error.SizeLimit, "mongrelkv: file exceeds maximum byte ceiling", .{});
            }
            if (st == c.MK_ERR_SECURITY or st == c.MK_ERR_INVALID_ARG) {
                return types.fail(diag, error.SecurityViolation, "mongrelkv: confined path refused ({s})", .{std.mem.span(c.mk_status_str(st))});
            }
            last_st = st;
        }
    }
    return types.fail(diag, error.SecurityViolation, "mongrelkv: confined read refused for '{s}' ({s})", .{ req_path, std.mem.span(c.mk_status_str(last_st)) });
}

pub fn decodeBase64Strict(gpa: Allocator, b64: []const u8, max_out: usize, diag: ?*types.Diag) types.Error![]u8 {
    if (b64.len == 0 or (b64.len % 4) != 0) {
        return types.fail(diag, error.InvalidRequest, "mongrelkv: invalid base64 payload length", .{});
    }
    const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch {
        return types.fail(diag, error.InvalidRequest, "mongrelkv: malformed base64 padding", .{});
    };
    if (decoded_len == 0 or decoded_len > max_out or decoded_len > types.max_page_bytes) {
        return types.fail(diag, error.SizeLimit, "mongrelkv: inline payload exceeds max_inline_bytes", .{});
    }
    const out = try gpa.alloc(u8, decoded_len);
    errdefer gpa.free(out);
    std.base64.standard.Decoder.decode(out, b64) catch {
        return types.fail(diag, error.InvalidRequest, "mongrelkv: invalid RFC 4648 base64 payload", .{});
    };
    return out;
}

pub fn parseBaseFingerprintJson(json_bytes: []const u8, diag: ?*types.Diag) types.Error!types.BaseFingerprint {
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    var bf: c.mk_base_fingerprint_t = .{};
    const st = c.mk_base_fingerprint_parse(
        if (json_bytes.len > 0) json_bytes.ptr else null,
        json_bytes.len,
        1,
        &bf,
    );
    if (st != c.MK_OK) {
        return types.fail(diag, error.ManifestInvalid, "mongrelkv: invalid base_fingerprint JSON ({s})", .{std.mem.span(c.mk_status_str(st))});
    }
    defer c.mk_base_fingerprint_free(&bf);
    if (bf.has_schema == 0 or bf.has_vo_basis_sha256 == 0 or bf.has_is_oscar_rv_folded == 0) {
        return types.fail(diag, error.ManifestInvalid, "mongrelkv: base_fingerprint missing schema, vo_basis_sha256, or is_oscar_rv_folded", .{});
    }
    var out: types.BaseFingerprint = .{};
    const sc = mkStrSlice(bf.schema);
    if (sc.len == 0 or sc.len > out.schema_buf.len) {
        return types.fail(diag, error.ManifestInvalid, "mongrelkv: unsupported base_fingerprint schema", .{});
    }
    @memcpy(out.schema_buf[0..sc.len], sc);
    out.schema_len = sc.len;
    if (!types.normalizeHex64(mkStrSlice(bf.vo_basis_sha256), &out.vo_basis_sha256)) {
        return types.fail(diag, error.ManifestInvalid, "mongrelkv: invalid vo_basis_sha256 in base_fingerprint", .{});
    }
    out.is_oscar_rv_folded = bf.is_oscar_rv_folded != 0;
    return out;
}

pub fn extractManifestSummary(m: *const c.mk_manifest_t, diag: ?*types.Diag) types.Error!types.ManifestSummary {
    if (m.has_enable_thinking != 0 and m.enable_thinking != 0) {
        return types.fail(diag, error.SecurityViolation, "mongrelkv: manifest enable_thinking=true is forbidden", .{});
    }
    var out: types.ManifestSummary = .{};
    const ch = mkStrSlice(m.content_hash);
    if (ch.len > 0) {
        if (!types.normalizeHex64(ch, &out.content_hash)) {
            return types.fail(diag, error.ManifestInvalid, "mongrelkv: invalid manifest.content_hash", .{});
        }
        out.has_content_hash = true;
    }
    const cs = mkStrSlice(m.checksum);
    if (cs.len > 0) {
        if (!types.normalizeHex64(cs, &out.checksum)) {
            return types.fail(diag, error.ManifestInvalid, "mongrelkv: invalid manifest.checksum", .{});
        }
        out.has_checksum = true;
    }
    if (m.has_system_prompt_sha256 != 0) {
        const sp = mkStrSlice(m.system_prompt_sha256);
        if (sp.len > 0) {
            if (!types.normalizeHex64(sp, &out.system_prompt_sha256)) {
                return types.fail(diag, error.ManifestInvalid, "mongrelkv: invalid manifest.system_prompt_sha256", .{});
            }
            out.has_system_prompt_sha256 = true;
        }
    }
    if (m.has_manifest_hmac_hex != 0) {
        const hm = mkStrSlice(m.manifest_hmac_hex);
        if (hm.len > 0) {
            if (!types.normalizeHex64(hm, &out.manifest_hmac_hex)) {
                return types.fail(diag, error.ManifestInvalid, "mongrelkv: invalid manifest.manifest_hmac_hex", .{});
            }
            out.has_manifest_hmac_hex = true;
        }
    }
    if (m.has_captured_token_origin != 0) {
        out.captured_token_origin = m.captured_token_origin;
    }
    if (m.has_base_fingerprint != 0) {
        if (m.base_fingerprint.has_vo_basis_sha256 == 0 or m.base_fingerprint.has_is_oscar_rv_folded == 0 or
            !types.normalizeHex64(mkStrSlice(m.base_fingerprint.vo_basis_sha256), &out.vo_basis_sha256))
        {
            return types.fail(diag, error.ManifestInvalid, "mongrelkv: invalid manifest.base_fingerprint provenance", .{});
        }
        out.is_oscar_rv_folded = m.base_fingerprint.is_oscar_rv_folded != 0;
        out.has_base_fingerprint = true;
    }
    return out;
}

pub fn parseManifestJson(json_bytes: []const u8, diag: ?*types.Diag) types.Error!types.ManifestSummary {
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    var m: c.mk_manifest_t = .{};
    const st = c.mk_manifest_parse(if (json_bytes.len > 0) json_bytes.ptr else null, json_bytes.len, &m);
    if (st != c.MK_OK) {
        return types.fail(diag, error.ManifestInvalid, "mongrelkv: invalid manifest JSON ({s})", .{std.mem.span(c.mk_status_str(st))});
    }
    defer c.mk_manifest_free(&m);
    return extractManifestSummary(&m, diag);
}

const bundle = @import("security_bundle.zig");
pub const BundleVerifyParams = bundle.BundleVerifyParams;
pub const verifyManifestBundleFast = bundle.verifyManifestBundleFast;

/// Read an owner-only (POSIX 0600/0400) HMAC key file with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC + S_ISREG.
pub fn readHmacKeyFileStrict(gpa: Allocator, kpath: []const u8, diag: ?*types.Diag) types.Error![]u8 {
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    if (kpath.len == 0 or types.hasNul(kpath)) {
        return types.fail(diag, error.SecurityViolation, "mongrelkv: invalid HMAC key file path", .{});
    }
    const path_z = try gpa.dupeSentinel(u8, kpath, 0);
    defer gpa.free(path_z);
    var ptr: ?[*]u8 = null;
    var len: usize = 0;
    const st = c.mk_tf_read_secret_file(path_z.ptr, types.max_hmac_key_bytes, &ptr, &len);
    if (st != c.MK_OK) {
        return switch (st) {
            c.MK_ERR_ALLOC => error.OutOfMemory,
            c.MK_ERR_SIZE_LIMIT => types.fail(diag, error.SizeLimit, "mongrelkv: HMAC key file exceeds size ceiling", .{}),
            c.MK_ERR_SECURITY => types.fail(diag, error.SecurityViolation, "mongrelkv: HMAC key file refused (must be a non-symlink regular file with owner-only 0600/0400 permissions)", .{}),
            else => types.fail(diag, error.SecurityViolation, "mongrelkv: cannot read HMAC key file ({s})", .{std.mem.span(c.mk_status_str(st))}),
        };
    }
    defer if (ptr) |p| {
        @memset(p[0..len], 0);
        c.mk_free(p);
    };
    const raw_slice = if (ptr) |p| p[0..len] else "";
    const trimmed = std.mem.trimEnd(u8, raw_slice, "\r\n");
    if (trimmed.len == 0) {
        return types.fail(diag, error.SecurityViolation, "mongrelkv: configured HMAC key file is empty", .{});
    }
    return try gpa.dupe(u8, trimmed);
}

/// Auto-discover `<model_dir>/mindfall_base_fingerprint.json` when present as a regular non-symlink file.
pub fn autoDiscoverBaseFingerprint(gpa: Allocator, model_dir: []const u8) Allocator.Error!?[]u8 {
    if (comptime !build_enabled) return null;
    if (model_dir.len == 0 or types.hasNul(model_dir)) return null;
    const trimmed = std.mem.trimEnd(u8, model_dir, "/");
    if (trimmed.len == 0) return null;
    const cand = try std.fmt.allocPrintSentinel(gpa, "{s}/mindfall_base_fingerprint.json", .{trimmed}, 0);
    if (c.mk_tf_is_regular_nofollow(cand.ptr) != 0) {
        const out = try gpa.dupe(u8, cand);
        gpa.free(cand);
        return out;
    }
    gpa.free(cand);
    return null;
}

/// Fail-closed startup validation for MongrelKV allowlist dirs, HMAC key permissions, and provenance flags.
pub fn validateStartupConfig(gpa: Allocator, cfg: types.Config, diag: ?*types.Diag) types.Error!void {
    if (!cfg.enabled()) {
        if (cfg.hasPolicyFlags()) {
            return types.fail(diag, error.InvalidRequest, "mongrelkv: policy flags require --enable-mongrel-kv-dir or --mongrel-kv-allow-inline", .{});
        }
        return;
    }
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    for (cfg.allowed_dirs) |dir| {
        if (dir.len == 0 or types.hasNul(dir)) {
            return types.fail(diag, error.SecurityViolation, "mongrelkv: invalid allowlist directory path", .{});
        }
        const dir_z = try gpa.dupeSentinel(u8, dir, 0);
        defer gpa.free(dir_z);
        const st = c.mk_tf_check_dir_nofollow(dir_z.ptr);
        if (st != c.MK_OK) {
            return types.fail(diag, error.SecurityViolation, "mongrelkv: allowlist directory refused ({s})", .{std.mem.span(c.mk_status_str(st))});
        }
    }
    if (cfg.expected_system_prompt_sha256) |sp| {
        var tmp: [64]u8 = undefined;
        if (!types.normalizeHex64(sp, &tmp)) {
            return types.fail(diag, error.InvalidRequest, "mongrelkv: --mongrel-kv-system-prompt-sha256 must be 64 hex characters", .{});
        }
    }
    if (cfg.expected_vo_basis_sha256) |vo| {
        var tmp: [64]u8 = undefined;
        if (!types.normalizeHex64(vo, &tmp)) {
            return types.fail(diag, error.InvalidRequest, "mongrelkv: expected_vo_basis_sha256 must be 64 hex characters", .{});
        }
    }
    if (cfg.hmac_key_raw) |raw_k| {
        if (raw_k.len == 0) {
            return types.fail(diag, error.SecurityViolation, "mongrelkv: HMAC key must not be empty", .{});
        }
    }
    if (cfg.hmac_key_file) |kpath| {
        const k = try readHmacKeyFileStrict(gpa, kpath, diag);
        defer {
            @memset(k, 0);
            gpa.free(k);
        }
    }
    if (cfg.base_fingerprint_file) |bfp_path| {
        const sp = types.splitParentAndName(bfp_path);
        var roots_buf: [1][]const u8 = .{sp.dir};
        const roots = if (sp.dir.len > 0) roots_buf[0..] else cfg.allowed_dirs;
        const bfp_bytes = try readConfinedMulti(gpa, roots, sp.name, types.max_manifest_bytes, null, diag);
        defer gpa.free(bfp_bytes);
        const bf = try parseBaseFingerprintJson(bfp_bytes, diag);
        if (cfg.runtime_oscar_rv_folded) |rf| {
            if (rf != bf.is_oscar_rv_folded) {
                return types.fail(diag, error.ProvenanceMismatch, "mongrelkv: base_fingerprint is_oscar_rv_folded contradicts runtime policy", .{});
            }
        }
    }
}

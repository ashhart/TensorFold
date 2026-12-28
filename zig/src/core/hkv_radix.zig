//! HorizonKV Native Zig Radix Cold-Tier Primitives (`hkv_radix.zig`)
//!
//! Shared native core for TensorFold (`@import("hkv_radix.zig")` from `core/kv_prompts.zig`
//! / `native/prompt_pages.zig`) and HorizonKV Python (via C ABI exported through `hkv_native.zig`).
//!
//! Implements the Issue #28 radix cold-tier contract:
//!   1. O(page) chained SHA-256 radix keys:
//!      - `root_key = sha256("hkv-radix-v1\0" || le32(fmt_ver) || le32(page_tokens)
//!                           || model_fingerprint_32b || layer_schema_hash_32b)`
//!      - `node_key = sha256("hkv-radix-node-v1\0" || parent_key_32b || le32(n_tokens)
//!                           || page_token_ids_le32[0..n_tokens])`
//!      Per-family `page_tokens` is read at open time (never hardcoded to 16).
//!   2. Immutable 160-byte binary `.hkvnode` header + end-to-end SHA-256 payload framing
//!      (supporting KV page bytes, optional per-node `.box`/`.xq` index bytes, and optional
//!      cut-point recurrent SSM/GatedDeltaNet snapshot bytes).
//!   3. Zero-unpack `@Vector(4, f32)` SIMD certified `[lo, hi]` interval screening over packed
//!      `Di + 4` byte (`132 B/key` at `Di=128`) INT8 exact-select `.xq` slices matching PR #26.

const std = @import("std");
const crypto = std.crypto;
const Sha256 = crypto.hash.sha2.Sha256;
const mem = std.mem;
const math = std.math;

pub const RADIX_ABI_VERSION: c_int = 1;
pub const RADIX_FORMAT_VERSION: u32 = 1;
pub const NODE_MAGIC: [4]u8 = .{ 'H', 'K', 'V', 'R' };
pub const NODE_HEADER_BYTES: usize = 160;

pub const FLAG_HAS_INDEX: u32 = 1 << 0;
pub const FLAG_HAS_RECURRENT: u32 = 1 << 1;
pub const FLAG_ENCRYPTED: u32 = 1 << 2;

const ROOT_DOMAIN: []const u8 = "hkv-radix-v1\x00";
const NODE_DOMAIN: []const u8 = "hkv-radix-node-v1\x00";

/// Parsed 160-byte immutable `.hkvnode` binary header.
pub const RadixNodeHeader = struct {
    format_version: u32,
    page_tokens: u32,
    n_tokens: u32,
    flags: u32,
    depth_pages: u32,
    prefix_tokens: u64,
    kv_bytes: u64,
    index_bytes: u64,
    recurrent_bytes: u64,
    node_key: [32]u8,
    parent_key: [32]u8,
    payload_sha256: [32]u8,
};

// ---------------------------------------------------------------------------
// 1. O(page) Chained SHA-256 Radix Keys (Zero Allocation)
// ---------------------------------------------------------------------------

/// Compute the 32-byte root key binding format version, per-family page size, model
/// fingerprint, and layer schema hash. All child nodes chain from this root in O(page).
pub fn computeRootKey(
    format_version: u32,
    page_tokens: u32,
    model_fp: *const [32]u8,
    schema_hash: *const [32]u8,
) [32]u8 {
    var h = Sha256.init(.{});
    h.update(ROOT_DOMAIN);
    var hdr: [8]u8 = undefined;
    mem.writeInt(u32, hdr[0..4], format_version, .little);
    mem.writeInt(u32, hdr[4..8], page_tokens, .little);
    h.update(&hdr);
    h.update(model_fp);
    h.update(schema_hash);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Compute a child node's 32-byte chained key from its parent key and this page's token IDs.
/// Costs O(token_ids.len) instead of O(prefix_len) while preserving exact-prefix uniqueness.
pub fn computeChainKey(parent_key: *const [32]u8, token_ids: []const u32) [32]u8 {
    var h = Sha256.init(.{});
    h.update(NODE_DOMAIN);
    h.update(parent_key);
    var len_buf: [4]u8 = undefined;
    mem.writeInt(u32, &len_buf, @intCast(token_ids.len), .little);
    h.update(&len_buf);
    var tok_buf: [4]u8 = undefined;
    for (token_ids) |tid| {
        mem.writeInt(u32, &tok_buf, tid, .little);
        h.update(&tok_buf);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Chain an entire token sequence into per-page 32-byte radix keys in one allocation-free pass.
/// Returns the number of pages written (ceil(token_ids.len / page_tokens)), or error on small out_keys.
pub fn chainPages(
    root_key: *const [32]u8,
    token_ids: []const u32,
    page_tokens: u32,
    out_keys: [][32]u8,
) error{ InvalidPageSize, OutputTooSmall }!usize {
    if (page_tokens == 0) return error.InvalidPageSize;
    if (token_ids.len == 0) return 0;
    const pt: usize = @intCast(page_tokens);
    const n_pages = (token_ids.len + pt - 1) / pt;
    if (out_keys.len < n_pages) return error.OutputTooSmall;

    var cur: [32]u8 = root_key.*;
    var p: usize = 0;
    while (p < n_pages) : (p += 1) {
        const lo = p * pt;
        const hi = @min(lo + pt, token_ids.len);
        cur = computeChainKey(&cur, token_ids[lo..hi]);
        out_keys[p] = cur;
    }
    return n_pages;
}

// ---------------------------------------------------------------------------
// 2. Immutable 160-Byte `.hkvnode` Binary Framing + SHA-256 Verification
// ---------------------------------------------------------------------------

/// Compute SHA-256 over concatenated `[kv_payload || index_payload || recurrent_payload]`.
pub fn computePayloadSha256(payload: []const u8) [32]u8 {
    var h = Sha256.init(.{});
    h.update(payload);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Serialize a 160-byte `.hkvnode` header into `out_hdr`.
pub fn encodeHeader(hdr: RadixNodeHeader, out_hdr: *[NODE_HEADER_BYTES]u8) void {
    @memcpy(out_hdr[0..4], &NODE_MAGIC);
    mem.writeInt(u32, out_hdr[4..8], hdr.format_version, .little);
    mem.writeInt(u32, out_hdr[8..12], hdr.page_tokens, .little);
    mem.writeInt(u32, out_hdr[12..16], hdr.n_tokens, .little);
    mem.writeInt(u32, out_hdr[16..20], hdr.flags, .little);
    mem.writeInt(u32, out_hdr[20..24], hdr.depth_pages, .little);
    mem.writeInt(u64, out_hdr[24..32], hdr.prefix_tokens, .little);
    mem.writeInt(u64, out_hdr[32..40], hdr.kv_bytes, .little);
    mem.writeInt(u64, out_hdr[40..48], hdr.index_bytes, .little);
    mem.writeInt(u64, out_hdr[48..56], hdr.recurrent_bytes, .little);
    mem.writeInt(u64, out_hdr[56..64], 0, .little); // reserved = 0 in v1
    @memcpy(out_hdr[64..96], &hdr.node_key);
    @memcpy(out_hdr[96..128], &hdr.parent_key);
    @memcpy(out_hdr[128..160], &hdr.payload_sha256);
}

/// Decode and strictly verify a complete `.hkvnode` record (`header || payload`).
/// Validates magic, format_version, reserved=0, bounds, optional expected_node_key, and SHA-256.
pub fn verifyRecord(
    record: []const u8,
    expected_node_key: ?*const [32]u8,
) error{
    TooShort,
    BadMagic,
    UnsupportedVersion,
    MalformedHeader,
    KeyMismatch,
    LengthMismatch,
    ChecksumMismatch,
}!RadixNodeHeader {
    if (record.len < NODE_HEADER_BYTES) return error.TooShort;
    if (!mem.eql(u8, record[0..4], &NODE_MAGIC)) return error.BadMagic;

    const fmt_ver = mem.readInt(u32, record[4..8], .little);
    if (fmt_ver != RADIX_FORMAT_VERSION) return error.UnsupportedVersion;

    const page_tokens = mem.readInt(u32, record[8..12], .little);
    const n_tokens = mem.readInt(u32, record[12..16], .little);
    const flags = mem.readInt(u32, record[16..20], .little);
    const depth_pages = mem.readInt(u32, record[20..24], .little);
    const prefix_tokens = mem.readInt(u64, record[24..32], .little);
    const kv_bytes = mem.readInt(u64, record[32..40], .little);
    const index_bytes = mem.readInt(u64, record[40..48], .little);
    const recurrent_bytes = mem.readInt(u64, record[48..56], .little);
    const reserved = mem.readInt(u64, record[56..64], .little);

    if (reserved != 0 or page_tokens == 0 or n_tokens == 0 or n_tokens > page_tokens or depth_pages == 0) {
        return error.MalformedHeader;
    }

    const hdr = RadixNodeHeader{
        .format_version = fmt_ver,
        .page_tokens = page_tokens,
        .n_tokens = n_tokens,
        .flags = flags,
        .depth_pages = depth_pages,
        .prefix_tokens = prefix_tokens,
        .kv_bytes = kv_bytes,
        .index_bytes = index_bytes,
        .recurrent_bytes = recurrent_bytes,
        .node_key = record[64..96].*,
        .parent_key = record[96..128].*,
        .payload_sha256 = record[128..160].*,
    };

    if (expected_node_key) |exp_k| {
        if (!crypto.timing_safe.eql([32]u8, hdr.node_key, exp_k.*)) {
            return error.KeyMismatch;
        }
    }

    const sum1 = math.add(u64, kv_bytes, index_bytes) catch return error.LengthMismatch;
    const total_payload_u64 = math.add(u64, sum1, recurrent_bytes) catch return error.LengthMismatch;
    const total_rec_u64 = math.add(u64, @as(u64, NODE_HEADER_BYTES), total_payload_u64) catch return error.LengthMismatch;
    if (total_rec_u64 != @as(u64, @intCast(record.len))) {
        return error.LengthMismatch;
    }

    const actual_sha = computePayloadSha256(record[NODE_HEADER_BYTES..]);
    if (!crypto.timing_safe.eql([32]u8, hdr.payload_sha256, actual_sha)) {
        return error.ChecksumMismatch;
    }
    return hdr;
}

// ---------------------------------------------------------------------------
// 3. SIMD Certified [L, U] Screening over Packed INT8 `.xq` Exact-Select Index
//    Record layout: [Di bytes int8 codes | 2B f16_le scale | 2B f16_le rho]
//    Stride: Di + 4 bytes (132 B/key at Di=128), exact parity with PR #26.
// ---------------------------------------------------------------------------

const Vec4f = @Vector(4, f32);
const Vec4i = @Vector(4, i32);

inline fn readF16AsF64(ptr: [*]const u8) f64 {
    const bits = mem.readInt(u16, ptr[0..2], .little);
    const h: f16 = @bitCast(bits);
    const f: f32 = @floatCast(h);
    return @as(f64, f);
}

inline fn dotF32I8Simd(q: [*]const f32, codes: [*]const i8, dim: usize) f32 {
    var acc: Vec4f = @splat(0.0);
    var d: usize = 0;
    while (d + 4 <= dim) : (d += 4) {
        const c4: @Vector(4, i8) = codes[d..][0..4].*;
        const cf: Vec4f = @floatFromInt(@as(Vec4i, c4));
        const qv: Vec4f = q[d..][0..4].*;
        acc = @mulAdd(Vec4f, qv, cf, acc);
    }
    var s: f32 = @reduce(.Add, acc);
    while (d < dim) : (d += 1) {
        const cf: f32 = @floatFromInt(codes[d]);
        s += q[d] * cf;
    }
    return s;
}

inline fn codesL2F64(codes: [*]const i8, dim: usize) f64 {
    var acc: Vec4f = @splat(0.0);
    var d: usize = 0;
    while (d + 4 <= dim) : (d += 4) {
        const c4: @Vector(4, i8) = codes[d..][0..4].*;
        const cf: Vec4f = @floatFromInt(@as(Vec4i, c4));
        acc = @mulAdd(Vec4f, cf, cf, acc);
    }
    var s: f32 = @reduce(.Add, acc);
    while (d < dim) : (d += 1) {
        const cf: f32 = @floatFromInt(codes[d]);
        s += cf * cf;
    }
    return @as(f64, @sqrt(s));
}

/// Idiomatic Zig API: certified `[lo, hi]` bounds around `sum_h relu(q_h . k) * inv_sq`
/// over `n_keys` packed `Di + 4` byte `.xq` records (`codes[Di] int8, scale f16, rho f16`).
pub fn scoreXqBounds(
    q_f: []const f32,
    h_idx: usize,
    di: usize,
    raw_xq: []const u8,
    rec_stride: usize,
    n_keys: usize,
    inv_sq: f64,
    out_lo: []f64,
    out_hi: []f64,
) c_int {
    if (n_keys == 0) return 0;
    if (h_idx == 0 or di == 0 or rec_stride < di + 4) return -1;
    if (q_f.len < h_idx * di) return -1;
    if (raw_xq.len < n_keys * rec_stride) return -1;
    if (out_lo.len < n_keys or out_hi.len < n_keys) return -1;

    var stack_ql2: [64]f64 = undefined;
    var heap_ql2: ?[]f64 = null;
    const q_l2: []f64 = if (h_idx <= stack_ql2.len)
        stack_ql2[0..h_idx]
    else blk: {
        const b = std.heap.c_allocator.alloc(f64, h_idx) catch return -1;
        heap_ql2 = b;
        break :blk b;
    };
    defer if (heap_ql2) |b| std.heap.c_allocator.free(b);

    var h: usize = 0;
    while (h < h_idx) : (h += 1) {
        var s2: f64 = 0.0;
        var d: usize = 0;
        while (d < di) : (d += 1) {
            const v: f64 = @as(f64, q_f[h * di + d]);
            s2 += v * v;
        }
        q_l2[h] = @sqrt(s2);
    }

    const c_d: f64 = @as(f64, @floatFromInt(di + 4)) * math.ldexp(@as(f64, 1.0), -22);
    const lo_mul: f64 = inv_sq * (1.0 - math.ldexp(@as(f64, 1.0), -18));
    const hi_mul: f64 = inv_sq * (1.0 + math.ldexp(@as(f64, 1.0), -18));

    var k: usize = 0;
    while (k < n_keys) : (k += 1) {
        const rec = raw_xq.ptr + k * rec_stride;
        const codes: [*]const i8 = @ptrCast(rec);
        const s64 = readF16AsF64(rec + di);
        const r64 = readF16AsF64(rec + di + 2);
        const kt_l2 = codesL2F64(codes, di) * s64;
        const err_factor = r64 + c_d * (kt_l2 + r64);

        var sum_lo: f64 = 0.0;
        var sum_hi: f64 = 0.0;
        h = 0;
        while (h < h_idx) : (h += 1) {
            const dot32 = dotF32I8Simd(q_f.ptr + h * di, codes, di);
            const a = @as(f64, dot32) * s64;
            const e = q_l2[h] * err_factor;
            const lo_h = a - e;
            const hi_h = a + e;
            if (lo_h > 0.0) sum_lo += lo_h;
            if (hi_h > 0.0) sum_hi += hi_h;
        }
        out_lo[k] = sum_lo * lo_mul;
        out_hi[k] = sum_hi * hi_mul;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 4. C ABI Exports (linked via libhkv_native for Python & C/CUDA callers)
// ---------------------------------------------------------------------------

pub export fn hkv_radix_abi_version() c_int {
    return RADIX_ABI_VERSION;
}

pub export fn hkv_radix_root_key(
    format_version: u32,
    page_tokens: u32,
    model_fp32_opt: ?[*]const u8,
    schema_hash32_opt: ?[*]const u8,
    out_key32_opt: ?[*]u8,
) c_int {
    if (format_version == 0 or page_tokens == 0) return -1;
    const mfp = model_fp32_opt orelse return -1;
    const shp = schema_hash32_opt orelse return -1;
    const out = out_key32_opt orelse return -1;
    const k = computeRootKey(format_version, page_tokens, mfp[0..32], shp[0..32]);
    @memcpy(out[0..32], &k);
    return 0;
}

pub export fn hkv_radix_chain_key(
    parent_key32_opt: ?[*]const u8,
    token_ids_opt: ?[*]const u32,
    n_tokens: usize,
    out_key32_opt: ?[*]u8,
) c_int {
    const parent = parent_key32_opt orelse return -1;
    const out = out_key32_opt orelse return -1;
    if (n_tokens == 0 or n_tokens > 0x3FFFFFFF) return -1;
    const tids = token_ids_opt orelse return -1;
    const k = computeChainKey(parent[0..32], tids[0..n_tokens]);
    @memcpy(out[0..32], &k);
    return 0;
}

pub export fn hkv_radix_chain_pages(
    root_key32_opt: ?[*]const u8,
    token_ids_opt: ?[*]const u32,
    n_tokens: usize,
    page_tokens: u32,
    out_keys32_opt: ?[*]u8,
    max_pages: usize,
) isize {
    if (page_tokens == 0) return -1;
    if (n_tokens == 0) return 0;
    const root = root_key32_opt orelse return -1;
    const tids = token_ids_opt orelse return -1;
    const out = out_keys32_opt orelse return -1;
    const pt: usize = @intCast(page_tokens);
    const n_pages = (n_tokens + pt - 1) / pt;
    if (n_pages > max_pages) return -2;

    var cur: [32]u8 = root[0..32].*;
    var p: usize = 0;
    while (p < n_pages) : (p += 1) {
        const lo = p * pt;
        const hi = @min(lo + pt, n_tokens);
        cur = computeChainKey(&cur, tids[lo..hi]);
        @memcpy(out[p * 32 ..][0..32], &cur);
    }
    return @intCast(n_pages);
}

pub export fn hkv_radix_encode_header(
    header_out160_opt: ?[*]u8,
    format_version: u32,
    page_tokens: u32,
    n_tokens: u32,
    flags: u32,
    depth_pages: u32,
    prefix_tokens: u64,
    kv_bytes: u64,
    index_bytes: u64,
    recurrent_bytes: u64,
    node_key32_opt: ?[*]const u8,
    parent_key32_opt: ?[*]const u8,
    payload_opt: ?[*]const u8,
    payload_len: usize,
) c_int {
    const out_h = header_out160_opt orelse return -1;
    const nk = node_key32_opt orelse return -1;
    const pk = parent_key32_opt orelse return -1;
    if (format_version != RADIX_FORMAT_VERSION or page_tokens == 0 or n_tokens == 0 or n_tokens > page_tokens or depth_pages == 0) {
        return -1;
    }
    const s1 = math.add(u64, kv_bytes, index_bytes) catch return -1;
    const total = math.add(u64, s1, recurrent_bytes) catch return -1;
    if (total != @as(u64, @intCast(payload_len))) return -2;

    var payload_sha: [32]u8 = undefined;
    if (payload_len == 0) {
        payload_sha = computePayloadSha256(&.{});
    } else {
        const p_ptr = payload_opt orelse return -1;
        payload_sha = computePayloadSha256(p_ptr[0..payload_len]);
    }
    encodeHeader(.{
        .format_version = format_version,
        .page_tokens = page_tokens,
        .n_tokens = n_tokens,
        .flags = flags,
        .depth_pages = depth_pages,
        .prefix_tokens = prefix_tokens,
        .kv_bytes = kv_bytes,
        .index_bytes = index_bytes,
        .recurrent_bytes = recurrent_bytes,
        .node_key = nk[0..32].*,
        .parent_key = pk[0..32].*,
        .payload_sha256 = payload_sha,
    }, out_h[0..NODE_HEADER_BYTES]);
    return 0;
}

pub export fn hkv_radix_verify_record(
    record_opt: ?[*]const u8,
    record_len: usize,
    expected_node_key32_opt: ?[*]const u8,
    out_page_tokens: ?*u32,
    out_n_tokens: ?*u32,
    out_flags: ?*u32,
    out_depth_pages: ?*u32,
    out_prefix_tokens: ?*u64,
    out_kv_bytes: ?*u64,
    out_index_bytes: ?*u64,
    out_recurrent_bytes: ?*u64,
    out_node_key32: ?[*]u8,
    out_parent_key32: ?[*]u8,
) c_int {
    const rec_ptr = record_opt orelse return -1;
    const exp_ptr: ?*const [32]u8 = if (expected_node_key32_opt) |p| p[0..32] else null;
    const hdr = verifyRecord(rec_ptr[0..record_len], exp_ptr) catch |err| switch (err) {
        error.TooShort => return -2,
        error.BadMagic => return -3,
        error.UnsupportedVersion => return -4,
        error.MalformedHeader => return -5,
        error.KeyMismatch => return -6,
        error.LengthMismatch => return -7,
        error.ChecksumMismatch => return -8,
    };
    if (out_page_tokens) |p| p.* = hdr.page_tokens;
    if (out_n_tokens) |p| p.* = hdr.n_tokens;
    if (out_flags) |p| p.* = hdr.flags;
    if (out_depth_pages) |p| p.* = hdr.depth_pages;
    if (out_prefix_tokens) |p| p.* = hdr.prefix_tokens;
    if (out_kv_bytes) |p| p.* = hdr.kv_bytes;
    if (out_index_bytes) |p| p.* = hdr.index_bytes;
    if (out_recurrent_bytes) |p| p.* = hdr.recurrent_bytes;
    if (out_node_key32) |p| @memcpy(p[0..32], &hdr.node_key);
    if (out_parent_key32) |p| @memcpy(p[0..32], &hdr.parent_key);
    return 0;
}

pub export fn hkv_radix_score_xq_bounds(
    q_f_opt: ?[*]const f32,
    h_idx_i: c_int,
    di_i: c_int,
    raw_xq_opt: ?[*]const u8,
    rec_stride: usize,
    n_keys: usize,
    inv_sq: f64,
    out_lo_opt: ?[*]f64,
    out_hi_opt: ?[*]f64,
) c_int {
    if (n_keys == 0) return 0;
    const q_f = q_f_opt orelse return -1;
    const raw_xq = raw_xq_opt orelse return -1;
    const out_lo = out_lo_opt orelse return -1;
    const out_hi = out_hi_opt orelse return -1;
    if (h_idx_i <= 0 or di_i <= 0) return -1;
    const h_idx: usize = @intCast(h_idx_i);
    const di: usize = @intCast(di_i);
    const q_total = math.mul(usize, h_idx, di) catch return -1;
    const xq_total = math.mul(usize, n_keys, rec_stride) catch return -1;
    return scoreXqBounds(
        q_f[0..q_total],
        h_idx,
        di,
        raw_xq[0..xq_total],
        rec_stride,
        n_keys,
        inv_sq,
        out_lo[0..n_keys],
        out_hi[0..n_keys],
    );
}

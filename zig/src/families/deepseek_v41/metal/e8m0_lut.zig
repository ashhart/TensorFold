//! Lossless 2-bit Top-3 LUT + sorted escape-table compression for MXFP4 E8M0 scale tensors.
const std = @import("std");

pub const MAGIC: u8 = 0xE8;
pub const HEADER_BYTES: usize = 16;

/// DeepSeek-V4.1-Flash single MXFP4 matrix dimensions (H=5120, N=2304 -> 11,796,480 weights, 368,640 E8M0 scales).
pub const SLAB_WEIGHT_BYTES: usize = 5_898_240;
pub const SLAB_SCALE_RAW_BYTES: usize = 368_640;
pub const SLAB_SCALE_PACKED_BYTES: usize = SLAB_SCALE_RAW_BYTES / 4; // 92,160 B

/// 16 KiB-aligned compressed single-matrix slab (`367 * 16 KiB = 6,012,928 B`, saving `262,144 B` / `256 KiB` vs
pub const SLAB_BYTES_LUT: usize = 6_012_928;
pub const TRIPLE_SLAB_BYTES_LUT: usize = 3 * SLAB_BYTES_LUT; // 18,038,784 B (saves 786,432 B per triple expert)

/// Scale budget inside `SLAB_BYTES_LUT` after `SLAB_WEIGHT_BYTES` (`114,688 B`, holding up to `5,628` escapes =
pub const SLAB_LUT_BUDGET_BYTES: usize = SLAB_BYTES_LUT - SLAB_WEIGHT_BYTES;
pub const SLAB_LUT_MAX_ESC: usize = (SLAB_LUT_BUDGET_BYTES - HEADER_BYTES - SLAB_SCALE_PACKED_BYTES) / 4;

/// Default policy for `TF_DSV41_E8M0_LUT` (updated after Apple Silicon A/B/B/A validation).
pub const default_enabled: bool = false;

pub fn parseEnabledEnv(raw_opt: ?[]const u8) bool {
    const raw = raw_opt orelse return default_enabled;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return default_enabled;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "yes") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "no") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    return default_enabled;
}

pub fn enabled() bool {
    return @import("sys").environment.read(bool, "TF_DSV41_E8M0_LUT", default_enabled) catch default_enabled;
}

pub const EncodeStats = struct {
    lut: [3]u8,
    n_esc: u32,
    encoded_bytes: usize,
};

pub const EncodeError = error{
    TooManyScales,
    BufferTooSmall,
    EscapeOverflow,
};

/// Minimum 4-byte-aligned packed code byte length for `total` scales.
pub inline fn packedBytesFor(total: usize) usize {
    return std.mem.alignForward(usize, (total + 3) / 4, 4);
}

/// Exact encoded byte size for `total` scales and `n_esc` escapes.
pub inline fn encodedBytesFor(total: usize, n_esc: usize) usize {
    return HEADER_BYTES + packedBytesFor(total) + n_esc * 4;
}

/// Analyze `raw` E8M0 scale bytes and find the top-3 most frequent codes + exact outlier count.
pub fn analyze(raw: []const u8) struct { lut: [3]u8, n_esc: u32 } {
    var counts: [256]u32 = @splat(0);
    for (raw) |b| counts[b] += 1;

    var top_val: [3]u8 = .{ 120, 121, 119 };
    var top_cnt: [3]u32 = .{ 0, 0, 0 };
    for (counts, 0..) |cnt, code| {
        if (cnt == 0) continue;
        const c: u8 = @intCast(code);
        if (cnt > top_cnt[0]) {
            top_cnt[2] = top_cnt[1];
            top_val[2] = top_val[1];
            top_cnt[1] = top_cnt[0];
            top_val[1] = top_val[0];
            top_cnt[0] = cnt;
            top_val[0] = c;
        } else if (cnt > top_cnt[1]) {
            top_cnt[2] = top_cnt[1];
            top_val[2] = top_val[1];
            top_cnt[1] = cnt;
            top_val[1] = c;
        } else if (cnt > top_cnt[2]) {
            top_cnt[2] = cnt;
            top_val[2] = c;
        }
    }
    const covered: usize = @as(usize, top_cnt[0]) + @as(usize, top_cnt[1]) + @as(usize, top_cnt[2]);
    const n_esc: u32 = @intCast(raw.len - covered);
    return .{ .lut = top_val, .n_esc = n_esc };
}

/// Encode `raw` E8M0 scale bytes into `dst` (strictly 0-ULP lossless). Fails with `error.EscapeOverflow` if `n_esc >
pub fn encode(raw: []const u8, dst: []u8, max_esc: usize) EncodeError!EncodeStats {
    if (raw.len >= (@as(usize, 1) << 24)) return error.TooManyScales;
    const info = analyze(raw);
    if (info.n_esc > max_esc) return error.EscapeOverflow;
    const packed_len = packedBytesFor(raw.len);
    const need = HEADER_BYTES + packed_len + @as(usize, info.n_esc) * 4;
    if (dst.len < need) return error.BufferTooSmall;

    // 256-entry lookup map: 0, 1, 2 for top-3 codes; 3 for escape.
    var code_map: [256]u8 = @splat(3);
    code_map[info.lut[2]] = 2;
    code_map[info.lut[1]] = 1;
    code_map[info.lut[0]] = 0;

    // Header (16 B)
    dst[0] = info.lut[0];
    dst[1] = info.lut[1];
    dst[2] = info.lut[2];
    dst[3] = MAGIC;
    std.mem.writeInt(u32, dst[4..8], info.n_esc, .little);
    std.mem.writeInt(u32, dst[8..12], @intCast(raw.len), .little);
    std.mem.writeInt(u32, dst[12..16], 0, .little);

    const packed_dst = dst[HEADER_BYTES..][0..packed_len];
    const esc_dst = dst[HEADER_BYTES + packed_len ..][0 .. @as(usize, info.n_esc) * 4];
    var esc_i: usize = 0;

    // Pack 4 scales per byte in a tight inner loop (escape branch taken ~0.011% of the time).
    const full_quads = raw.len / 4;
    for (0..full_quads) |q| {
        const idx0 = q * 4;
        const b0 = raw[idx0 + 0];
        const b1 = raw[idx0 + 1];
        const b2 = raw[idx0 + 2];
        const b3 = raw[idx0 + 3];
        const c0 = code_map[b0];
        const c1 = code_map[b1];
        const c2 = code_map[b2];
        const c3 = code_map[b3];
        packed_dst[q] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        if ((c0 == 3) or (c1 == 3) or (c2 == 3) or (c3 == 3)) {
            if (c0 == 3) {
                std.mem.writeInt(u32, esc_dst[esc_i * 4 ..][0..4], (@as(u32, @intCast(idx0 + 0)) << 8) | b0, .little);
                esc_i += 1;
            }
            if (c1 == 3) {
                std.mem.writeInt(u32, esc_dst[esc_i * 4 ..][0..4], (@as(u32, @intCast(idx0 + 1)) << 8) | b1, .little);
                esc_i += 1;
            }
            if (c2 == 3) {
                std.mem.writeInt(u32, esc_dst[esc_i * 4 ..][0..4], (@as(u32, @intCast(idx0 + 2)) << 8) | b2, .little);
                esc_i += 1;
            }
            if (c3 == 3) {
                std.mem.writeInt(u32, esc_dst[esc_i * 4 ..][0..4], (@as(u32, @intCast(idx0 + 3)) << 8) | b3, .little);
                esc_i += 1;
            }
        }
    }
    const rem_start = full_quads * 4;
    if (rem_start < raw.len) {
        var byte: u8 = 0;
        for (rem_start..raw.len) |idx| {
            const b = raw[idx];
            const c = code_map[b];
            const sh: u3 = @intCast((idx - rem_start) * 2);
            byte |= c << sh;
            if (c == 3) {
                std.mem.writeInt(u32, esc_dst[esc_i * 4 ..][0..4], (@as(u32, @intCast(idx)) << 8) | b, .little);
                esc_i += 1;
            }
        }
        packed_dst[full_quads] = byte;
        for (full_quads + 1..packed_len) |zi| packed_dst[zi] = 0;
    } else {
        for (full_quads..packed_len) |zi| packed_dst[zi] = 0;
    }
    std.debug.assert(esc_i == info.n_esc);

    return .{ .lut = info.lut, .n_esc = info.n_esc, .encoded_bytes = need };
}

/// CPU reference decoder matching `experts_kimi.metal:k3_scale_at` bit-for-bit.
pub fn decodeAt(encoded: []const u8, idx: usize) u8 {
    std.debug.assert(encoded.len >= HEADER_BYTES and encoded[3] == MAGIC);
    const n_esc = std.mem.readInt(u32, encoded[4..8], .little);
    const total = std.mem.readInt(u32, encoded[8..12], .little);
    std.debug.assert(idx < total);
    const packed_len = packedBytesFor(total);
    const packed_src = encoded[HEADER_BYTES..][0..packed_len];
    const sh: u3 = @intCast((idx & 3) * 2);
    const code = (packed_src[idx >> 2] >> sh) & 3;
    if (code < 3) return encoded[code];

    const esc_base = HEADER_BYTES + packed_len;
    var lo: u32 = 0;
    var hi: u32 = n_esc;
    const key: u32 = @intCast(idx);
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        const entry = std.mem.readInt(u32, encoded[esc_base + @as(usize, mid) * 4 ..][0..4], .little);
        const k = entry >> 8;
        if (k < key) {
            lo = mid + 1;
        } else if (k > key) {
            hi = mid;
        } else {
            return @truncate(entry & 0xFF);
        }
    }
    unreachable;
}

test "e8m0_lut: realistic DeepSeek-V4.1 distribution round-trips 0-ULP exact" {
    const t = std.testing;
    const n = SLAB_SCALE_RAW_BYTES;
    const raw = try t.allocator.alloc(u8, n);
    defer t.allocator.free(raw);
    const dst = try t.allocator.alloc(u8, SLAB_LUT_BUDGET_BYTES);
    defer t.allocator.free(dst);

    var prng = std.Random.DefaultPrng.init(0xD541_E800);
    const rand = prng.random();
    for (raw) |*b| {
        const r = rand.intRangeLessThan(u32, 0, 100000);
        b.* = if (r < 65200) 120 else if (r < 99830) 121 else if (r < 99970) 119 else if (r < 99995) 122 else @intCast(rand.int(u8));
    }
    // Inject adversarial edge bytes (0, 1, 240, 241, 254, 255 NaN) at first/last positions.
    raw[0] = 0;
    raw[1] = 255;
    raw[2] = 241;
    raw[n - 1] = 254;

    const st = try encode(raw, dst, SLAB_LUT_MAX_ESC);
    try t.expectEqual(@as(u8, 120), st.lut[0]);
    try t.expectEqual(@as(u8, 121), st.lut[1]);
    try t.expectEqual(@as(u8, 119), st.lut[2]);
    try t.expect(st.n_esc < 256);
    try t.expect(st.encoded_bytes < 94_000); // > 3.9x smaller than 368,640 B!

    for (raw, 0..) |want, i| {
        try t.expectEqual(want, decodeAt(dst[0..st.encoded_bytes], i));
    }
}

test "e8m0_lut: constant, 2-value, non-multiple-of-4, and EscapeOverflow cases" {
    const t = std.testing;
    // Constant matrix (0 escapes)
    var raw_const: [13]u8 = @splat(120);
    var buf: [256]u8 = undefined;
    const st0 = try encode(&raw_const, &buf, 0);
    try t.expectEqual(@as(u32, 0), st0.n_esc);
    for (raw_const, 0..) |w, i| try t.expectEqual(w, decodeAt(buf[0..st0.encoded_bytes], i));

    // All 256 distinct bytes: fails cleanly with EscapeOverflow when capped below 253, succeeds when uncapped.
    var all256: [256]u8 = undefined;
    for (&all256, 0..) |*b, i| b.* = @intCast(i);
    var big: [4096]u8 = undefined;
    try t.expectError(error.EscapeOverflow, encode(&all256, &big, 252));
    const st256 = try encode(&all256, &big, 253);
    try t.expectEqual(@as(u32, 253), st256.n_esc);
    for (all256, 0..) |w, i| try t.expectEqual(w, decodeAt(big[0..st256.encoded_bytes], i));
}

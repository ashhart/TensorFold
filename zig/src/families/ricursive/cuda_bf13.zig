//! Lossless 13-bit stored BF16 codec (BF13) for Ripple CUDA matmuls: 64x64 tiles pack at gap <= 31 or stay raw.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const cfg = @import("config.zig");

pub const tile_n: usize = 64;
pub const tile_k: usize = cuda.qmmf.group;
pub const tile_elems: usize = tile_n * tile_k;
pub const max_exp_gap: u8 = 31;
pub const sm_bytes: usize = tile_elems;
pub const exp_bytes: usize = tile_elems * 5 / 8;
pub const packed_tile_bytes: usize = sm_bytes + exp_bytes;
pub const raw_tile_bytes: usize = tile_elems * @sizeOf(u16);
const max_pack_workers: usize = 16;

pub const PackError = error{ BufferTooSmall, InvalidShape };
pub const UnpackError = error{ TruncatedTile, ExponentUnderflow, InvalidShape };

/// Per-tile header recording the group top exponent, raw fallback flag, and byte offset in payload.
pub const TileMeta = struct {
    offset: usize,
    top_exp: u8,
    raw: bool,
};

pub const ExpRange = struct { min_e: u8, max_e: u8 };

pub const TilePackResult = struct {
    top_exp: u8,
    raw: bool,
    written: usize,
};

/// Extract the 8-bit IEEE/BF16 exponent field from a BF16 bit pattern.
pub inline fn bf16Exp(word: u16) u8 {
    return @truncate(word >> 7);
}

/// Minimum and maximum 8-bit BF16 exponents across one 64x64 tile group.
pub fn exponentRange(words: *const [tile_elems]u16) ExpRange {
    var min_e: u8 = 255;
    var max_e: u8 = 0;
    for (words) |w| {
        const e = bf16Exp(w);
        if (e < min_e) min_e = e;
        if (e > max_e) max_e = e;
    }
    return .{ .min_e = min_e, .max_e = max_e };
}

/// True iff every weight in the tile group lies within 31 exponents of its top exponent.
pub fn tilePackable(words: *const [tile_elems]u16) bool {
    const r = exponentRange(words);
    return (r.max_e - r.min_e) <= max_exp_gap;
}

/// Pack one 64x64 tile group into BF13 (6,656 B) when gap <= 31, else raw BF16 (8,192 B).
pub fn packTile(words: *const [tile_elems]u16, dst: []u8) error{BufferTooSmall}!TilePackResult {
    const r = exponentRange(words);
    if ((r.max_e - r.min_e) > max_exp_gap) {
        if (dst.len < raw_tile_bytes) return error.BufferTooSmall;
        for (words, 0..) |w, i| std.mem.writeInt(u16, dst[i * 2 ..][0..2], w, .little);
        return .{ .top_exp = r.max_e, .raw = true, .written = raw_tile_bytes };
    }
    if (dst.len < packed_tile_bytes) return error.BufferTooSmall;
    const sm_dst = dst[0..sm_bytes];
    const exp_dst = dst[sm_bytes..packed_tile_bytes];
    const top = r.max_e;
    var g: usize = 0;
    while (g < tile_elems / 8) : (g += 1) {
        const base = g * 8;
        var bits: u40 = 0;
        inline for (0..8) |j| {
            const w = words[base + j];
            sm_dst[base + j] = @as(u8, @truncate((w >> 8) & 0x80)) | @as(u8, @truncate(w & 0x7F));
            const delta: u5 = @intCast(top - bf16Exp(w));
            bits |= @as(u40, delta) << @intCast(j * 5);
        }
        std.mem.writeInt(u40, exp_dst[g * 5 ..][0..5], bits, .little);
    }
    return .{ .top_exp = top, .raw = false, .written = packed_tile_bytes };
}

/// Rebuild every BF16 bit of one 64x64 tile group from its packed BF13 or raw BF16 payload.
pub fn unpackTile(src: []const u8, top_exp: u8, raw: bool, out: *[tile_elems]u16) error{ TruncatedTile, ExponentUnderflow }!void {
    if (raw) {
        if (src.len < raw_tile_bytes) return error.TruncatedTile;
        for (out, 0..) |*w, i| w.* = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
        return;
    }
    if (src.len < packed_tile_bytes) return error.TruncatedTile;
    const sm_src = src[0..sm_bytes];
    const exp_src = src[sm_bytes..packed_tile_bytes];
    var g: usize = 0;
    while (g < tile_elems / 8) : (g += 1) {
        const base = g * 8;
        const bits = std.mem.readInt(u40, exp_src[g * 5 ..][0..5], .little);
        inline for (0..8) |j| {
            const delta: u8 = @intCast((bits >> @intCast(j * 5)) & 0x1F);
            if (delta > top_exp) return error.ExponentUnderflow;
            const e: u16 = top_exp - delta;
            const sm = sm_src[base + j];
            out[base + j] = (@as(u16, sm & 0x80) << 8) | (e << 7) | @as(u16, sm & 0x7F);
        }
    }
}

/// A full BF16 projection packed into qmmf m16n8k16 64x64 tile groups with per-tile raw fallback.
pub const PackedMatrix = struct {
    n: usize,
    k: usize,
    npad: usize,
    tiles: []TileMeta,
    payload: []u8,
    packed_tiles: usize,
    raw_tiles: usize,

    pub fn deinit(m: *PackedMatrix, gpa: std.mem.Allocator) void {
        gpa.free(m.payload);
        gpa.free(m.tiles);
        m.* = undefined;
    }

    /// Total host/device bytes for payload plus tile headers.
    pub fn byteSize(m: *const PackedMatrix) usize {
        return m.payload.len + m.tiles.len * @sizeOf(TileMeta);
    }

    /// Rebuild the exact qmmf.packBf16 output word buffer bit-for-bit.
    pub fn unpack(m: *const PackedMatrix, out: []u16) UnpackError!void {
        if (out.len != m.npad * m.k) return error.InvalidShape;
        for (m.tiles, 0..) |meta, tg| {
            const need = if (meta.raw) raw_tile_bytes else packed_tile_bytes;
            if (meta.offset > m.payload.len or m.payload.len - meta.offset < need) return error.TruncatedTile;
            const dst: *[tile_elems]u16 = out[tg * tile_elems ..][0..tile_elems];
            try unpackTile(m.payload[meta.offset .. meta.offset + need], meta.top_exp, meta.raw, dst);
        }
    }
};

fn tileRangeEnd(total: usize, workers: usize, idx: usize) usize {
    return total / workers * (idx + 1) + total % workers * (idx + 1) / workers;
}

fn packRange(qmmf_words: []const u16, tiles: []const TileMeta, payload: []u8, workers: usize, idx: usize) void {
    const from = if (idx == 0) 0 else tileRangeEnd(tiles.len, workers, idx - 1);
    const to = tileRangeEnd(tiles.len, workers, idx);
    for (from..to) |tg| {
        const meta = tiles[tg];
        const need = if (meta.raw) raw_tile_bytes else packed_tile_bytes;
        const src: *const [tile_elems]u16 = qmmf_words[tg * tile_elems ..][0..tile_elems];
        const res = packTile(src, payload[meta.offset .. meta.offset + need]) catch unreachable;
        std.debug.assert(res.raw == meta.raw and res.top_exp == meta.top_exp and res.written == need);
    }
}

/// Pack a row-major [n, k] BF16 matrix into qmmf 64x64 BF13 tiles across up to `max_threads` workers.
pub fn packMatrixWorkers(
    gpa: std.mem.Allocator,
    w: []const u16,
    n: usize,
    k: usize,
    max_threads: usize,
) (std.mem.Allocator.Error || PackError)!PackedMatrix {
    if (k == 0 or k % tile_k != 0 or w.len != n * k) return error.InvalidShape;
    const npad = std.mem.alignForward(usize, n, 128);
    const total_words = npad * k;
    const n_tiles = total_words / tile_elems;
    const qmmf_words = try gpa.alloc(u16, total_words);
    defer gpa.free(qmmf_words);
    cuda.qmmf.packBf16(qmmf_words, w, n, k);

    const tiles = try gpa.alloc(TileMeta, n_tiles);
    errdefer gpa.free(tiles);

    var total_bytes: usize = 0;
    var packed_tiles: usize = 0;
    var raw_tiles: usize = 0;
    for (tiles, 0..) |*meta, tg| {
        const src: *const [tile_elems]u16 = qmmf_words[tg * tile_elems ..][0..tile_elems];
        const r = exponentRange(src);
        const raw = (r.max_e - r.min_e) > max_exp_gap;
        const need = if (raw) raw_tile_bytes else packed_tile_bytes;
        meta.* = .{ .offset = total_bytes, .top_exp = r.max_e, .raw = raw };
        total_bytes += need;
        if (raw) raw_tiles += 1 else packed_tiles += 1;
    }

    const payload = try gpa.alloc(u8, total_bytes);
    errdefer gpa.free(payload);

    if (n_tiles > 0) {
        const workers = @min(std.math.clamp(max_threads, 1, max_pack_workers), n_tiles);
        var pool: [max_pack_workers]?std.Thread = @splat(null);
        for (1..workers) |i| {
            if (builtin.single_threaded) break;
            pool[i] = std.Thread.spawn(.{ .stack_size = 1 << 20 }, packRange, .{ qmmf_words, tiles, payload, workers, i }) catch null;
        }
        packRange(qmmf_words, tiles, payload, workers, 0);
        for (1..workers) |i| {
            if (pool[i]) |t| t.join() else packRange(qmmf_words, tiles, payload, workers, i);
        }
    }

    return .{
        .n = n,
        .k = k,
        .npad = npad,
        .tiles = tiles,
        .payload = payload,
        .packed_tiles = packed_tiles,
        .raw_tiles = raw_tiles,
    };
}

/// Pack a row-major [n, k] BF16 matrix into BF13 using a default multi-threaded worker count.
pub fn packMatrix(gpa: std.mem.Allocator, w: []const u16, n: usize, k: usize) (std.mem.Allocator.Error || PackError)!PackedMatrix {
    const cpus = std.Thread.getCpuCount() catch 1;
    return packMatrixWorkers(gpa, w, n, k, @min(cpus, 8));
}

/// Raw BF16 bytes of Ripple's qmmf matmul projections (head + per-layer qkg, v, o; excludes embed and norms).
pub fn bf16ProjectionBytes(c: cfg.Config) usize {
    const h = c.hidden;
    const qkg = 2 * c.queryWidth() + c.kvWidth();
    const per_layer = (qkg + c.kvWidth()) * h * 2 + h * c.queryWidth() * 2;
    return c.vocab * h * 2 + c.layers * per_layer;
}

/// Device bytes when all Ripple BF16 matmul tile groups pack at 13 bits/weight (plus TileMeta headers).
pub fn deviceBytesPacked(c: cfg.Config, raw_device_bytes: usize) usize {
    const proj_raw = bf16ProjectionBytes(c);
    const tiles = proj_raw / raw_tile_bytes;
    const rem = proj_raw % raw_tile_bytes;
    const proj_bf13 = tiles * (packed_tile_bytes + @sizeOf(TileMeta)) + rem;
    return raw_device_bytes - proj_raw + proj_bf13;
}

const testing = std.testing;

fn makeBf16(sign: u1, exp: u8, mant: u7) u16 {
    return (@as(u16, sign) << 15) | (@as(u16, exp) << 7) | @as(u16, mant);
}

test "ricursive bf13: exponent gap 0 and 31 pack to 6656 B; gap 32 stays raw at 8192 B; all rebuild bit-for-bit" {
    var tile: [tile_elems]u16 = undefined;
    var buf: [raw_tile_bytes]u8 = undefined;
    var out: [tile_elems]u16 = undefined;

    // Gap 0: constant exponent 127 across signs and mantissas.
    for (&tile, 0..) |*w, i| w.* = makeBf16(@truncate(i), 127, @truncate(i * 13 + 5));
    try testing.expect(tilePackable(&tile));
    const r0 = try packTile(&tile, &buf);
    try testing.expect(!r0.raw);
    try testing.expectEqual(@as(u8, 127), r0.top_exp);
    try testing.expectEqual(packed_tile_bytes, r0.written);
    try unpackTile(buf[0..r0.written], r0.top_exp, r0.raw, &out);
    try testing.expectEqualSlices(u16, &tile, &out);

    // Gap 31: exact largest exponent gap that packs (min_e = 100, max_e = 131).
    for (&tile, 0..) |*w, i| w.* = makeBf16(@truncate(i >> 2), @intCast(100 + (i % 32)), @truncate(i * 7 + 1));
    try testing.expect(tilePackable(&tile));
    const r31 = try packTile(&tile, &buf);
    try testing.expect(!r31.raw);
    try testing.expectEqual(@as(u8, 131), r31.top_exp);
    try testing.expectEqual(packed_tile_bytes, r31.written);
    try unpackTile(buf[0..r31.written], r31.top_exp, r31.raw, &out);
    try testing.expectEqualSlices(u16, &tile, &out);

    // Gap 32: one element 32 exponents below top forces raw BF16 fallback (8192 B).
    tile[tile_elems - 1] = makeBf16(1, 132, 0x55);
    try testing.expect(!tilePackable(&tile));
    const r32 = try packTile(&tile, &buf);
    try testing.expect(r32.raw);
    try testing.expectEqual(@as(u8, 132), r32.top_exp);
    try testing.expectEqual(raw_tile_bytes, r32.written);
    try unpackTile(buf[0..r32.written], r32.top_exp, r32.raw, &out);
    try testing.expectEqualSlices(u16, &tile, &out);
}

test "ricursive bf13: edge values (+0, -0, subnormals, inf, NaN payloads) rebuild bit-for-bit in packed and raw tiles" {
    var tile: [tile_elems]u16 = undefined;
    var buf: [raw_tile_bytes]u8 = undefined;
    var out: [tile_elems]u16 = undefined;

    // 1. Zeros (+0.0, -0.0), positive/negative subnormals, and low normals up to e = 31 pack losslessly.
    for (&tile, 0..) |*w, i| {
        w.* = switch (i % 6) {
            0 => 0x0000, // +0.0
            1 => 0x8000, // -0.0
            2 => makeBf16(0, 0, @intCast(1 + (i % 127))), // +subnormal
            3 => makeBf16(1, 0, @intCast(1 + (i % 127))), // -subnormal
            4 => makeBf16(0, @intCast(1 + (i % 31)), @truncate(i)),
            else => makeBf16(1, 31, @truncate(i * 3)),
        };
    }
    const low = try packTile(&tile, &buf);
    try testing.expect(!low.raw);
    try testing.expectEqual(@as(u8, 31), low.top_exp);
    try unpackTile(buf[0..low.written], low.top_exp, low.raw, &out);
    try testing.expectEqualSlices(u16, &tile, &out);

    // 2. Adding a single e = 32 weight pushes gap to 32 -> stays raw and preserves +0/-0/subnormals.
    tile[17] = makeBf16(0, 32, 0);
    const low_raw = try packTile(&tile, &buf);
    try testing.expect(low_raw.raw);
    try unpackTile(buf[0..low_raw.written], low_raw.top_exp, low_raw.raw, &out);
    try testing.expectEqualSlices(u16, &tile, &out);

    // 3. +inf, -inf, quiet/signaling NaN payloads with e = 224..255 (gap 31) pack and preserve exact payloads.
    for (&tile, 0..) |*w, i| {
        w.* = switch (i % 8) {
            0 => 0x7F80, // +inf
            1 => 0xFF80, // -inf
            2 => 0x7FC0, // canonical qNaN
            3 => 0x7F81, // +sNaN payload 1
            4 => 0x7FFF, // +qNaN max payload
            5 => 0xFF81, // -sNaN payload 1
            6 => 0xFFFF, // -qNaN max payload
            else => makeBf16(@truncate(i), 224, @truncate(i)),
        };
    }
    const hi = try packTile(&tile, &buf);
    try testing.expect(!hi.raw);
    try testing.expectEqual(@as(u8, 255), hi.top_exp);
    try unpackTile(buf[0..hi.written], hi.top_exp, hi.raw, &out);
    try testing.expectEqualSlices(u16, &tile, &out);

    // 4. Mixing normal 1.0 (0x3F80) with -0.0 and NaN forces raw fallback and keeps every bit.
    tile[0] = 0x3F80;
    tile[1] = 0x8000;
    const mix = try packTile(&tile, &buf);
    try testing.expect(mix.raw);
    try unpackTile(buf[0..mix.written], mix.top_exp, mix.raw, &out);
    try testing.expectEqualSlices(u16, &tile, &out);
}

test "ricursive bf13: matrix pack/unpack matches qmmf.packBf16 bit-for-bit across mixed tiles and worker counts" {
    const gpa = testing.allocator;
    const n: usize = 70;
    const k: usize = 192;
    const w = try gpa.alloc(u16, n * k);
    defer gpa.free(w);
    for (0..n) |r| {
        for (0..k) |c| {
            // Group 0 packs, group 1 has gap 40 (raw), group 2 packs on rows 0..63 and falls back on padded rows.
            const exp: u8 = if (c < 64)
                @intCast(120 + ((r + c) % 16))
            else if (c < 128)
                (if ((r + c) % 2 == 0) 100 else 140)
            else
                @intCast(115 + ((r * 3 + c) % 12));
            w[r * k + c] = makeBf16(@truncate(r ^ c), exp, @truncate(r * 17 + c * 5));
        }
    }

    const npad = std.mem.alignForward(usize, n, 128);
    const expected = try gpa.alloc(u16, npad * k);
    defer gpa.free(expected);
    cuda.qmmf.packBf16(expected, w, n, k);

    var m1 = try packMatrixWorkers(gpa, w, n, k, 1);
    defer m1.deinit(gpa);
    try testing.expect(m1.packed_tiles > 0);
    try testing.expect(m1.raw_tiles > 0);
    try testing.expectEqual(m1.tiles.len, m1.packed_tiles + m1.raw_tiles);
    try testing.expect(m1.payload.len < expected.len * @sizeOf(u16));

    const rebuilt = try gpa.alloc(u16, expected.len);
    defer gpa.free(rebuilt);
    try m1.unpack(rebuilt);
    try testing.expectEqualSlices(u16, expected, rebuilt);

    // Multi-threaded packing must produce identical metadata and payload bytes.
    for ([_]usize{ 2, 3, 7 }) |workers| {
        var mw = try packMatrixWorkers(gpa, w, n, k, workers);
        defer mw.deinit(gpa);
        try testing.expectEqualSlices(TileMeta, m1.tiles, mw.tiles);
        try testing.expectEqualSlices(u8, m1.payload, mw.payload);
        try mw.unpack(rebuilt);
        try testing.expectEqualSlices(u16, expected, rebuilt);
    }
}

test "ricursive bf13: fail-closed on truncated buffers, exponent underflow, bad shapes, and OOM" {
    var tile: [tile_elems]u16 = @splat(makeBf16(0, 127, 3));
    var small_dst: [packed_tile_bytes - 1]u8 = undefined;
    try testing.expectError(error.BufferTooSmall, packTile(&tile, &small_dst));

    var buf: [raw_tile_bytes]u8 = undefined;
    const res = try packTile(&tile, &buf);
    var out: [tile_elems]u16 = undefined;
    try testing.expectError(error.TruncatedTile, unpackTile(buf[0 .. packed_tile_bytes - 1], res.top_exp, false, &out));
    try testing.expectError(error.TruncatedTile, unpackTile(buf[0 .. raw_tile_bytes - 1], res.top_exp, true, &out));

    // Corrupt tile header with top_exp smaller than encoded delta fails closed with ExponentUnderflow.
    tile[0] = makeBf16(0, 120, 0);
    tile[1] = makeBf16(0, 127, 0); // delta = 7 at element 0
    const r2 = try packTile(&tile, &buf);
    try testing.expectError(error.ExponentUnderflow, unpackTile(buf[0..r2.written], 6, false, &out));

    // Bad matrix shapes fail closed.
    var bad_w: [64 * 32]u16 = @splat(0);
    try testing.expectError(error.InvalidShape, packMatrixWorkers(testing.allocator, &bad_w, 64, 32, 1));
    try testing.expectError(error.InvalidShape, packMatrixWorkers(testing.allocator, &bad_w, 16, 64, 1));

    // Allocation failure leaves zero leaks.
    var ok_w: [64 * 64]u16 = @splat(makeBf16(0, 125, 11));
    const Case = struct {
        fn run(gpa: std.mem.Allocator, src: []const u16) !void {
            var pm = try packMatrixWorkers(gpa, src, 64, 64, 1);
            pm.deinit(gpa);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Case.run, .{&ok_w});
}

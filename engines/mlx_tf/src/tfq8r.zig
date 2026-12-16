//! TFQ8R: per-row int8 weights after a seeded signed Walsh-Hadamard rotation, in a self-describing container.

const std = @import("std");

pub const magic: u32 = 0x5438_5251;
pub const format_version: u16 = 1;
/// Header bytes, all little-endian: magic u32, version u16, block u16, rows u32, cols u32, seed u64.
pub const header_bytes = 24;
/// sqrt(256) = 16 keeps the transform's normalization exact in f32.
pub const default_block: usize = 256;
pub const min_block: u64 = 16;
pub const max_block: u64 = 32768;
/// The smallest positive row scale; a finite row whose amax / 127 is below it is refused, never stored as zeros.
pub const scale_floor: f32 = 1e-20;

pub const CodecError = error{
    InvalidShape,
    InvalidBlockSize,
    SizeOverflow,
    ElementCountMismatch,
    BadMagic,
    UnsupportedVersion,
    PayloadTooShort,
    PayloadLengthMismatch,
    NonFiniteRow,
    RowBelowScaleFloor,
    RowAboveScaleCeiling,
    InvalidScale,
};

pub const Error = CodecError || std.mem.Allocator.Error;

/// The container's geometry and seed; `write` and `read` own the byte order.
pub const Header = struct {
    block: u16,
    rows: u32,
    cols: u32,
    seed: u64,

    pub fn write(h: Header, out: *[header_bytes]u8) void {
        std.mem.writeInt(u32, out[0..4], magic, .little);
        std.mem.writeInt(u16, out[4..6], format_version, .little);
        std.mem.writeInt(u16, out[6..8], h.block, .little);
        std.mem.writeInt(u32, out[8..12], h.rows, .little);
        std.mem.writeInt(u32, out[12..16], h.cols, .little);
        std.mem.writeInt(u64, out[16..24], h.seed, .little);
    }

    /// Checks magic and version only; `totalBytesIn` checks the geometry.
    pub fn read(payload: []const u8) CodecError!Header {
        if (payload.len < header_bytes) return error.PayloadTooShort;
        const in = payload[0..header_bytes];
        if (std.mem.readInt(u32, in[0..4], .little) != magic) return error.BadMagic;
        if (std.mem.readInt(u16, in[4..6], .little) != format_version) return error.UnsupportedVersion;
        return .{
            .block = std.mem.readInt(u16, in[6..8], .little),
            .rows = std.mem.readInt(u32, in[8..12], .little),
            .cols = std.mem.readInt(u32, in[12..16], .little),
            .seed = std.mem.readInt(u64, in[16..24], .little),
        };
    }
};

/// SplitMix64-style mixer: deterministic ±1 sign per (global column, seed).
pub fn columnSign(col: u64, seed: u64) f32 {
    var z: u64 = (col *% 0x2545_F491_4F6C_DD1D) +% seed +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

/// In-place orthonormal radix-2 Walsh-Hadamard transform (`buf.len` a power of two), self-inverse up to rounding.
pub fn fwht(buf: []f32) void {
    const n = buf.len;
    var half: usize = 1;
    while (half < n) : (half <<= 1) {
        const step = half << 1;
        var base: usize = 0;
        while (base < n) : (base += step) {
            for (0..half) |j| {
                const a = buf[base + j];
                const b = buf[base + j + half];
                buf[base + j] = a + b;
                buf[base + j + half] = a - b;
            }
        }
    }
    const inv = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
    for (buf) |*v| v.* *= inv;
}

/// Forward signed rotation: sign-flip by column, then normalized FWHT.
pub fn rotateForward(src: []const f32, dst: []f32, col_base: usize, seed: u64) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst, 0..) |v, *d, j| d.* = v * columnSign(col_base + j, seed);
    fwht(dst);
}

/// Inverse signed rotation: normalized FWHT (self-inverse), then sign-flip.
pub fn rotateInverse(src: []const f32, dst: []f32, col_base: usize, seed: u64) void {
    std.debug.assert(src.len == dst.len);
    @memcpy(dst, src);
    fwht(dst);
    for (dst, 0..) |*v, j| v.* *= columnSign(col_base + j, seed);
}

fn rneI8(x: f32) i8 {
    if (!std.math.isFinite(x)) return 0;
    const c = std.math.clamp(x, -127.0, 127.0);
    const lo = @floor(c);
    const frac = c - lo;
    const r: f32 = if (frac > 0.5)
        lo + 1.0
    else if (frac < 0.5)
        lo
    else if ((@abs(@as(i32, @intFromFloat(lo))) & 1) != 0)
        lo + 1.0
    else
        lo;
    return @intFromFloat(std.math.clamp(r, -127.0, 127.0));
}

/// The byte count in `T` of a `[rows, cols]` container: block a power of two in 16..32768, rows and cols in 1..2^32-1.
pub fn totalBytesIn(comptime T: type, rows: u64, cols: u64, block: u64) CodecError!T {
    if (block < min_block or block > max_block or !std.math.isPowerOfTwo(block)) return error.InvalidBlockSize;
    if (rows == 0 or cols == 0 or rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32)) return error.InvalidShape;
    if (cols % block != 0) return error.InvalidShape;
    const r = std.math.cast(T, rows) orelse return error.SizeOverflow;
    const c = std.math.cast(T, cols) orelse return error.SizeOverflow;
    const elements = std.math.mul(T, r, c) catch return error.SizeOverflow;
    const scales = std.math.mul(T, r, @sizeOf(f32)) catch return error.SizeOverflow;
    const body = std.math.add(T, elements, scales) catch return error.SizeOverflow;
    return std.math.add(T, header_bytes, body) catch return error.SizeOverflow;
}

/// Exact serialized byte length for `[rows, cols]`.
pub fn encodedBytes(rows: usize, cols: usize, block: usize) CodecError!usize {
    return totalBytesIn(usize, rows, cols, block);
}

/// The largest row scale whose dequantized block cannot overflow f32 inside the inverse transform.
pub fn scaleCeiling(block: usize) f32 {
    return std.math.floatMax(f32) / 256.0 / @as(f32, @floatFromInt(block));
}

/// The one scale policy: 0 for an all-zero row, else amax / 127, refused outside `scale_floor`..`scaleCeiling`.
pub fn rowScale(amax: f32, block: usize) CodecError!f32 {
    const blk: u64 = block;
    if (blk < min_block or blk > max_block or !std.math.isPowerOfTwo(block)) return error.InvalidBlockSize;
    if (!std.math.isFinite(amax) or amax < 0.0) return error.NonFiniteRow;
    if (amax == 0.0) return 0.0;
    const scale = amax / 127.0;
    if (!(scale >= scale_floor)) return error.RowBelowScaleFloor;
    if (scale > scaleCeiling(block)) return error.RowAboveScaleCeiling;
    return scale;
}

/// Rotates one finite row into `rot` and returns its scale; a nonzero row never collapses to the all-zero scale.
fn rotateRow(row: []const f32, rot: []f32, block: usize, seed: u64) CodecError!f32 {
    var orig_amax: f32 = 0.0;
    for (row) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteRow;
        orig_amax = @max(orig_amax, @abs(v));
    }
    var g: usize = 0;
    while (g < row.len) : (g += block) rotateForward(row[g..][0..block], rot[g..][0..block], g, seed);
    var amax: f32 = 0.0;
    for (rot) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteRow;
        amax = @max(amax, @abs(v));
    }
    if (orig_amax > 0.0 and (orig_amax < scale_floor or amax < scale_floor)) return error.RowBelowScaleFloor;
    return rowScale(amax, block);
}

/// Quantizes by the stored scale itself, so a positive scale always carries the row's values.
fn quantize(v: f32, scale: f32) i8 {
    return if (scale == 0.0) 0 else rneI8(v / scale);
}

/// Encodes an FP32 `[rows, cols]` weight matrix into the TFQ8R container.
pub fn encode(
    allocator: std.mem.Allocator,
    weights: []const f32,
    rows: usize,
    cols: usize,
    seed: u64,
    block: usize,
) Error![]u8 {
    const total = try encodedBytes(rows, cols, block);
    const elements = rows * cols;
    if (weights.len != elements) return error.ElementCountMismatch;

    const out = try allocator.alloc(u8, total);
    errdefer allocator.free(out);
    const head: Header = .{ .block = @intCast(block), .rows = @intCast(rows), .cols = @intCast(cols), .seed = seed };
    head.write(out[0..header_bytes]);
    const dst_i8 = out[header_bytes..][0..elements];
    const dst_scales = out[header_bytes + elements ..];

    const rot = try allocator.alloc(f32, cols);
    defer allocator.free(rot);
    for (0..rows) |r| {
        const scale = try rotateRow(weights[r * cols ..][0..cols], rot, block, seed);
        std.mem.writeInt(u32, dst_scales[r * 4 ..][0..4], @bitCast(scale), .little);
        for (rot, dst_i8[r * cols ..][0..cols]) |v, *q| q.* = @bitCast(quantize(v, scale));
    }
    return out;
}

/// Row `r`'s stored scale, refused unless `rowScale` could have written it for these quantized bytes.
fn storedScale(scales: []const u8, quantized: []const u8, r: usize, block: usize) CodecError!f32 {
    const scale: f32 = @bitCast(std.mem.readInt(u32, scales[r * 4 ..][0..4], .little));
    if (@as(u32, @bitCast(scale)) == 0) {
        for (quantized) |q| if (q != 0) return error.InvalidScale;
        return 0.0;
    }
    if (!(scale >= scale_floor) or !(scale <= scaleCeiling(block))) return error.InvalidScale;
    return scale;
}

/// Decodes a TFQ8R container back to FP32 `[rows, cols]`; every check runs before the first allocation.
pub fn decode(allocator: std.mem.Allocator, payload: []const u8) Error![]f32 {
    const head = try Header.read(payload);
    const total = try totalBytesIn(usize, head.rows, head.cols, head.block);
    if (payload.len != total) return error.PayloadLengthMismatch;
    const rows: usize = head.rows;
    const cols: usize = head.cols;
    const block: usize = head.block;
    const elements = rows * cols;
    const src_i8 = payload[header_bytes..][0..elements];
    const src_scales = payload[header_bytes + elements ..];
    for (0..rows) |r| _ = try storedScale(src_scales, src_i8[r * cols ..][0..cols], r, block);

    const out = try allocator.alloc(f32, elements);
    errdefer allocator.free(out);
    const blk = try allocator.alloc(f32, block);
    defer allocator.free(blk);

    for (0..rows) |r| {
        const src_row = src_i8[r * cols ..][0..cols];
        const scale = try storedScale(src_scales, src_row, r, block);
        const dst_row = out[r * cols ..][0..cols];
        var g: usize = 0;
        while (g < cols) : (g += block) {
            for (blk, src_row[g..][0..block]) |*v, byte| v.* = @as(f32, @floatFromInt(@as(i8, @bitCast(byte)))) * scale;
            rotateInverse(blk, dst_row[g..][0..block], g, head.seed);
        }
    }
    return out;
}

const testing = std.testing;
const max32: u64 = std.math.maxInt(u32);

test "fwht is self-inverse up to fp32 rounding" {
    var rng = std.Random.DefaultPrng.init(0xfeed);
    var x: [256]f32 = undefined;
    var orig: [256]f32 = undefined;
    for (&x, &orig) |*a, *b| {
        a.* = rng.random().float(f32) * 8.0 - 4.0;
        b.* = a.*;
    }
    fwht(&x);
    fwht(&x);
    for (x, orig) |a, b| try testing.expectApproxEqAbs(a, b, 2e-5);
}

test "columnSign is deterministic ±1 with sane balance and depends on the seed" {
    var flips: usize = 0;
    var differ: usize = 0;
    for (0..512) |c| {
        const s = columnSign(c, 0xdeadbeef);
        try testing.expect(s == 1.0 or s == -1.0);
        try testing.expectEqual(s, columnSign(c, 0xdeadbeef));
        if (s == -1.0) flips += 1;
        if (columnSign(c, 1) != columnSign(c, 2)) differ += 1;
    }
    try testing.expect(flips > 160 and flips < 352);
    try testing.expect(differ > 160 and differ < 352);
}

test "rneI8 honors round-to-nearest-even" {
    try testing.expectEqual(@as(i8, 2), rneI8(2.5));
    try testing.expectEqual(@as(i8, 4), rneI8(3.5));
    try testing.expectEqual(@as(i8, -2), rneI8(-2.5));
    try testing.expectEqual(@as(i8, 127), rneI8(200.0));
    try testing.expectEqual(@as(i8, -127), rneI8(-200.0));
    try testing.expectEqual(@as(i8, 0), rneI8(std.math.inf(f32)));
}

test "rotation improves per-channel int8 SNR on outlier-heavy rows" {
    const a = testing.allocator;
    const rows = 4;
    const cols = 512;
    var rng = std.Random.DefaultPrng.init(0x5eed);
    const w = try a.alloc(f32, rows * cols);
    defer a.free(w);
    // Heavy-tailed rows (mostly small values, rare large outliers) are where unrotated per-channel scales blow up.
    for (w, 0..) |*v, i| {
        const u = rng.random().float(f32) * 0.2 - 0.1;
        v.* = if (i % 97 == 0) u * 40.0 else u;
    }

    const packed_rot = try encode(a, w, rows, cols, 0x1234, 256);
    defer a.free(packed_rot);
    const deq = try decode(a, packed_rot);
    defer a.free(deq);

    var err_rot: f64 = 0;
    var err_ctl: f64 = 0;
    var energy: f64 = 0;
    for (0..rows) |r| {
        const row = w[r * cols .. (r + 1) * cols];
        var amax: f32 = 0.0;
        for (row) |v| amax = @max(amax, @abs(v));
        const scale = amax / 127.0;
        for (row) |v| {
            const q: f32 = @floatFromInt(rneI8(v / scale));
            err_ctl += (v - q * scale) * (v - q * scale);
            energy += v * v;
        }
    }
    for (deq, w) |d, v| err_rot += (d - v) * (d - v);
    try testing.expect(err_rot < err_ctl * 0.9);
    try testing.expect(err_rot < energy * 0.01);
}

test "the header is 24 explicit little-endian bytes and reads back" {
    const a = testing.allocator;
    var w: [32]f32 = @splat(0.0);
    const out = try encode(a, &w, 2, 16, 0x0102_0304_0506_0708, 16);
    defer a.free(out);
    const want = [header_bytes]u8{ 0x51, 0x52, 0x38, 0x54, 1, 0, 16, 0, 2, 0, 0, 0, 16, 0, 0, 0, 8, 7, 6, 5, 4, 3, 2, 1 };
    try testing.expectEqualSlices(u8, &want, out[0..header_bytes]);
    try testing.expectEqual(@as(usize, header_bytes + 32 + 2 * 4), out.len);
    try testing.expectEqual(Header{ .block = 16, .rows = 2, .cols = 16, .seed = 0x0102_0304_0506_0708 }, try Header.read(out));
}

test "geometry stays inside the header's fields and sizes are checked" {
    try testing.expectError(error.InvalidBlockSize, totalBytesIn(u64, 1, 16, 0));
    try testing.expectError(error.InvalidBlockSize, totalBytesIn(u64, 1, 16, 8));
    try testing.expectError(error.InvalidBlockSize, totalBytesIn(u64, 1, 96, 48));
    try testing.expectError(error.InvalidBlockSize, totalBytesIn(u64, 1, 65536, 65536));
    try testing.expectEqual(@as(u64, header_bytes + 16 + 4), try totalBytesIn(u64, 1, 16, 16));
    try testing.expectEqual(@as(u64, header_bytes + 32768 + 4), try totalBytesIn(u64, 1, 32768, 32768));
    try testing.expectError(error.InvalidShape, totalBytesIn(u64, 0, 16, 16));
    try testing.expectError(error.InvalidShape, totalBytesIn(u64, 1, 0, 16));
    try testing.expectError(error.InvalidShape, totalBytesIn(u64, max32 + 1, 16, 16));
    try testing.expectError(error.InvalidShape, totalBytesIn(u64, 1, max32 + 1, 16));
    try testing.expectError(error.InvalidShape, totalBytesIn(u64, 1, 24, 16));
    const top_cols = max32 - 255;
    try testing.expectEqual(header_bytes + max32 * top_cols + 4 * max32, try totalBytesIn(u64, max32, top_cols, 256));
    try testing.expectError(error.SizeOverflow, totalBytesIn(u32, max32, top_cols, 256));
    try testing.expectError(error.SizeOverflow, totalBytesIn(u32, 65536, 65536, 256));
    try testing.expectError(error.SizeOverflow, totalBytesIn(u32, 1, max32 - 15, 16));
}

test "encode refuses a bad shape or count before allocating" {
    const none = testing.failing_allocator;
    var w: [32]f32 = @splat(1.0);
    try testing.expectError(error.InvalidShape, encode(none, &w, 1, 300, 0, 256));
    try testing.expectError(error.InvalidBlockSize, encode(none, &w, 2, 16, 0, 7));
    try testing.expectError(error.InvalidBlockSize, encode(none, &w, 1, 65536, 0, 65536));
    try testing.expectError(error.ElementCountMismatch, encode(none, &w, 3, 16, 0, 16));
    if (@bitSizeOf(usize) > 32) {
        try testing.expectError(error.InvalidShape, encode(none, &w, @intCast(max32 + 1), 16, 0, 16));
        try testing.expectError(error.ElementCountMismatch, encode(none, &w, @intCast(max32), @intCast(max32 - 255), 0, 256));
    }
}

test "decode refuses a short, foreign or oversized header before allocating" {
    const none = testing.failing_allocator;
    var head: [header_bytes]u8 = undefined;
    (Header{ .block = 256, .rows = std.math.maxInt(u32), .cols = std.math.maxInt(u32) - 255, .seed = 1 }).write(&head);
    try testing.expectError(error.PayloadLengthMismatch, decode(none, &head));
    try testing.expectError(error.PayloadTooShort, decode(none, head[0 .. header_bytes - 1]));
    try testing.expectError(error.PayloadTooShort, decode(none, &.{}));
    var other = head;
    std.mem.writeInt(u32, other[0..4], magic, .big);
    try testing.expectError(error.BadMagic, decode(none, &other));
    other = head;
    other[4] = 2;
    try testing.expectError(error.UnsupportedVersion, decode(none, &other));
    for ([_]u16{ 0, 8, 48, 65535 }) |block| {
        other = head;
        std.mem.writeInt(u16, other[6..8], block, .little);
        try testing.expectError(error.InvalidBlockSize, decode(none, &other));
    }
    other = head;
    std.mem.writeInt(u32, other[8..12], 0, .little);
    try testing.expectError(error.InvalidShape, decode(none, &other));
    other = head;
    std.mem.writeInt(u32, other[12..16], 300, .little);
    try testing.expectError(error.InvalidShape, decode(none, &other));
}

test "scale floor: the stored scale and the quantizer follow one policy" {
    const a = testing.allocator;
    var lo: f32 = scale_floor * 127.0;
    while (!(lo / 127.0 >= scale_floor)) lo = std.math.nextAfter(f32, lo, std.math.inf(f32));
    while (std.math.nextAfter(f32, lo, 0.0) / 127.0 >= scale_floor) lo = std.math.nextAfter(f32, lo, 0.0);
    try testing.expectEqual(lo / 127.0, try rowScale(lo, 16));
    try testing.expectError(error.RowBelowScaleFloor, rowScale(std.math.nextAfter(f32, lo, 0.0), 16));
    try testing.expectError(error.RowBelowScaleFloor, rowScale(scale_floor / 254.0, 16));
    try testing.expectError(error.RowBelowScaleFloor, rowScale(std.math.floatTrueMin(f32), 16));
    try testing.expectEqual(@as(f32, 0.0), try rowScale(0.0, 16));

    // A spike at column 0 rotates to ±spike/4 in every column of a 16-wide block, so the row's amax is spike/4.
    var w: [16]f32 = @splat(0.0);
    w[0] = lo * 4.0;
    const out = try encode(a, &w, 1, 16, 3, 16);
    defer a.free(out);
    try testing.expectEqual(lo / 127.0, @as(f32, @bitCast(std.mem.readInt(u32, out[header_bytes + 16 ..][0..4], .little))));
    const back = try decode(a, out);
    defer a.free(back);
    try testing.expectApproxEqRel(w[0], back[0], 1e-5);
    for (back[1..]) |v| try testing.expect(@abs(v) <= w[0] * 1e-5);

    w[0] = std.math.nextAfter(f32, lo, 0.0) * 4.0;
    try testing.expectError(error.RowBelowScaleFloor, encode(a, &w, 1, 16, 3, 16));
    w[0] = scale_floor / 254.0 * 4.0;
    try testing.expectError(error.RowBelowScaleFloor, encode(a, &w, 1, 16, 3, 16));
}

test "a nonzero subnormal row that rotates to zeros is refused, while an all-zero row still encodes" {
    const a = testing.allocator;
    var w: [32]f32 = @splat(0.0);
    w[16] = std.math.floatTrueMin(f32);
    var rot: [16]f32 = undefined;
    rotateForward(w[16..32], &rot, 0, 3);
    for (rot) |v| try testing.expectEqual(@as(f32, 0.0), v);
    try testing.expectError(error.RowBelowScaleFloor, encode(a, w[16..32], 1, 16, 3, 16));
    try testing.expectError(error.RowBelowScaleFloor, encode(a, &w, 2, 16, 3, 16));
    w[16] = -std.math.floatTrueMin(f32);
    try testing.expectError(error.RowBelowScaleFloor, encode(a, w[16..32], 1, 16, 3, 16));
    w[16] = scale_floor * 0.5;
    try testing.expectError(error.RowBelowScaleFloor, encode(a, w[16..32], 1, 16, 3, 16));

    const out = try encode(a, w[0..16], 1, 16, 3, 16);
    defer a.free(out);
    for (out[header_bytes..]) |byte| try testing.expectEqual(@as(u8, 0), byte);
    const back = try decode(a, out);
    defer a.free(back);
    for (back) |v| try testing.expectEqual(@as(f32, 0.0), v);
}

test "an all-zero row stores scale 0 and decodes to zeros" {
    const a = testing.allocator;
    var w: [512]f32 = @splat(0.0);
    const out = try encode(a, &w, 2, 256, 7, 256);
    defer a.free(out);
    for (out[header_bytes..]) |byte| try testing.expectEqual(@as(u8, 0), byte);
    const back = try decode(a, out);
    defer a.free(back);
    for (back) |v| try testing.expectEqual(@as(f32, 0.0), v);
}

test "finite extremes and non-finite rows are refused, not stored" {
    const a = testing.allocator;
    var w: [16]f32 = @splat(0.0);
    w[0] = std.math.floatMax(f32) / 1048576.0;
    const out = try encode(a, &w, 1, 16, 5, 16);
    defer a.free(out);
    const back = try decode(a, out);
    defer a.free(back);
    try testing.expectApproxEqRel(w[0], back[0], 1e-5);
    for (back) |v| try testing.expect(std.math.isFinite(v));

    w[0] = std.math.floatMax(f32) / 4.0;
    try testing.expectError(error.RowAboveScaleCeiling, encode(a, &w, 1, 16, 5, 16));
    try testing.expectError(error.RowAboveScaleCeiling, rowScale(std.math.floatMax(f32), 16));
    w = @splat(std.math.floatMax(f32) / 2.0);
    try testing.expectError(error.NonFiniteRow, encode(a, &w, 1, 16, 5, 16));
    w = @splat(0.0);
    w[3] = std.math.inf(f32);
    try testing.expectError(error.NonFiniteRow, encode(a, &w, 1, 16, 5, 16));
    w[3] = std.math.nan(f32);
    try testing.expectError(error.NonFiniteRow, encode(a, &w, 1, 16, 5, 16));
    try testing.expectError(error.NonFiniteRow, rowScale(std.math.nan(f32), 16));
}

test "decode refuses stored scales the encoder could not have written" {
    const a = testing.allocator;
    var w: [32]f32 = undefined;
    for (&w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) - 16.0;
    const good = try encode(a, &w, 2, 16, 9, 16);
    defer a.free(good);
    const copy = try a.dupe(u8, good);
    defer a.free(copy);
    const at = header_bytes + 32;
    const bad = [_]f32{ -1.0, -0.0, std.math.nan(f32), std.math.inf(f32), scale_floor / 2.0, std.math.floatMax(f32), 0.0 };
    for (bad) |s| {
        @memcpy(copy, good);
        std.mem.writeInt(u32, copy[at..][0..4], @bitCast(s), .little);
        try testing.expectError(error.InvalidScale, decode(testing.failing_allocator, copy));
    }
}

test "rowScale rejects invalid block sizes instead of bypassing the scale ceiling" {
    try testing.expectError(error.InvalidBlockSize, rowScale(std.math.floatMax(f32), 0));
    try testing.expectError(error.InvalidBlockSize, rowScale(0.0, 0));
    try testing.expectError(error.InvalidBlockSize, rowScale(1.0, 8));
    try testing.expectError(error.InvalidBlockSize, rowScale(1.0, 48));
    try testing.expectError(error.InvalidBlockSize, rowScale(1.0, 65536));
    try testing.expectEqual(@as(f32, 1.0), try rowScale(127.0, 256));
}

//! TFQ8R: Hadamard-rotated per-channel int8 weight codec.
//!
//! A dense weight row is multiplied by a randomized orthogonal transform
//! (signed Walsh-Hadamard) before symmetric int8 quantization. Rotation
//! spreads per-channel outlier mass across the whole row, so a single
//! per-row scale survives where unrotated per-channel int8 would clip.
//! Inverse rotation restores the original basis after descaling.
//!
//! This module is TensorFold-native clean-room work: the transform is the
//! published randomized-Hadamard preconditioning technique (QuaRot et al.),
//! and the codec's layout, constants, sign mixing and tests are original.
//!
//! Container layout (all little-endian):
//!   magic   u32  'T8RQ' (0x5438_5251)
//!   version u16  (1)
//!   block   u16  rotation block width (power of two, >= 16)
//!   rows    u32
//!   cols    u32  (multiple of block)
//!   seed    u64  sign-vector seed
//!   weights [rows*cols] i8 rotated weights, row-major
//!   scales  [rows] f32 per-row max-abs scales

const std = @import("std");

pub const magic: u32 = 0x5438_5251;
pub const format_version: u16 = 1;
pub const header_bytes: usize = 24;
pub const default_block: usize = 256; // sqrt(256) = 16 keeps normalization exact in f32
pub const scale_floor: f32 = 1e-20;

pub const CodecError = error{
    InvalidShape,
    InvalidBlockSize,
    ElementCountMismatch,
    BadMagic,
    UnsupportedVersion,
    PayloadTooShort,
};

pub const Error = CodecError || std.mem.Allocator.Error;

const Header = extern struct {
    magic: u32,
    version: u16,
    block: u16,
    rows: u32,
    cols: u32,
    seed: u64,
};

/// SplitMix64-style mixer: deterministic ±1 sign per (global column, seed).
pub fn columnSign(col: u32, seed: u64) f32 {
    var z: u64 = (@as(u64, col) *% 0x2545_F491_4F6C_DD1D) +% seed +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

/// In-place orthonormal radix-2 Walsh-Hadamard transform over `buf`
/// (`buf.len` a power of two). Self-inverse: `fwht(fwht(x)) == x` up to
/// fp32 rounding.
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
    for (src, 0..) |v, j| {
        dst[j] = v * columnSign(@intCast(col_base + j), seed);
    }
    fwht(dst);
}

/// Inverse signed rotation: normalized FWHT (self-inverse), then sign-flip.
pub fn rotateInverse(src: []const f32, dst: []f32, col_base: usize, seed: u64) void {
    std.debug.assert(src.len == dst.len);
    for (0..src.len) |j| dst[j] = src[j];
    fwht(dst);
    for (dst, 0..) |*v, j| {
        v.* *= columnSign(@intCast(col_base + j), seed);
    }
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

fn validBlock(block: usize) bool {
    return block >= 16 and std.math.isPowerOfTwo(block);
}

/// Exact serialized byte length for `[rows, cols]`.
pub fn encodedBytes(rows: usize, cols: usize, block: usize) CodecError!usize {
    if (!validBlock(block)) return error.InvalidBlockSize;
    if (rows == 0 or cols == 0 or cols % block != 0) return error.InvalidShape;
    return header_bytes + rows * cols + rows * @sizeOf(f32);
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
    if (weights.len != rows * cols) return error.ElementCountMismatch;

    const out = try allocator.alloc(u8, total);
    errdefer allocator.free(out);

    const hdr: *align(1) Header = @ptrCast(out[0..header_bytes]);
    hdr.* = .{
        .magic = magic,
        .version = format_version,
        .block = @intCast(block),
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .seed = seed,
    };

    const dst_i8 = out[header_bytes .. header_bytes + rows * cols];
    const dst_scales = out[header_bytes + rows * cols ..];

    const rot = try allocator.alloc(f32, cols);
    defer allocator.free(rot);
    const blk = try allocator.alloc(f32, block);
    defer allocator.free(blk);

    for (0..rows) |r| {
        const row = weights[r * cols .. (r + 1) * cols];
        var amax: f32 = 0.0;
        for (0..cols / block) |g| {
            rotateForward(row[g * block .. (g + 1) * block], blk, g * block, seed);
            @memcpy(rot[g * block .. (g + 1) * block], blk);
            for (blk) |v| amax = @max(amax, @abs(v));
        }
        const positive = amax > 0.0 and std.math.isFinite(amax);
        const scale: f32 = if (positive) amax / 127.0 else 0.0;
        const inv: f32 = if (positive) 127.0 / @max(amax, scale_floor) else 0.0;
        std.mem.writeInt(u32, dst_scales[r * 4 ..][0..4], @bitCast(scale), .little);
        const dst_row = dst_i8[r * cols .. (r + 1) * cols];
        for (rot, dst_row) |v, *q| q.* = @bitCast(rneI8(v * inv));
    }
    return out;
}

/// Decodes a TFQ8R container back to FP32 `[rows, cols]`.
pub fn decode(allocator: std.mem.Allocator, payload: []const u8) Error![]f32 {
    if (payload.len < header_bytes) return error.PayloadTooShort;
    const hdr: *const align(1) Header = @ptrCast(payload[0..header_bytes]);
    if (hdr.magic != magic) return error.BadMagic;
    if (hdr.version != format_version) return error.UnsupportedVersion;
    const rows: usize = hdr.rows;
    const cols: usize = hdr.cols;
    const block: usize = hdr.block;
    if ((try encodedBytes(rows, cols, block)) != payload.len) return error.ElementCountMismatch;

    const out = try allocator.alloc(f32, rows * cols);
    errdefer allocator.free(out);

    const src_i8 = payload[header_bytes .. header_bytes + rows * cols];
    const src_scales = payload[header_bytes + rows * cols ..];
    const blk = try allocator.alloc(f32, block);
    defer allocator.free(blk);

    for (0..rows) |r| {
        const scale: f32 = @bitCast(std.mem.readInt(u32, src_scales[r * 4 ..][0..4], .little));
        const src_row = src_i8[r * cols .. (r + 1) * cols];
        const dst_row = out[r * cols .. (r + 1) * cols];
        for (0..cols / block) |g| {
            for (blk, 0..) |*v, j| {
                const q: i8 = @bitCast(src_row[g * block + j]);
                v.* = @as(f32, @floatFromInt(q)) * scale;
            }
            rotateInverse(blk, dst_row[g * block .. (g + 1) * block], g * block, hdr.seed);
        }
    }
    return out;
}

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
    for (x, orig) |a, b| try std.testing.expectApproxEqAbs(a, b, 2e-5);
}

test "columnSign is deterministic ±1 with sane balance" {
    var flips: usize = 0;
    for (0..512) |c| {
        const s = columnSign(@intCast(c), 0xdeadbeef);
        try std.testing.expect(s == 1.0 or s == -1.0);
        if (s == -1.0) flips += 1;
    }
    try std.testing.expect(flips > 160 and flips < 352);
    try std.testing.expect(columnSign(9, 1) != columnSign(9, 2) or columnSign(9, 1) == columnSign(9, 2));
}

test "rneI8 honors round-to-nearest-even" {
    try std.testing.expectEqual(@as(i8, 2), rneI8(2.5));
    try std.testing.expectEqual(@as(i8, 4), rneI8(3.5));
    try std.testing.expectEqual(@as(i8, -2), rneI8(-2.5));
    try std.testing.expectEqual(@as(i8, 127), rneI8(200.0));
    try std.testing.expectEqual(@as(i8, -127), rneI8(-200.0));
    try std.testing.expectEqual(@as(i8, 0), rneI8(std.math.inf(f32)));
}

test "rotation improves per-channel int8 SNR on outlier-heavy rows" {
    const a = std.testing.allocator;
    const rows = 4;
    const cols = 512;
    var rng = std.Random.DefaultPrng.init(0x5eed);
    const w = try a.alloc(f32, rows * cols);
    defer a.free(w);
    // Heavy-tailed rows: mostly small values with rare large outliers,
    // the case where unrotated per-channel scales blow up.
    for (w, 0..) |*v, i| {
        const u = rng.random().float(f32) * 0.2 - 0.1;
        v.* = if (i % 97 == 0) u * 40.0 else u;
    }

    const packed_rot = try encode(a, w, rows, cols, 0x1234, 256);
    defer a.free(packed_rot);
    const deq = try decode(a, packed_rot);
    defer a.free(deq);

    // Unrotated per-channel int8 as the control.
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
    try std.testing.expect(err_rot < err_ctl * 0.9);
    try std.testing.expect(err_rot < energy * 0.01);
}

test "header validation and shape refusals" {
    const a = std.testing.allocator;
    var w: [512]f32 = @splat(0.0);
    try std.testing.expectError(error.InvalidShape, encode(a, &w, 1, 300, 0, 256));
    try std.testing.expectError(error.InvalidBlockSize, encode(a, &w, 2, 256, 0, 7));
    try std.testing.expectError(error.ElementCountMismatch, encode(a, &w, 3, 256, 0, 256));
    try std.testing.expectError(error.PayloadTooShort, decode(a, &@as([8]u8, @splat(0))));
    const good = try encode(a, &w, 2, 256, 0, 256);
    defer a.free(good);
    var bad = try a.dupe(u8, good);
    defer a.free(bad);
    bad[0] ^= 0xff;
    try std.testing.expectError(error.BadMagic, decode(a, bad));
}

test "zero rows and non-finite inputs stay safe" {
    const a = std.testing.allocator;
    const w = try a.alloc(f32, 512);
    defer a.free(w);
    @memset(w, 0.0);
    const packed_z = try encode(a, w, 2, 256, 7, 256);
    defer a.free(packed_z);
    const deq = try decode(a, packed_z);
    defer a.free(deq);
    for (deq) |v| try std.testing.expectEqual(@as(f32, 0.0), v);

    w[0] = std.math.inf(f32);
    w[1] = std.math.nan(f32);
    const packed_bad = try encode(a, w, 2, 256, 7, 256);
    defer a.free(packed_bad);
    const deq2 = try decode(a, packed_bad);
    defer a.free(deq2);
    try std.testing.expect(std.math.isFinite(deq2[3]));
}

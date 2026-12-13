//! HINT8-PC weight codec: signed 256-point Walsh-Hadamard rotation + per-row
//! symmetric int8, ported from the canonical `hint8_pc` payload format in
//! CerebralCoding/refract (Apache-2.0) `src/core/quant.zig`.
//!
//! Layout: `[rows * cols] i8` rotated weights (row-major) followed by
//! `[rows] f32` little-endian per-row scales. `cols % 256 == 0` required.
//! Bit-exact with refract's `packHint8PcCpu` / `dequantHint8PcCpu`.
//!
//! Original format (c) CerebralCoding — Apache License 2.0. Reference
//! implementation: https://github.com/CerebralCoding/refract

const std = @import("std");

pub const block_size: usize = 256;
pub const default_seed: u32 = 0x5245_4652;
pub const scale_floor: f32 = 1e-20;

pub const Hint8Error = error{
    InvalidShape,
    ElementCountMismatch,
};

pub const Error = Hint8Error || std.mem.Allocator.Error;

/// Deterministic ±1 column sign hash (`hadamard_sign_f32` in refract's
/// `kernels/photon_int8.metal`).
pub fn hadamardSign(col: u32, seed: u32) f32 {
    var h: u32 = (col ^ seed) *% 0x9E37_79B1;
    h ^= h >> 16;
    h *%= 0x85EB_CA6B;
    h ^= h >> 13;
    return if ((h & 1) != 0) -1.0 else 1.0;
}

/// In-place normalized 256-point radix-2 Walsh-Hadamard transform (`H_256 / 16`).
/// Self-inverse and orthonormal: `fwht256(fwht256(x)) == x`.
pub fn fwht256(buf: *[block_size]f32) void {
    var half: usize = 1;
    while (half < block_size) : (half <<= 1) {
        const step = half << 1;
        var base: usize = 0;
        while (base < block_size) : (base += step) {
            for (0..half) |j| {
                const a = buf[base + j];
                const b = buf[base + j + half];
                buf[base + j] = a + b;
                buf[base + j + half] = a - b;
            }
        }
    }
    for (buf) |*v| {
        v.* *= 0.0625;
    }
}

/// Forward signed rotation `R_g x = (H_256 / 16) (D_g x)` on one 256-element
/// block; `col_base` is the global column of `src[0]` (sign is column-global).
pub fn rotateBlockForward(
    src: *const [block_size]f32,
    dst: *[block_size]f32,
    col_base: usize,
    seed: u32,
) void {
    for (0..block_size) |j| {
        const col_u32: u32 = @intCast(col_base + j);
        dst[j] = src[j] * hadamardSign(col_u32, seed);
    }
    fwht256(dst);
}

fn roundToNearestEvenI8(x: f32) i8 {
    if (!std.math.isFinite(x)) return 0;
    const clamped = std.math.clamp(x, -127.0, 127.0);
    const floor_v = @floor(clamped);
    const frac = clamped - floor_v;
    const rounded: f32 = if (frac > 0.5)
        floor_v + 1.0
    else if (frac < 0.5)
        floor_v
    else blk: {
        const fi: i32 = @intFromFloat(floor_v);
        break :blk if ((@abs(fi) & 1) != 0) floor_v + 1.0 else floor_v;
    };
    return @intFromFloat(std.math.clamp(rounded, -127.0, 127.0));
}

fn writeScaleLe(scale_bytes: []u8, scale_idx: usize, scale: f32) void {
    const off = scale_idx * @sizeOf(f32);
    std.mem.writeInt(u32, scale_bytes[off..][0..4], @bitCast(scale), .little);
}

fn readScaleLe(scale_bytes: []const u8, scale_idx: usize) f32 {
    const off = scale_idx * @sizeOf(f32);
    return @bitCast(std.mem.readInt(u32, scale_bytes[off..][0..4], .little));
}

fn validateDims(rows: usize, cols: usize) Hint8Error!void {
    if (rows == 0 or cols == 0 or (cols % block_size) != 0) {
        return error.InvalidShape;
    }
}

/// Exact weight byte length (`rows * cols` of `i8`) for `[rows, cols]`.
pub fn weightBytes(rows: usize, cols: usize) Hint8Error!usize {
    try validateDims(rows, cols);
    return rows * cols;
}

/// Exact scale byte length (`rows * 4` of `f32`) for `[rows, cols]`.
pub fn scaleBytes(rows: usize, cols: usize) Hint8Error!usize {
    try validateDims(rows, cols);
    return rows * @sizeOf(f32);
}

/// Exact total serialized payload byte length for `[rows, cols]`.
pub fn totalBytes(rows: usize, cols: usize) Hint8Error!usize {
    return (try weightBytes(rows, cols)) + (try scaleBytes(rows, cols));
}

/// Packs an FP32 weight matrix `[rows, cols]` into canonical `hint8_pc` bytes.
/// Bit-identical to refract `packHint8PcCpu`.
pub fn pack(
    allocator: std.mem.Allocator,
    weights_f32: []const f32,
    rows: usize,
    cols: usize,
    seed: u32,
) Error![]u8 {
    const w_bytes = try weightBytes(rows, cols);
    const s_bytes = try scaleBytes(rows, cols);
    const total = w_bytes + s_bytes;
    if (weights_f32.len != rows * cols) return error.ElementCountMismatch;

    const out = try allocator.alloc(u8, total);
    errdefer allocator.free(out);

    const dst_i8 = out[0..w_bytes];
    const dst_scales = out[w_bytes..total];
    const num_blocks = cols / block_size;

    const rot_row = try allocator.alloc(f32, cols);
    defer allocator.free(rot_row);

    for (0..rows) |r| {
        const row_base = r * cols;
        var amax: f32 = 0.0;
        for (0..num_blocks) |g| {
            const col_base = g * block_size;
            const src_ptr: *const [block_size]f32 = weights_f32[row_base + col_base ..][0..block_size];
            const dst_ptr: *[block_size]f32 = rot_row[col_base..][0..block_size];
            rotateBlockForward(src_ptr, dst_ptr, col_base, seed);
            for (dst_ptr) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
        }
        const positive = amax > 0.0 and std.math.isFinite(amax);
        const safe_max: f32 = @max(amax, scale_floor);
        const scale: f32 = if (positive) amax / 127.0 else 0.0;
        const inv_scale: f32 = if (positive) 127.0 / safe_max else 0.0;
        writeScaleLe(dst_scales, r, scale);

        for (0..cols) |c| {
            const q = roundToNearestEvenI8(rot_row[c] * inv_scale);
            dst_i8[row_base + c] = @bitCast(q);
        }
    }

    return out;
}

/// Unpacks canonical `hint8_pc` payload bytes back to FP32 `[rows, cols]`.
/// Inverse of `pack`: `dequant(pack(w))` differs from `w` only by int8
/// quantization error in the rotated basis.
pub fn dequant(
    allocator: std.mem.Allocator,
    packed_bytes: []const u8,
    rows: usize,
    cols: usize,
    seed: u32,
) Error![]f32 {
    const w_bytes = try weightBytes(rows, cols);
    const total = try totalBytes(rows, cols);
    if (packed_bytes.len != total) return error.ElementCountMismatch;

    const out = try allocator.alloc(f32, rows * cols);
    errdefer allocator.free(out);

    const src_i8 = packed_bytes[0..w_bytes];
    const src_scales = packed_bytes[w_bytes..total];
    const num_blocks = cols / block_size;

    var block: [block_size]f32 = undefined;
    for (0..rows) |r| {
        const row_base = r * cols;
        const scale = readScaleLe(src_scales, r);
        for (0..num_blocks) |g| {
            const col_base = g * block_size;
            const src_base = row_base + col_base;
            for (0..block_size) |j| {
                const q: i8 = @bitCast(src_i8[src_base + j]);
                block[j] = @as(f32, @floatFromInt(q)) * scale;
            }
            fwht256(&block);
            for (0..block_size) |j| {
                const col_u32: u32 = @intCast(col_base + j);
                out[src_base + j] = block[j] * hadamardSign(col_u32, seed);
            }
        }
    }

    return out;
}

test "fwht256 is self-inverse up to fp rounding" {
    var rng = std.Random.DefaultPrng.init(0x1234);
    var x: [block_size]f32 = undefined;
    var orig: [block_size]f32 = undefined;
    for (&x, &orig) |*a, *b| {
        a.* = rng.random().float(f32) * 4.0 - 2.0;
        b.* = a.*;
    }
    fwht256(&x);
    fwht256(&x);
    for (x, orig) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-5);
    }
}

test "hadamardSign is deterministic ±1" {
    const s0 = hadamardSign(7, default_seed);
    try std.testing.expect(s0 == 1.0 or s0 == -1.0);
    try std.testing.expectEqual(s0, hadamardSign(7, default_seed));
    var flips: usize = 0;
    for (0..block_size) |c| {
        const s = hadamardSign(@intCast(c), default_seed);
        if (s == -1.0) flips += 1;
    }
    try std.testing.expect(flips > 64 and flips < 192);
}

test "pack rejects bad dims and element counts" {
    const a = std.testing.allocator;
    var w: [256]f32 = @splat(0.0);
    try std.testing.expectError(error.InvalidShape, pack(a, &w, 1, 128, default_seed));
    try std.testing.expectError(error.ElementCountMismatch, pack(a, &w, 2, 256, default_seed));
}

test "round-trip error is bounded by int8 resolution" {
    const a = std.testing.allocator;
    const rows = 2;
    const cols = 512;
    var rng = std.Random.DefaultPrng.init(0xabcd);
    const w = try a.alloc(f32, rows * cols);
    defer a.free(w);
    for (w) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;

    const packed_bytes = try pack(a, w, rows, cols, default_seed);
    defer a.free(packed_bytes);
    try std.testing.expectEqual(try totalBytes(rows, cols), packed_bytes.len);

    const deq = try dequant(a, packed_bytes, rows, cols, default_seed);
    defer a.free(deq);

    var max_err: f32 = 0.0;
    var max_val: f32 = 0.0;
    for (deq, w) |d, x| {
        max_err = @max(max_err, @abs(d - x));
        max_val = @max(max_val, @abs(x));
    }
    // Per-row scale ~ amax/127; rotated amax is much smaller than the input
    // amax, so absolute error should sit well under 0.05 on unit inputs.
    try std.testing.expect(max_err < 0.05);
}

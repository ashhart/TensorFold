//! GGUF Q4_K for Muse Glimmer 1.5 Metal: block format, FP32 dequant, kernel-order oracle and launch plan.
const std = @import("std");

pub const block_values = 256;
pub const block_bytes = 144;
pub const group_values = 32;
pub const simd_width = 32;
pub const outputs_per_group = 4;
pub const threads = 128;
/// The XOR distances of the kernel's lane reduction, in the order it applies them.
pub const butterfly = [_]u5{ 16, 8, 4, 2, 1 };
/// Rows each kernel variant keeps in registers; a variant never changes any row's arithmetic.
pub const row_blocks = [_]u32{ 1, 4, 8 };
pub const symbols = [_][]const u8{ "mg_q4k_gemv_bf16_r1", "mg_q4k_gemv_bf16_r4", "mg_q4k_gemv_bf16_r8" };

/// The projection arguments; the same layout as `kernels.DenseArgs` and the shader's `DenseArgs`.
pub const Args = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
};

pub const Error = error{ Q4kShape, Q4kExtent };

pub const Launch = struct {
    variant: usize,
    groups: u32,
    threads: u32 = threads,
};

pub fn rowBytes(k: u64) u64 {
    return k / block_values * block_bytes;
}

/// Kernel choice and grid for valid arguments: one simdgroup per output, four outputs a threadgroup.
pub fn launch(a: Args) Launch {
    const variant: usize = if (a.rows <= 1) 0 else if (a.rows <= 4) 1 else 2;
    return .{ .variant = variant, .groups = (a.N + outputs_per_group - 1) / outputs_per_group };
}

/// Refuses shapes the kernel cannot run and buffers too short for its reads or writes (elements, u64 math).
pub fn check(a: Args, w_bytes: u64, x_elems: u64, y_elems: u64) Error!void {
    if (a.K == 0 or a.K % block_values != 0 or a.N == 0 or a.rows == 0) return error.Q4kShape;
    if (a.x_stride < a.K or a.y_stride < a.N) return error.Q4kShape;
    if (w_bytes < @as(u64, a.N) * rowBytes(a.K)) return error.Q4kExtent;
    if (x_elems < @as(u64, a.rows - 1) * a.x_stride + a.K) return error.Q4kExtent;
    if (y_elems < @as(u64, a.rows - 1) * a.y_stride + a.N) return error.Q4kExtent;
}

pub const Scale = struct { sc: u8, m: u8 };

/// The six-bit scale and minimum of group `j` (0..7), packed in bytes 4..16 of the block.
pub fn scale(blk: *const [block_bytes]u8, j: usize) Scale {
    const q = blk[4..16];
    if (j < 4) return .{ .sc = q[j] & 63, .m = q[j + 4] & 63 };
    return .{ .sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4) };
}

pub fn half(blk: *const [block_bytes]u8, at: usize) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, blk[at..][0..2], .little))));
}

/// Element `i` (0..255): low nibbles of a 32-byte run hold the even group, high nibbles the odd one.
pub fn code(blk: *const [block_bytes]u8, i: usize) u8 {
    const j = i / group_values;
    const byte = blk[16 + 32 * (j / 2) + i % group_values];
    return if (j % 2 == 1) byte >> 4 else byte & 15;
}

const Coeff = struct { dl: f32, ml: f32 };

fn coeff(blk: *const [block_bytes]u8, j: usize) Coeff {
    @setFloatMode(.strict);
    const s = scale(blk, j);
    return .{ .dl = half(blk, 0) * @as(f32, @floatFromInt(s.sc)), .ml = half(blk, 2) * @as(f32, @floatFromInt(s.m)) };
}

/// The canonical weight `(d * sc) * q - dmin * m`: both products are exact in FP32; only the subtraction rounds.
pub fn dequant(blk: *const [block_bytes]u8, i: usize) f32 {
    @setFloatMode(.strict);
    const c = coeff(blk, i / group_values);
    return c.dl * @as(f32, @floatFromInt(code(blk, i))) - c.ml;
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Round to nearest even; a NaN keeps its sign and top payload bits and stays quiet.
pub fn f32ToBf16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (u & 0x7FFFFFFF > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

/// One output in kernel order: lane `l` sums element `l` of every group (blocks, then groups ascending), then XOR.
pub fn dot(w_row: []const u8, x: []const u16, k: usize) f32 {
    @setFloatMode(.strict);
    var lanes: [simd_width]f32 = @splat(0);
    for (0..k / block_values) |b| {
        const blk = w_row[b * block_bytes ..][0..block_bytes];
        for (0..block_values / group_values) |j| {
            const c = coeff(blk, j);
            for (&lanes, 0..) |*acc, l| {
                const i = j * group_values + l;
                const w = c.dl * @as(f32, @floatFromInt(code(blk, i))) - c.ml;
                acc.* = acc.* + w * bf16ToF32(x[b * block_values + i]);
            }
        }
    }
    for (butterfly) |off| {
        var next: [simd_width]f32 = undefined;
        for (&next, 0..) |*v, l| v.* = lanes[l] + lanes[l ^ off];
        lanes = next;
    }
    return lanes[0];
}

/// The host oracle of every kernel variant: `y[r][n] = bf16(dot(W[n], x[r]))` for the given strides.
pub fn project(w: []const u8, x: []const u16, y: []u16, a: Args) Error!void {
    try check(a, w.len, x.len, y.len);
    const stride: usize = @intCast(rowBytes(a.K));
    for (0..a.rows) |r| {
        const xr = x[r * a.x_stride ..][0..a.K];
        for (0..a.N) |n| y[r * a.y_stride + n] = f32ToBf16(dot(w[n * stride ..][0..stride], xr, a.K));
    }
}

/// A block whose halves are finite; non-finite `d` or `dmin` would turn every weight of the block into NaN.
pub fn finiteBlock(blk: *const [block_bytes]u8) bool {
    return std.math.isFinite(half(blk, 0)) and std.math.isFinite(half(blk, 2));
}

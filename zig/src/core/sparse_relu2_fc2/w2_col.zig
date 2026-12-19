//! Zero-duplication in-place and tiled column-major `w2_col` layout transposes (BF16 and MXFP4).
const std = @import("std");

pub const Error = error{
    InvalidShape,
    BufferSizeMismatch,
    AliasedBuffers,
    AlignmentError,
    DimensionOverflow,
    OutOfMemory,
};

pub const mxfp4_group_size: usize = 32;
pub const mxfp4_packed_bytes: usize = 16;

/// One 32-element OCP MXFP4 weight block (16 nibble-packed E2M1 bytes + 1 UE8M0 shared exponent).
pub const Mxfp4Block = extern struct {
    packed_e2m1: [mxfp4_packed_bytes]u8,
    scale_ue8m0: u8,
};

comptime {
    std.debug.assert(@sizeOf(Mxfp4Block) == 17);
}

const e2m1_lut = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

/// Decodes one 4-bit OCP FP4 E2M1 nibble to exact IEEE-754 f32.
pub fn decodeE2M1(nibble: u4) f32 {
    return e2m1_lut[nibble];
}

/// Decodes one 8-bit OCP UE8M0 exponent (`255` is NaN, `0` is `2^-127`, `e` is `2^(e-127)`).
pub fn decodeUe8m0Scale(scale_bits: u8) f32 {
    if (scale_bits == 255) return std.math.nan(f32);
    if (scale_bits == 0) return @bitCast(@as(u32, 0x0040_0000));
    return @bitCast(@as(u32, scale_bits) << 23);
}

/// Decodes one 32-element MXFP4 block into 32 exact f32 weights (NaN scale yields NaN outputs).
pub fn decodeMxfp4Block(block: Mxfp4Block, out: *[mxfp4_group_size]f32) void {
    const scale = decodeUe8m0Scale(block.scale_ue8m0);
    for (0..mxfp4_packed_bytes) |i| {
        const byte = block.packed_e2m1[i];
        const lo: u4 = @truncate(byte & 0x0F);
        const hi: u4 = @truncate(byte >> 4);
        out[2 * i] = decodeE2M1(lo) * scale;
        out[2 * i + 1] = decodeE2M1(hi) * scale;
    }
}

/// Exact BF16 (`u16`) to f32 bit-widening (preserves NaN, Inf, and signed zero).
pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// IEEE-754 round-to-nearest-even f32 to BF16 (`u16`) conversion (quietens NaNs).
pub fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @intCast((bits >> 16) | 0x0040);
    }
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @intCast(rounded >> 16);
}

fn checkedProduct(rows: usize, cols: usize) Error!usize {
    if (rows == 0 or cols == 0) return error.InvalidShape;
    return std.math.mul(usize, rows, cols) catch return error.DimensionOverflow;
}

fn slicesOverlap(comptime T: type, a: []const T, b: []const T) bool {
    if (a.len == 0 or b.len == 0) return false;
    const a_lo = @intFromPtr(a.ptr);
    const a_hi = a_lo + a.len * @sizeOf(T);
    const b_lo = @intFromPtr(b.ptr);
    const b_hi = b_lo + b.len * @sizeOf(T);
    return a_lo < b_hi and b_lo < a_hi;
}

fn transposeWithVisited(
    comptime T: type,
    data: []T,
    rows: usize,
    cols: usize,
    visited: []u8,
) void {
    const total = rows * cols;
    @memset(visited, 0);
    var start: usize = 1;
    while (start + 1 < total) : (start += 1) {
        const sb = @as(u8, 1) << @as(u3, @intCast(start & 7));
        if ((visited[start >> 3] & sb) != 0) continue;
        var cur = start;
        var carried = data[cur];
        while (true) {
            const next = (cur % cols) * rows + (cur / cols);
            const tmp = data[next];
            data[next] = carried;
            carried = tmp;
            const nb = @as(u8, 1) << @as(u3, @intCast(next & 7));
            visited[next >> 3] |= nb;
            cur = next;
            if (cur == start) break;
        }
    }
}

fn transposeSquareInPlace(comptime T: type, data: []T, dim: usize) void {
    const tile: usize = 32;
    var r0: usize = 0;
    while (r0 < dim) : (r0 += tile) {
        const r_end = @min(r0 + tile, dim);
        var c0: usize = r0;
        while (c0 < dim) : (c0 += tile) {
            const c_end = @min(c0 + tile, dim);
            var r = r0;
            while (r < r_end) : (r += 1) {
                var c = if (r0 == c0) r + 1 else c0;
                while (c < c_end) : (c += 1) {
                    std.mem.swap(T, &data[r * dim + c], &data[c * dim + r]);
                }
            }
        }
    }
}

/// In-place cycle-following matrix transpose `[rows, cols] -> [cols, rows]` using 1 bit/elem.
pub fn transposeSliceInPlace(
    comptime T: type,
    allocator: std.mem.Allocator,
    data: []T,
    rows: usize,
    cols: usize,
) Error!void {
    const total = try checkedProduct(rows, cols);
    if (data.len != total) return error.BufferSizeMismatch;
    if (rows == 1 or cols == 1) return;
    if (rows == cols) {
        transposeSquareInPlace(T, data, rows);
        return;
    }

    const n_bytes = (total - 1) / 8 + 1;
    const visited = try allocator.alloc(u8, n_bytes);
    defer allocator.free(visited);
    transposeWithVisited(T, data, rows, cols, visited);
}

/// Cache-tiled out-of-place transpose `[rows, cols] -> [cols, rows]` rejecting aliased buffers.
pub fn transposeSliceTiled(
    comptime T: type,
    src: []const T,
    dst: []T,
    rows: usize,
    cols: usize,
    tile: usize,
) Error!void {
    if (tile == 0) return error.InvalidShape;
    const total = try checkedProduct(rows, cols);
    if (src.len != total or dst.len != total) return error.BufferSizeMismatch;
    if (slicesOverlap(T, src, dst)) return error.AliasedBuffers;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += tile) {
        const r_end = @min(r0 + tile, rows);
        var c0: usize = 0;
        while (c0 < cols) : (c0 += tile) {
            const c_end = @min(c0 + tile, cols);
            var r = r0;
            while (r < r_end) : (r += 1) {
                var c = c0;
                while (c < c_end) : (c += 1) {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
}

/// In-place BF16 `W2` transpose `[out_dim, inter_dim] -> [inter_dim, out_dim]` (`w2_col`).
pub fn transposeBf16InPlace(
    allocator: std.mem.Allocator,
    data: []u16,
    out_dim: usize,
    inter_dim: usize,
) Error!void {
    return transposeSliceInPlace(u16, allocator, data, out_dim, inter_dim);
}

/// Tiled out-of-place BF16 `W2` transpose `[out_dim, inter_dim] -> [inter_dim, out_dim]`.
pub fn transposeBf16Tiled(
    src: []const u16,
    dst: []u16,
    out_dim: usize,
    inter_dim: usize,
    tile: usize,
) Error!void {
    return transposeSliceTiled(u16, src, dst, out_dim, inter_dim, tile);
}

/// Validates alignment (`out_dim % 32 == 0`) and returns `out_dim / 32` block count.
pub fn mxfp4OutBlocks(out_dim: usize) Error!usize {
    if (out_dim == 0) return error.InvalidShape;
    if ((out_dim % mxfp4_group_size) != 0) return error.AlignmentError;
    return out_dim / mxfp4_group_size;
}

/// In-place MXFP4 block grid transpose `[out_dim/32, inter_dim] -> [inter_dim, out_dim/32]`.
pub fn transposeMxfp4BlocksInPlace(
    allocator: std.mem.Allocator,
    blocks: []Mxfp4Block,
    out_dim: usize,
    inter_dim: usize,
) Error!void {
    const out_blocks = try mxfp4OutBlocks(out_dim);
    return transposeSliceInPlace(Mxfp4Block, allocator, blocks, out_blocks, inter_dim);
}

/// Tiled out-of-place MXFP4 block grid transpose `[out_dim/32, inter_dim] -> [inter_dim, out_dim/32]`.
pub fn transposeMxfp4BlocksTiled(
    src: []const Mxfp4Block,
    dst: []Mxfp4Block,
    out_dim: usize,
    inter_dim: usize,
    tile: usize,
) Error!void {
    const out_blocks = try mxfp4OutBlocks(out_dim);
    return transposeSliceTiled(Mxfp4Block, src, dst, out_blocks, inter_dim, tile);
}

/// Atomic in-place transpose for split MXFP4 planes (`[out_dim/32, inter_dim]` nibbles + scales).
pub fn transposeMxfp4SplitInPlace(
    allocator: std.mem.Allocator,
    packed_nibbles: [][mxfp4_packed_bytes]u8,
    scales_ue8m0: []u8,
    out_dim: usize,
    inter_dim: usize,
) Error!void {
    const out_blocks = try mxfp4OutBlocks(out_dim);
    const total = try checkedProduct(out_blocks, inter_dim);
    if (packed_nibbles.len != total or scales_ue8m0.len != total) return error.BufferSizeMismatch;
    if (out_blocks == 1 or inter_dim == 1) return;
    if (out_blocks == inter_dim) {
        transposeSquareInPlace([mxfp4_packed_bytes]u8, packed_nibbles, out_blocks);
        transposeSquareInPlace(u8, scales_ue8m0, out_blocks);
        return;
    }
    const n_bytes = (total - 1) / 8 + 1;
    const visited = try allocator.alloc(u8, n_bytes);
    defer allocator.free(visited);
    transposeWithVisited([mxfp4_packed_bytes]u8, packed_nibbles, out_blocks, inter_dim, visited);
    transposeWithVisited(u8, scales_ue8m0, out_blocks, inter_dim, visited);
}

/// Checks that every BF16 weight in a flat buffer is finite (no NaN or Inf).
pub fn hasNonFiniteBf16(weights: []const u16) bool {
    for (weights) |bits| {
        if ((bits & 0x7F80) == 0x7F80) return true;
    }
    return false;
}

/// Checks whether any MXFP4 block decodes to NaN (`scale == 255`) or binary32 Inf (`scale == 253|254`).
pub fn hasNonFiniteMxfp4(blocks: []const Mxfp4Block) bool {
    for (blocks) |blk| {
        if (blk.scale_ue8m0 <= 252) continue;
        if (blk.scale_ue8m0 == 255) return true;
        const limit: u8 = if (blk.scale_ue8m0 == 254) 4 else 6;
        for (blk.packed_e2m1) |byte| {
            if ((byte & 0x07) >= limit or ((byte >> 4) & 0x07) >= limit) return true;
        }
    }
    return false;
}

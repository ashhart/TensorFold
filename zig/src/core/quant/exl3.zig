//! EXL3 trellis matrices on a device, as a checkpoint stores them: a format the engine names beside core's, as NVFP4.
const std = @import("std");

/// One matrix (or a stack of `experts` of one shape) on the device: mul1/mul24 trellis words, then fp16 suh and svh.
pub const Matrix = struct {
    /// [experts][K/16, N/16, 16 * bits] int16 (or load-time N-block-major packed when `packed_nb` is true).
    trellis: u64,
    /// fp16 [experts][K] and [experts][N].
    suh: u64,
    svh: u64,
    /// Twice the bits a weight (the tile's int16 words over 8).
    halves: u8,
    experts: u32 = 1,
    /// True for EXL3-INT8 (0x00DCD12D mul24 codebook, RDNA4 WMMA B-fragment tile placement).
    mul24: bool = false,
    /// True when trellis words are packed as [N/128, K/16, 8_tiles, 4*halves] u32 bursts.
    packed_nb: bool = false,
};

/// The bits of a stored trellis from its tile's last dimension (16 a bit), null for a half-bit or odd width.
pub fn halvesOf(last: usize) ?u8 {
    if (last == 0 or last % 16 != 0 or last / 16 > 8) return null;
    return @intCast(last / 8);
}

/// True when an EXL3 matrix can be packed into N-block-major [N/128, K/16, 8_tiles, 4*halves] bursts without padding.
pub fn canPackNb(k: usize, n: usize, halves: u8) bool {
    return (halves == 8 or halves == 10 or halves == 12 or halves == 16) and k >= 128 and n >= 128 and k % 128 == 0 and n % 128 == 0;
}

/// True when a mul24 matrix can be packed into N-block-major kb128 u32x4 wave bursts without padding.
pub fn canPackMul24Nb(k: usize, n: usize, halves: u8) bool {
    return (halves == 8 or halves == 12) and k >= 128 and n >= 128 and k % 128 == 0 and n % 128 == 0;
}

/// Byte-safe exact permutation: raw [K/16, N/16, 4*halves] u32 -> [N/128, K/16, 8_tiles, 4*halves] (2B-aligned).
pub fn packNb(src_bytes: []const u8, dst_bytes: []u8, k: usize, n: usize, halves: u8) void {
    std.debug.assert(canPackNb(k, n, halves));
    const tw_bytes: usize = @as(usize, halves) * 16;
    const nb_bytes: usize = 8 * tw_bytes;
    const n_nb = n / 128;
    const n_k16 = k / 16;
    const n_tiles = n / 16;
    const total_bytes = n_k16 * n_tiles * tw_bytes;
    std.debug.assert(src_bytes.len == total_bytes and dst_bytes.len == total_bytes);
    for (0..n_nb) |nb| {
        for (0..n_k16) |k16| {
            const s_off = (k16 * n_tiles + nb * 8) * tw_bytes;
            const d_off = (nb * n_k16 + k16) * nb_bytes;
            @memcpy(dst_bytes[d_off..][0..nb_bytes], src_bytes[s_off..][0..nb_bytes]);
        }
    }
}

/// Byte-safe N-block-major packer restricted to mul24 widths (k8 / k12).
pub fn packMul24Nb(src_bytes: []const u8, dst_bytes: []u8, k: usize, n: usize, halves: u8) void {
    std.debug.assert(canPackMul24Nb(k, n, halves));
    packNb(src_bytes, dst_bytes, k, n, halves);
}

test "a trellis's width from its tiles: whole bits only" {
    try std.testing.expectEqual(@as(?u8, null), halvesOf(0));
    try std.testing.expectEqual(@as(?u8, 8), halvesOf(64));
    try std.testing.expectEqual(@as(?u8, 16), halvesOf(128));
    try std.testing.expectEqual(@as(?u8, null), halvesOf(72));
    try std.testing.expectEqual(@as(?u8, null), halvesOf(144));
}

test "canPackNb and canPackMul24Nb enforce widths and 128-element alignment" {
    for ([_]u8{ 8, 10, 12, 16 }) |halves| try std.testing.expect(canPackNb(128, 256, halves));
    for ([_]u8{ 4, 6, 9, 14, 18 }) |halves| try std.testing.expect(!canPackNb(128, 256, halves));
    try std.testing.expect(!canPackNb(64, 128, 8));
    try std.testing.expect(!canPackNb(128, 192, 8));

    try std.testing.expect(canPackMul24Nb(128, 128, 8));
    try std.testing.expect(canPackMul24Nb(256, 384, 12));
    try std.testing.expect(!canPackMul24Nb(128, 128, 10));
    try std.testing.expect(!canPackMul24Nb(128, 128, 16));
    try std.testing.expect(!canPackMul24Nb(128, 64, 8));
}

test "packNb is a bijection preserving every word across k8, k10, k12, and k16" {
    for ([_]u8{ 8, 10, 12, 16 }) |halves| {
        const k: usize = 256;
        const n: usize = 384;
        const tw: usize = @as(usize, halves) * 4;
        const n_k16 = k / 16;
        const n_tiles = n / 16;
        const total = n_k16 * n_tiles * tw;
        const src = try std.testing.allocator.alloc(u32, total);
        defer std.testing.allocator.free(src);
        const dst = try std.testing.allocator.alloc(u32, total);
        defer std.testing.allocator.free(dst);
        for (src, 0..) |*v, i| v.* = @intCast(i ^ 0x3c3c0000);
        packNb(std.mem.sliceAsBytes(src), std.mem.sliceAsBytes(dst), k, n, halves);
        for (0..(n / 128)) |nb| {
            for (0..n_k16) |k16| {
                for (0..8) |t| {
                    for (0..tw) |w| {
                        const got = dst[((nb * n_k16 + k16) * 8 + t) * tw + w];
                        const want = src[(k16 * n_tiles + nb * 8 + t) * tw + w];
                        try std.testing.expectEqual(want, got);
                    }
                }
            }
        }
    }
}

test "packMul24Nb is a bijection preserving every word across k8 and k12" {
    for ([_]u8{ 8, 12 }) |halves| {
        const k: usize = 256;
        const n: usize = 256;
        const tw: usize = @as(usize, halves) * 4;
        const n_k16 = k / 16;
        const n_tiles = n / 16;
        const total = n_k16 * n_tiles * tw;
        const src = try std.testing.allocator.alloc(u32, total);
        defer std.testing.allocator.free(src);
        const dst = try std.testing.allocator.alloc(u32, total);
        defer std.testing.allocator.free(dst);
        for (src, 0..) |*v, i| v.* = @intCast(i ^ 0x5a5a0000);
        packMul24Nb(std.mem.sliceAsBytes(src), std.mem.sliceAsBytes(dst), k, n, halves);
        for (0..2) |nb| {
            for (0..n_k16) |k16| {
                for (0..8) |t| {
                    for (0..tw) |w| {
                        const got = dst[((nb * n_k16 + k16) * 8 + t) * tw + w];
                        const want = src[(k16 * n_tiles + nb * 8 + t) * tw + w];
                        try std.testing.expectEqual(want, got);
                    }
                }
            }
        }
    }
}

test "packMul24Nb handles 2-byte-aligned mmap safetensors slices" {
    const k: usize = 128;
    const n: usize = 128;
    const halves: u8 = 12;
    const nbytes = (k / 16) * (n / 16) * @as(usize, halves) * 16;
    const raw_a = try std.testing.allocator.alloc(u8, nbytes);
    defer std.testing.allocator.free(raw_a);
    const raw_u = try std.testing.allocator.alloc(u8, nbytes + 2);
    defer std.testing.allocator.free(raw_u);
    for (raw_a, 0..) |*b, i| b.* = @truncate(i *% 37 +% 11);
    @memcpy(raw_u[2..][0..nbytes], raw_a);
    const dst_aligned = try std.testing.allocator.alloc(u8, nbytes);
    defer std.testing.allocator.free(dst_aligned);
    const dst_unaligned = try std.testing.allocator.alloc(u8, nbytes);
    defer std.testing.allocator.free(dst_unaligned);
    packMul24Nb(raw_a, dst_aligned, k, n, halves);
    packMul24Nb(raw_u[2..][0..nbytes], dst_unaligned, k, n, halves);
    try std.testing.expectEqualSlices(u8, dst_aligned, dst_unaligned);
}

//! Opt-in raw row-major 6/8-bit MLX affine head kernels (affine8.cu) for host-mapped tied embeddings.
const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const affine_chunks = @import("affine_chunks.zig");
const qlinear = @import("qlinear.zig");
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

/// Unchanged row-major MLX affine codes and [n, k / 64] BF16 tables for raw-head decode.
pub const AffineNRaw = struct { w: u64, s: u64, b: u64, n: usize, k: usize, bits: u8 };

/// affine8.cu's raw row-major head descriptor; only its output-column geometry is passed separately.
pub const RawGemvPart = extern struct { w: u64, scales: u64, biases: u64, out: u64, n: c_int, sk: c_int, tiles: c_int };

comptime {
    std.debug.assert(@sizeOf(RawGemvPart) == 48);
}

pub const RawHeadKernels = struct {
    functions: [2]Function, // raw MLX heads: six-bit and eight-bit
    blocks: [2]usize,
};

/// Raw GEMV keeps one row-major 64x64 group beside each stage while it transposes into the resident tile bytes.
pub fn smem(bits: u8) u32 {
    return qlinear.gemvSmem(bits) + 6 * (64 * 64 * @as(u32, bits) / 8);
}

pub fn resolve(mod: Module, sms: usize) !RawHeadKernels {
    var raw: RawHeadKernels = undefined;
    for ([_]u8{ 6, 8 }, &raw.functions, &raw.blocks) |bits, *f, *blocks| {
        var name: [40]u8 = undefined;
        f.* = try mod.function(try std.fmt.bufPrintSentinel(&name, "tf_affine{d}_raw_gemv", .{bits}, 0));
        try f.allowDynamicShared(smem(bits));
        blocks.* = @max(1, try f.occupancy(128, smem(bits))) * sms;
    }
    return raw;
}

pub fn require(a: *const qlinear.AffineNKernels) error{RawHeadKernelsUnavailable}!RawHeadKernels {
    return a.raw_head orelse error.RawHeadKernelsUnavailable;
}

/// Raw MLX [n, k] packed weights and [n, k/64] BF16 tables -> out (rows, n), byte-equal to tiled decode.
pub fn decode(a: *const qlinear.AffineNKernels, s: Stream, x: u64, xs: u64, q: AffineNRaw, out: u64, rows: usize) !void {
    if (rows == 0) return error.UnsupportedShape;
    if (rows > affine_chunks.decode_rows_per_tile) return error.WindowTooWide;
    if (q.bits != 6 and q.bits != 8) return error.UnsupportedWidth;
    if (q.n == 0 or q.k == 0 or q.k % 64 != 0) return error.UnsupportedShape;
    const raw = try require(a);
    const at: usize = if (q.bits == 6) 0 else 1;
    const sk = qlinear.splitK(q.n, q.k);
    const tiles = (q.n + 63) / 64;
    const part: RawGemvPart = .{ .w = q.w, .scales = q.s, .biases = q.b, .out = out, .n = @intCast(q.n), .sk = @intCast(sk), .tiles = @intCast(tiles) };
    var g: launch_.Args = .{};
    g.add(x);
    g.add(xs);
    g.add(part);
    for ([_]usize{ rows, q.k, q.k }) |v| g.add(@as(c_int, @intCast(v)));
    const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(@min(tiles, raw.blocks[at])) }, .block = .{ .x = 128 }, .shared = smem(q.bits), .pdl = a.pdl };
    try launch_.launch(raw.functions[at], cfg, s, &g);
}

test "AffineN raw head shared bytes match affine8.cu" {
    try std.testing.expectEqual(@as(u32, 51072), smem(6));
    try std.testing.expectEqual(@as(u32, 63360), smem(8));
}

test "AffineN raw head requires opt-in resolution" {
    var kernels: qlinear.AffineNKernels = undefined;
    kernels.raw_head = null;
    try std.testing.expectError(error.RawHeadKernelsUnavailable, require(&kernels));
}

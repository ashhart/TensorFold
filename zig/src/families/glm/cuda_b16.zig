//! GLM-5.3-Flash's BF16 matmuls on CUDA (attention, router, shared experts): the Python family's B16 path.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const glue = @import("cuda_glue.zig");
const mm = @import("cuda_mm.zig");

/// qmm.SPLIT_TARGET, B16_SPLIT_COLS, B16_BK, geometry.MLA_B16_SLICES and MLA_B16_ROWS_FROM.
pub const split_target = 192;
pub const split_cols = 64;
pub const bk = 64;
pub const max_slices = 8;
pub const rows_from = 128;
/// Eight 16-row stripes and the widest split launch's 64-column tiles; 32-column tiles need no more.
pub const ticket_bytes = 8 * 384 * 4;

/// qmm.b16_split_k: K slices doubled while the 64-column tiles stay under 192 and each slice keeps 4 steps of 64.
pub fn splitK(n: usize, k: usize) usize {
    const tiles = (n + split_cols - 1) / split_cols;
    const steps = k / bk;
    var sk: usize = 1;
    while (sk < max_slices and tiles * sk < split_target and steps % (sk * 2) == 0 and steps / (sk * 2) >= 4) sk *= 2;
    return sk;
}

/// Triton's one-row _bmm (aot.json M = 1, GB10): BLOCK_N, stages by (n, k), one stage -> two; else tf_glm_bmm_decode.
const DecodeTile = struct { n: usize, k: usize, bn: u32, st: u32 };
const decode_tiles = [_]DecodeTile{
    .{ .n = 4096, .k = 4096, .bn = 32, .st = 2 },  .{ .n = 4096, .k = 128, .bn = 32, .st = 2 },
    .{ .n = 4096, .k = 2816, .bn = 32, .st = 2 },  .{ .n = 4096, .k = 5632, .bn = 32, .st = 2 },
    .{ .n = 5376, .k = 1536, .bn = 32, .st = 2 },  .{ .n = 8192, .k = 1536, .bn = 32, .st = 2 },
    .{ .n = 12576, .k = 4096, .bn = 32, .st = 3 }, .{ .n = 4096, .k = 1024, .bn = 32, .st = 3 },
    .{ .n = 160, .k = 4096, .bn = 32, .st = 3 },   .{ .n = 1280, .k = 4096, .bn = 32, .st = 3 },
    .{ .n = 2816, .k = 128, .bn = 32, .st = 3 },   .{ .n = 2688, .k = 128, .bn = 32, .st = 3 },
    .{ .n = 4096, .k = 8192, .bn = 64, .st = 2 },  .{ .n = 4096, .k = 704, .bn = 64, .st = 2 },
    .{ .n = 4096, .k = 16384, .bn = 64, .st = 2 }, .{ .n = 4096, .k = 1536, .bn = 64, .st = 2 },
    .{ .n = 4096, .k = 2048, .bn = 64, .st = 2 },  .{ .n = 16384, .k = 1536, .bn = 64, .st = 2 },
    .{ .n = 2048, .k = 4096, .bn = 64, .st = 2 },  .{ .n = 1408, .k = 4096, .bn = 64, .st = 2 },
    .{ .n = 8192, .k = 128, .bn = 64, .st = 2 },   .{ .n = 24896, .k = 4096, .bn = 64, .st = 2 },
    .{ .n = 77440, .k = 4096, .bn = 64, .st = 2 }, .{ .n = 154880, .k = 4096, .bn = 64, .st = 2 },
};

fn decodeTile(n: usize, k: usize) ?DecodeTile {
    for (decode_tiles) |t| if (t.n == n and t.k == k) return t;
    return null;
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// The stable zeroed ticket prefix, then fp32 split-K partials (0 above the decode window).
pub fn partBytes(m: usize, n: usize, k: usize) usize {
    if (m >= rows_from) return 0;
    const sk = splitK(n, k);
    return ticket_bytes + if (sk > 1) sk * m * n * 4 else 0;
}

/// qmm.matmul for a B16 weight: out [m][n] bf16 (fp32 with `wide`) = x . w; 128+ rows sum in registers.
pub fn matmul(set: glue.Set, stream: cuda.Stream, x: u64, x_stride: usize, w: u64, out: u64, part: u64, m: usize, n: usize, k: usize, wide: bool) !void {
    if (k % bk != 0) return error.KNotMultipleOf64;
    if (set.mm) |mk| { // tiled weights, packed or bf16; they leave the raw kernels' stable ticket prefix alone
        const t: mm.Tiled = if (set.packs) |p| p.tiled(w, n, k) else .{ .w = w, .n = n, .k = k };
        return mm.matmul(mk, stream, x, x_stride, t, out, part + ticket_bytes, m, wide, set.prompt);
    }
    const sk = splitK(n, k);
    const last = set.splitk_last and m < rows_from and sk > 1;
    const partial = part + ticket_bytes;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(w);
    a.add(out);
    if (m < rows_from) a.add(if (sk > 1) partial else out);
    inline for (.{ @as(i64, @intCast(m)), @as(i64, @intCast(x_stride)), @as(i64, @intCast(n)), @as(i64, @intCast(k)), @as(c_int, @intCast(sk)), @as(c_int, @intFromBool(wide)) }) |v| a.add(v);
    if (m >= rows_from and x % 16 == 0 and x_stride % 8 == 0 and n % 8 == 0 and out % 16 == 0) { // the cp.async tiles
        // One slice past 256 columns: 128 x 128 blocks, two an SM; K slices or narrow outputs: 128 x 64 blocks.
        const one = sk == 1 and n > 256;
        const f = if (one) set.glue.bmm_tile1 else set.glue.bmm_tile;
        const bn: usize = if (one) 128 else 64;
        const shared: u32 = if (one) glue.bmm_tile1_smem[@intFromBool(wide)] else glue.bmm_tile_smem;
        return cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(cdiv(m, 128)), .y = @intCast(cdiv(n, bn)) }, .block = .{ .x = 256 }, .shared = shared }, stream, &a);
    }
    if (m >= rows_from) return cuda_pdl.launch(set.glue.bmm_rows, .{ .grid = .{ .x = @intCast(cdiv(m, 128)), .y = @intCast(cdiv(n, 64)) }, .block = .{ .x = 128 } }, stream, &a);
    a.add(if (last) part else @as(u64, 0));
    if (decodeTile(n, k)) |t| {
        if (x % 16 == 0 and x_stride % 8 == 0 and n % 8 == 0 and out % 16 == 0 and part % 16 == 0) {
            const f = switch (t.bn * 10 + t.st) {
                321 => set.glue.bmm_d32s1,
                322 => set.glue.bmm_d32s2,
                323 => set.glue.bmm_d32s3,
                642 => set.glue.bmm_d64s2,
                else => unreachable,
            };
            const shared: u32 = t.st * (16 + t.bn) * bk * 2; // Tile<16, bn, 64, st, 1, 4>'s stages (the output tile is smaller)
            try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(cdiv(m, 16)), .y = @intCast(cdiv(n, t.bn)), .z = @intCast(sk) }, .block = .{ .x = 128 }, .shared = shared }, stream, &a);
            if (sk > 1 and !last) try glue.sliceSum(set, stream, partial, out, m * n, sk, wide);
            return;
        }
    }
    try cuda_pdl.launch(set.glue.bmm_decode, .{ .grid = .{ .x = @intCast(cdiv(m, 16)), .y = @intCast(cdiv(n, 64)), .z = @intCast(sk) }, .block = .{ .x = 128 } }, stream, &a);
    if (sk > 1 and !last) try glue.sliceSum(set, stream, partial, out, m * n, sk, wide);
}

/// qmm.group_sums: (m, k) bf16 rows (stride `x_stride`) -> (m, k / 64) fp32 sums of each 64 inputs.
pub fn groupSums(set: glue.Set, stream: cuda.Stream, x: u64, x_stride: usize, xs: u64, m: usize, k: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ x, xs, @as(i64, @intCast(x_stride)), @as(i64, @intCast(k / 64)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.group_sums, .{ .grid = .{ .x = @intCast(m), .y = @intCast(cdiv(k / 64, 16)) }, .block = .{ .x = 128 } }, stream, &a);
}

/// TF_GLM_SPLITK_LAST (default on): a split decode tile's last CTA sums its slices in order.
pub fn splitkLast() !bool {
    return @import("sys").environment.read(bool, "TF_GLM_SPLITK_LAST", true);
}

test "K slices as qmm.py picks them" {
    try std.testing.expectEqual(@as(usize, 1), splitK(12576, 4096)); // 197 tiles: past the target at one slice
    try std.testing.expectEqual(@as(usize, 4), splitK(4096, 4096)); // 64 tiles: 2, then 4 (256 past the target)
    try std.testing.expectEqual(@as(usize, 8), splitK(160, 4096));
    try std.testing.expectEqual(@as(usize, 1), splitK(4096, 128)); // two steps: no slice keeps four
    try std.testing.expectEqual(@as(usize, 0), partBytes(200, 4096, 4096));
}

const SplitCapture = struct {
    var matmuls: usize = 0;
    var reductions: usize = 0;
    var clears: usize = 0;

    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        if (@intFromPtr(f) == 2) reductions += 1 else matmuls += 1;
        return cuda.abi.success;
    }

    fn clear(_: u64, _: c_uint, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        clears += 1;
        return cuda.abi.success;
    }
};

test "GLM split-K last block: one matmul launch and no separate reduction" {
    SplitCapture.matmuls = 0;
    SplitCapture.reductions = 0;
    SplitCapture.clears = 0;
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = SplitCapture.launch;
    d.api.cuLaunchKernelEx = @import("cuda_pdl.zig").forwardEx(SplitCapture.launch);
    d.api.cuMemsetD32Async = SplitCapture.clear;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var raw: glue.Kernels = undefined;
    raw.bmm_d32s2 = .{ .d = &d, .handle = @ptrFromInt(1) };
    raw.slice_sum = .{ .d = &d, .handle = @ptrFromInt(2) };
    try matmul(.{ .glue = &raw }, stream, 0x1000, 4096, 0x2000, 0x3000, 0x4000, 1, 4096, 4096, false);
    try std.testing.expectEqual(@as(usize, 1), SplitCapture.matmuls);
    try std.testing.expectEqual(@as(usize, 0), SplitCapture.reductions);
    try std.testing.expectEqual(@as(usize, 0), SplitCapture.clears);
}

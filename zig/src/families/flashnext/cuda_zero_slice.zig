//! Part's cap-stride zero slice: a one-rank native out projection's writeback adds it once, not sk - 1 cleared slices.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");

const dims = wt.dims;

/// A lane write into part that reaches the zero slice: a legacy tile's slices, or a native slice past cap rows.
pub fn spends(native: bool, sk: usize, m: usize, n: usize, cap: usize) bool {
    return sk > 1 and (!native or m * n > cap * dims);
}

/// Whether an RHT-NVFP4 out projection writes unclustered split-K FP32 slices directly into s.part (no reduce_kernel).
pub fn usesRht4Slices(native: ?cuda.qmmf.Weight, m: usize, cap: usize) bool {
    const w = native orelse return false;
    if (w.mode != .rht4 or m == 0 or m > 512) return false;
    const sk = cuda.qmmf_rht4.slices(w);
    return sk > 1 and sk * m <= @import("cuda_scratch_sizes.zig").partRows(cap);
}

/// Pass.lane into s.part: spends the zero slice as it must; EXL3/RHT4/native write direct slice(s) without redundant zero clears; else null.
pub fn lane(k: *const parts.Kernels, stream: cuda.Stream, s: *parts.Scratch, zero: bool, x: u64, w: wt.Q4, part: u64, m: usize, sk: usize) !?usize {
    if (part != s.part) return null;
    if (w.exl3 != null) {
        if (spends(true, sk, m, w.n, s.cap)) s.part_zero = false;
        if (!zero or sk == 1) return null;
        const tiles = @import("cuda_tiles.zig");
        try tiles.matmulExl3(k, stream, x, w, part, s.native_part, tiles.Exl3Scratch.from(s), m, true);
        return 1;
    }
    if (sk > 1 and usesRht4Slices(w.native, m, s.cap)) {
        const native = w.native.?;
        const sk_r = cuda.qmmf_rht4.slices(native);
        if (sk_r * m * w.n > s.cap * dims) s.part_zero = false;
        return try cuda.qmmf_rht4.matmulF32Slices(k.native_lane, stream, x, w.k, m, native, part);
    }
    if (spends(w.native != null, sk, m, w.n, s.cap)) s.part_zero = false;
    const native = w.native orelse return null;
    if (!zero or sk == 1) return null;
    try k.nativeMatmul(stream, x, w.k, m, native, part, s.native_part, .f32);
    return 1;
}

/// 1-rank prompt BF16 direct write into s.part: lossless because wb_slices immediately rounds the single slice to BF16.
pub fn laneBf16(k: *const parts.Kernels, stream: cuda.Stream, s: *parts.Scratch, zero: bool, x: u64, w: wt.Q4, part: u64, m: usize, sk: usize) !?usize {
    if (part != s.part or !zero or sk == 1) return null;
    if (m * w.n * 2 > s.cap * dims * 4) s.part_zero = false;
    if (w.exl3 != null) {
        const tiles = @import("cuda_tiles.zig");
        try tiles.matmulExl3(k, stream, x, w, part, s.native_part, tiles.Exl3Scratch.from(s), m, false);
        return 1;
    }
    const native = w.native orelse return null;
    try k.nativeMatmul(stream, x, w.k, m, native, part, s.native_part, .bf16);
    return 1;
}

/// A layer's out projection may skip its clears: the zero slice intact, nothing kept, one rank, a native projection.
pub fn usable(intact: bool, mix_branch: u64, collective: bool, native_out: bool) bool {
    return intact and mix_branch == 0 and !collective and native_out;
}

pub const Slices = struct { stride: usize, count: usize };

/// The layer writeback's slices of part: the projection's and the zero slice at cap rows, else its own at n rows.
pub fn slices(zero: bool, cap: usize, n: usize, out_slices: usize) Slices {
    return if (zero) .{ .stride = cap * dims, .count = 2 } else .{ .stride = n * dims, .count = out_slices };
}

/// One rank's down kernel and sharedScatter write every MoE slot; another rank needs y cleared for the rank sum.
pub fn clearsY(world: usize, rank: usize) bool {
    return world != 1 or rank != 0;
}

test {
    _ = @import("cuda_zero_slice_test.zig");
}

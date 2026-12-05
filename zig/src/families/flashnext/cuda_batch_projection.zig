//! Projection lanes, including a block-FP8 projection's exact BF16 tail copy.
const tiles = @import("cuda_tiles.zig");
const zs = @import("cuda_zero_slice.zig");
const ops = @import("cuda_batch_ops.zig");
const Q4 = @import("cuda_projection.zig").Projection;

pub fn lane(self: anytype, x: u64, xs: u64, w: Q4, out: u64, part: u64, m: usize, sk: usize) !usize {
    if (w.tail) |t| {
        // the FP8G rows over the whole output, its zero rows where the tail goes, then the tail copied in
        if (sk != 1 or self.s.tail == 0) return error.UnexpectedTensor;
        const used = try tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, m, sk);
        if (used != 1) return error.UnexpectedTensor;
        try self.k.nativeMatmul(self.stream, x, w.k, m, t.native, self.s.tail, self.s.native_part, .bf16);
        try ops.copyCols(self.k, self.stream, self.s.tail, t.n, out + t.at * 2, w.n, t.n, m);
        return 1;
    }
    if (try zs.lane(self.k, self.stream, self.s, self.zero_slices, x, w, part, m, sk)) |one| return one;
    return tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, m, sk);
}

const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Projection lanes, including a block-FP8 projection's exact BF16 tail copy.
        const tiles = @import("cuda_tiles.zig").NS(S);
        const hc = @import("cuda_batch_hc.zig").NS(S);
        const ops = @import("cuda_batch_ops.zig").NS(S);
        const Q4 = @import("cuda_projection.zig").Projection;

        pub fn lane(self: anytype, x: u64, xs: u64, w: Q4, out: u64, part: u64, m: usize, sk: usize) !usize {
            if (w.tailPart()) |t| {
                // FP8G rows over the whole output, zeros where the tail goes, then copy tail in
                if (sk != 1 or self.s.tail == 0) return error.UnexpectedTensor;
                const used = try tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, m, sk, tiles.reducedOk(self.tri));
                if (used != 1) return error.UnexpectedTensor;
                try self.k.nativeMatmul(self.stream, x, w.k, m, t.native, self.s.tail, self.s.native_part, .bf16);
                try ops.copyCols(self.k, self.stream, self.s.tail, t.n, out + t.at * 2, w.n, t.n, m);
                return 1;
            }
            return if (w.isSplitParts()) hc.laneParts(self, x, w, out, m, sk) else tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, m, sk, tiles.reducedOk(self.tri));
        }
    };
}

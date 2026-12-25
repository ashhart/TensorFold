const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Exact output-column projections: gather BF16 heads, compute full dot products, then gather FP32 outputs.
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const ops = @import("cuda_batch_ops.zig").NS(S);
        const Layer = @import("cuda_prompt_load.zig").NS(S).Layer;

        const dims = wt.dims;
        const out_sk = wt.out_sk;

        /// Write full FP32 output rows into part without adding partial products across ranks.
        pub fn out(self: anytype, x: u64, xs: u64, lw: *const Layer) !usize {
            const s = self.s;
            const n = self.rows;
            const cut = lw.dense_cut orelse return self.lane(x, xs, lw.out, s.dummy, s.part, n, out_sk);
            const native = lw.out.native orelse return error.UnexpectedTensor;
            const c = self.m.collective orelse return error.TensorParallelUnavailable;
            const world = c.world;
            const want_heads = @import("cuda_heads.zig").NS(S).Heads.split(world) catch return error.UnexpectedTensor;
            if (n == 0 or n > s.cap or (world != 2 and world != 4) or !lw.heads.eql(want_heads) or
                cut.width() != dims / world or cut.from != c.rank * (dims / world) or
                native.n != dims / world or native.k != wt.out_k or
                native.sk != @import("cuda").qmmf.splitK(dims, wt.out_k)) return error.UnexpectedTensor;
            const width = lw.heads.valueDim();
            try c.gather(self.stream, x, s.rank_gather, n * width);
            // one row: the ranks' gathered blocks are already the row, their outputs
            const one = n == 1;
            if (!one) for (0..world) |rank| try ops.copyCols(self.k, self.stream, s.rank_gather + rank * n * width * 2, width, s.rank_input + rank * width * 2, world * width, width, n);
            try self.k.native_lane.matmulF32(self.stream, if (one) s.rank_gather else s.rank_input, world * width, n, native, s.rank_output, s.native_part);
            try c.gatherF32(self.stream, s.rank_output, if (one) s.part else s.rank_result, n * cut.width());
            if (one) return 1;
            // copyCols moves 16-bit words, so two words preserve every FP32 value's bits.
            for (0..world) |rank| try ops.copyCols(self.k, self.stream, s.rank_result + rank * n * cut.width() * 4, cut.width() * 2, s.part + rank * cut.width() * 4, dims * 2, cut.width() * 2, n);
            return 1;
        }

        test {
            _ = @import("cuda_dense_split.zig").NS(S);
            if (@import("builtin").os.tag != .windows) _ = @import("cuda_split_lane_test.zig").NS(S);
        }
    };
}

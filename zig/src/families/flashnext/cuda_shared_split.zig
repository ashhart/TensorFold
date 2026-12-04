const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A shared expert keeps full dot products: gather BF16 intermediate rows, then write disjoint output columns.
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const ops = @import("cuda_batch_ops.zig").NS(S);
        const mixed = @import("cuda_mixed_experts.zig").NS(S);

        pub fn run(self: anytype, native: *const mixed.Owned, n: usize) !void {
            if (!native.split_shared and native.rank != 0) return;
            const s = self.s;
            const dims = wt.dims;
            const glue = self.tri.own orelse return error.NativeGlueRequired;
            const width = if (native.split_shared) native.shared_width / 2 else native.shared_width;
            try self.k.native_lane.matmul(self.stream, s.mixed, dims, n, native.shared[0].native.?, s.shared_gate, s.native_part);
            try self.k.native_lane.matmul(self.stream, s.mixed, dims, n, native.shared[1].native.?, s.shared_up, s.native_part);
            try glue.sharedSwiGLU(self.stream, s.shared_gate, s.shared_up, s.shared_act, n, width);
            var input = s.shared_act;
            if (native.split_shared) {
                const c = self.m.collective orelse return error.TensorParallelUnavailable;
                try c.gather(self.stream, input, s.rank_gather, n * width);
                // one row: the ranks' gathered blocks are the row the down projection reads
                if (n > 1) for (0..2) |rank| try ops.copyCols(self.k, self.stream, s.rank_gather + rank * n * width * 2, width, s.rank_input + rank * width * 2, native.shared_width, width, n);
                input = if (n == 1) s.rank_gather else s.rank_input;
            }
            // the whole expert's down goes straight into its slot (cuda_batch_side.down), as on the side stream
            if (!native.split_shared) return @import("cuda_batch_side.zig").NS(S).down(self, self.stream, input, native, n);
            try self.k.native_lane.matmulF32(self.stream, input, native.shared_width, n, native.shared[2].native.?, s.shared_out, s.native_part);
            // Every routed slot and the peer's output columns stay at the zeros set before the expert launches.
            try ops.copyCols(self.k, self.stream, s.shared_out, dims, s.y + (s.slots - 1) * dims * 4 + native.rank * dims * 2, s.slots * dims * 2, dims, n);
        }
    };
}

const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Part's cap-stride zero slice: a native out projection's writeback adds it.
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);

        const dims = wt.dims;

        /// A lane write into part that reaches the zero slice: a legacy tile's slices, or a native slice past cap rows.
        pub fn spends(native: bool, sk: usize, m: usize, n: usize, cap: usize) bool {
            return sk > 1 and (!native or m * n > cap * dims);
        }

        /// Pass.lane into s.part: spends the zero slice as it must.
        pub fn lane(k: *const parts.Kernels, stream: cuda.Stream, s: *parts.Scratch, zero: bool, x: u64, w: wt.Q4, part: u64, m: usize, sk: usize) !?usize {
            if (part != s.part) return null;
            if (spends(w.native != null, sk, m, w.n, s.cap)) s.part_zero = false;
            const native = w.native orelse return null;
            if (!zero or sk == 1) return null;
            try k.nativeMatmul(stream, x, w.k, m, native, part, s.native_part, .f32);
            return 1;
        }

        /// A layer's out projection may skip its clears: the zero slice intact.
        pub fn usable(intact: bool, mix_branch: u64, collective: bool, native_out: bool) bool {
            return intact and mix_branch == 0 and !collective and native_out;
        }

        pub const Slices = struct { stride: usize, count: usize };

        /// The layer writeback's slices of part: the projection's and the zero slice.
        pub fn slices(zero: bool, cap: usize, n: usize, out_slices: usize) Slices {
            return if (zero) .{ .stride = cap * dims, .count = 2 } else .{ .stride = n * dims, .count = out_slices };
        }

        /// One rank's down kernel writes every MoE slot; another needs y cleared.
        pub fn clearsY(world: usize, rank: usize) bool {
            return world != 1 or rank != 0;
        }

        test {
            _ = @import("cuda_zero_slice_test.zig").NS(S);
        }
    };
}

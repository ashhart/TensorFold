const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Qwen4-35B-A3B's BF16 shared expert inside the TFQ5 MoE launches of passes up to 64 rows, off its own stream.
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mixed = @import("cuda_mixed_experts.zig").NS(S);

        /// The shared expert's weights and its slot of y when the kernels take this pass; null keeps the side stream.
        pub fn take(self: anytype, native: *const mixed.Owned, tk: *const cuda.tfq5.Kernels, l: cuda.tfq5.MoeLayer, n: usize) ?cuda.tfq5_shared.Shared {
            if (comptime !flashnext_geom.isQwen4Moe(S)) return null; // the shape the kernel contract holds them to
            if (tk.shared == null or native.world != 1 or native.rank != 0 or native.split_shared) return null;
            const s = self.s;
            const sh: cuda.tfq5_shared.Shared = .{
                .gate = native.shared[0].native orelse return null,
                .up = native.shared[1].native orelse return null,
                .down = native.shared[2].native orelse return null,
                .act = s.shared_act,
                .y = s.y + (s.slots - 1) * wt.dims * 4,
                .ldy = s.slots * wt.dims,
            };
            const top: u32 = @intCast(s.slots - 1);
            return if (cuda.tfq5_shared.fits(sh, n, wt.dims) and cuda.tfq5_shared.rowsFit(tk, l, top, n)) sh else null;
        }
    };
}

const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! What a batch pass keeps: a read-out's and a layer's kept tensors, and the spans of a training pass.
        const wt = @import("cuda_prompt_wt.zig").NS(S);

        const layers_n = wt.layers_n;

        /// A read-out's kept tensors (fn_back's HcKept): h, normed, v fp32, up, inject.
        pub const HcKeep = struct { h: u64 = 0, normed: u64 = 0, v: u64 = 0, up: u64 = 0, inject: u64 = 0 };

        /// A layer's kept tensors, row strides their own widths; 0 leaves one out.
        pub const LayerKeep = struct {
            /// DeltaNet: projection rows [rows, proj] and the conv history before the chunk.
            proj: u64 = 0,
            hist: u64 = 0,
            /// The chain's end state goes here, the sequence's own left as before the chunk; 0: in place.
            state_out: u64 = 0,
            /// This layer's pending-row log and its control word (fn_late in flashnext_batch.cu); 0: none.
            log: u64 = 0,
            log_ctl: u64 = 0,
            attn_hc: HcKeep = .{},
            mlp_hc: HcKeep = .{},
            /// The mixer's and MoE's branches [rows, dims] bf16 as the write-backs add them.
            mix_branch: u64 = 0,
            moe_branch: u64 = 0,
            /// The MoE layer (fn_back's MoeKept): its input [rows, dims] bf16, experts and weights [rows, 11].
            moe_x: u64 = 0,
            moe_ids: u64 = 0,
            moe_wts: u64 = 0,
            /// Attention (fn_back's AttnKept): q|gate, k and v projections, and o_proj's input, bf16.
            pq: u64 = 0,
            pk: u64 = 0,
            pv: u64 = 0,
            gated: u64 = 0,
        };

        /// What a pass keeps: a drafted window's rollback (cuda_mtp.zig), or a trainer's.
        pub const Keep = struct {
            layers: [layers_n]LayerKeep = @splat(.{}),
            mixer: HcKeep = .{},
            loop: []const Keep = &.{}, // --loop-adapter: each extra pass's core DeltaNet rollback (cuda_loop_draft.zig)
        };

        /// A sequence of a training pass (Pass.spans): its first row and its rows.
        pub const Span = struct { at: usize, rows: usize };
    };
}

const flashnext_geom = @import("cuda_shape.zig");

/// Trailing pad rows in y and moe_f32 for reduce-scatter blocks: 1 at TP<=2 (byte-identical), world-1 at TP=4.
pub fn extraMoeRows(world: usize) usize {
    return if (world > 2) world - 1 else 1;
}

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The prompt scratch's buffers sized by use: head_local, native_part, hc_part.
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);

        const hc_sk = wt.hc_sk;
        const out_sk = wt.out_sk;
        const streams = wt.streams;
        const att_rows = @import("cuda_batch_state.zig").NS(S).att_rows;

        /// head_local's rows on one GPU: the draft head's lanes times its ids.
        pub const head_rows_one: usize = 32;

        /// head_local rows, lane K-slice reduce, expert slots, widest shared expert, kept rows, EXL3 scratch, TP world.
        pub const Sizes = struct { head_rows: usize = head_rows_one, lane_reduce: bool = true, slots: usize = wt.slots, shared: usize = wt.moe_w, keep_rows: usize = 0, exl3: bool = false, exl3_prompt: bool = false, tp: usize = 1 };

        pub const extraMoeRows = @import("cuda_scratch_sizes.zig").extraMoeRows;

        /// True when EXL3 is loaded and every EXL3 layer satisfies exl3_prompt.eligible (so n >= 64 needs no split-K z buffer).
        pub fn allExl3Prompt(has_exl3: bool, layers: anytype) bool {
            if (!has_exl3) return false;
            const prompt = cuda.exl3_experts.prompt;
            for (layers) |lw| if (lw.native_experts) |native| if (native.exl3) |el| if (!prompt.eligible(el.layer)) return false;
            return true;
        }

        /// Device bytes of fused EXL3 routed-expert scratch for `cap` rows and `slot_n` slots.
        pub fn exl3Bytes(cap: usize, slot_n: usize, prompt_ok: bool) usize {
            const shape: cuda.exl3_experts.Layer = .{
                .gate = 0,
                .up = 0,
                .down = 0,
                .gate_k2 = 0,
                .up_k2 = 0,
                .down_k2 = 0,
                .suh_g = 0,
                .suh_u = 0,
                .svh_g = 0,
                .svh_u = 0,
                .suh_d = 0,
                .svh_d = 0,
                .experts = wt.experts_n,
                .dims = wt.dims,
                .width = wt.moe_w,
                .codebook = .mul1,
                .uniform_k2 = 8,
                .uniform_k2_gu = 8,
                .uniform_k2_d = 8,
            };
            if (prompt_ok and cap >= 64) {
                const pb = cuda.exl3_experts.prompt.bytes(shape, cap, slot_n) catch unreachable;
                const fb = cuda.exl3_experts.fusedBytes(shape, @min(cap, 63), slot_n) catch unreachable;
                return @max(pb, fb);
            }
            return cuda.exl3_experts.fusedBytes(shape, cap, slot_n) catch unreachable;
        }

        /// moe_act's bytes for `cap` rows of `slot_n` slots: their bf16 pairs, and never under one TFQ5 grouped row.
        pub fn moeActBytes(cap: usize, slot_n: usize) usize {
            return @max(cap * slot_n * wt.moe_w * 2, (slot_n - 1) * cuda.tfq5_prompt.pairFloats(wt.moe_w) * 4);
        }

        /// Trimmed moe_act bytes when every EXL3 layer routes n >= 64 through exl3_prompt.
        pub fn moeActBytesFor(cap: usize, slot_n: usize, prompt_ok: bool) usize {
            return moeActBytes(if (prompt_ok) @min(cap, 64) else cap, slot_n);
        }

        /// hc_part's rows of (low + 4) floats: hc_sk slices of each kept row.
        pub fn hcPartRows(cap: usize, keep_rows: usize) usize {
            return @max(@max(cap, hc_sk * keep_rows), @max(hc_sk * @min(cap, 63), @as(usize, 8) * @min(cap, 255)));
        }

        /// hc_part's bytes: a kept read-out writes hc_sk slices of each row.
        pub fn hcPartBytes(cap: usize, keep_rows: usize) usize {
            return hcPartRows(cap, keep_rows) * (wt.low + 4) * 4;
        }

        /// Engine.reserve keeps a scratch of `cap` rows and `hc_part_bytes`: the rows fit, and a trainer's kept rows.
        pub fn fits(cap: usize, hc_part_bytes: usize, rows: usize, keep_rows: usize) bool {
            return cap >= rows and hc_part_bytes >= hcPartBytes(cap, keep_rows);
        }

        /// part's rows of dims: an out projection's slices, or the head's lane.
        pub fn partRows(cap: usize) usize {
            return @max(@max(2 * cap, out_sk * @min(cap, 63)), headRows(cap));
        }

        /// The head's fc_h lane: streams * rows fp32 plus the zero slice.
        fn headRows(cap: usize) usize {
            return 2 * streams * @min(cap, mtp.piece_rows);
        }

        /// The block scores' row stride for a cache of `cap` tokens.
        pub fn scoreStride(cap: usize) usize {
            return ((cap + wt.index_ratio - 1) / wt.index_ratio + 15) / 16 * 16;
        }

        /// Bytes of block scores a pass over a cache of `cap` tokens needs for chunks of up to `rows` rows.
        pub fn scoreBytes(cap: usize, rows: usize) usize {
            return @min(rows, att_rows) * scoreStride(cap) * 4;
        }

        test {
            _ = @import("cuda_scratch_sizes_test.zig").NS(S);
        }
    };
}

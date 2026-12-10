const flashnext_geom = @import("cuda_shape.zig");

/// Trailing pad rows in y and moe_f32 for reduce-scatter blocks: 1 at TP<=2 (byte-identical), world-1 at TP=4.
pub fn extraMoeRows(world: usize) usize {
    return if (world > 2) world - 1 else 1;
}

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The prompt scratch's buffers sized by use: head_local, native_part, hc_part.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);

        const hc_sk = wt.hc_sk;
        const out_sk = wt.out_sk;
        const streams = wt.streams;
        const att_rows = @import("cuda_batch_state.zig").NS(S).att_rows;
        const attn_lanes = @import("cuda_batch_state.zig").NS(S).attn_lanes;
        const lanes_bytes = @import("cuda_batch_state.zig").NS(S).lanes_bytes;

        /// Device-staged multi-lane descriptor table sizes (GDN, PLE, taps).
        pub const gdn_lane_bytes: usize = 72;
        pub const gdn_lanes_bytes: usize = wt.linear_n * attn_lanes * gdn_lane_bytes;
        pub const ple_lane_bytes: usize = 16;
        pub const ple_lanes_bytes: usize = attn_lanes * ple_lane_bytes;
        pub const tap_lanes_bytes: usize = attn_lanes * ple_lane_bytes;

        /// Byte offsets of staged ids, pos, emb, xs, lanes, gdn/ple/tap lane tables in pinned host staging.
        pub fn hostAt(cap: usize) [9]usize {
            const pos = std.mem.alignForward(usize, cap * 4, 16);
            const emb = pos + (cap + 1) * 16;
            const xs = emb + cap * wt.dims * 2;
            const tab = std.mem.alignForward(usize, xs + cap * (wt.dims / 32) * 4, 16);
            const gdn_tab = std.mem.alignForward(usize, tab + lanes_bytes, 16);
            const ple_tab = std.mem.alignForward(usize, gdn_tab + gdn_lanes_bytes, 16);
            const tap_tab = std.mem.alignForward(usize, ple_tab + ple_lanes_bytes, 16);
            return .{ 0, pos, emb, xs, tab, gdn_tab, ple_tab, tap_tab, tap_tab + tap_lanes_bytes };
        }

        /// head_local's rows on one GPU: the draft head's lanes times its ids.
        pub const head_rows_one: usize = 32;

        /// head_local rows, lane K-slice reduce, expert slots, widest shared expert, kept rows, EXL3 scratch, TP world.
        pub const Sizes = struct { head_rows: usize = head_rows_one, lane_reduce: bool = true, slots: usize = wt.slots, shared: usize = wt.moe_w, tail: usize = 0, keep_rows: usize = 0, exl3: bool = false, exl3_prompt: bool = false, tp: usize = 1 };

        pub const extraMoeRows = @import("cuda_scratch_sizes.zig").extraMoeRows;

        /// True when every layer has EXL3 experts eligible for exl3_prompt (n >= 64 skips split-K and moe_act).
        pub fn allExl3Prompt(has_exl3: bool, layers: anytype) bool {
            if (!has_exl3 or layers.len == 0) return false;
            const prompt = cuda.exl3_experts.prompt;
            for (layers) |lw| {
                const native = lw.native_experts orelse return false;
                const el = native.exl3 orelse return false;
                if (!prompt.eligible(el.layer)) return false;
            }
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

        /// Bytes `Scratch.alloc(cap)` takes on the device.
        pub fn scratchBytes(cap: usize, z: Sizes) usize {
            const gdn = @import("cuda_gdn.zig").NS(S);
            const state = @import("cuda_batch_state.zig").NS(S);
            const pairs = cap * z.slots;
            const nblk = (pairs + cuda.grouped.small - 1) / cuda.grouped.small;
            const items = cuda.tfq3_groups.planItems(pairs, wt.experts_n);
            var n: usize = 0;
            n += cap * 4 + (cap + 1) * 16;
            n += cap * streams * 4 + cap * wt.wide * 2 * 2 + cap * state.pss_n * 4 + cap * (wt.low + 4) * 2 + hcPartBytes(cap, z.keep_rows);
            n += cap * wt.wide * 2 + (if (z.lane_reduce) 8 * cap * wt.dims * 4 else 0);
            n += cap * wt.low * 2 + cap * (wt.low / 32) * 4 + cap * streams * 2 + cap * wt.dims * 2 + cap * (wt.dims / 32) * 4;
            n += cap * state.proj_row * 2 + partRows(cap) * wt.dims * 4 + cap * gdn.value_dim * (2 + 4 + 4) + cap * (gdn.value_dim / 32) * 4;
            n += cap * (2 * gdn.nk * gdn.dk + 2 * gdn.nv) * 4;
            n += cap * wt.q_heads * wt.head_dim * 2 + cap * wt.index_heads * wt.index_dim * wt.qsa_query_bytes;
            n += att_rows * wt.nch * wt.q_heads * (wt.head_dim + 2) * 4 + cap * wt.out_k * 2 * 2 + cap * (wt.out_k / 32) * 4;
            n += state.fused_rows * (wt.index_idw + 2) * 4 + lanes_bytes + gdn_lanes_bytes + ple_lanes_bytes + tap_lanes_bytes;
            n += cap * (wt.experts_n + 1) * 4 + pairs * 4 * 2 + pairs * 4 + items * 3 * 4 + 8 + pairs * 4 + nblk * (wt.experts_n + 1) * 4 + pairs * 4;
            n += cap * z.shared * 6 + cap * wt.dims * 4;
            n += moeActBytesFor(cap, z.slots, z.exl3_prompt) + (if (z.exl3) exl3Bytes(cap, z.slots, z.exl3_prompt) else 0) + (pairs + @This().extraMoeRows(z.tp) * z.slots) * wt.dims * 4 + cap * wt.dims * 2;
            n += cap * wt.dims * 2 + cap * (wt.dims / 32) * 4 + cap * wt.wide * 2 + cap * wt.dims * 2 + 4 * cap * wt.dims * 4;
            n += cap * wt.wide * 2 * 2 + cap * streams * 4 + wt.vocab * 2 + z.head_rows * wt.vocab + wt.half * 4 + 4096;
            n += (cap + @This().extraMoeRows(z.tp)) * wt.dims * 4 + cap * state.pocket_stride * 4;
            n += cap * wt.out_k * 4 + cap * wt.dims * 6;
            n += cap * z.tail * 2;
            return n;
        }

        test {
            _ = @import("cuda_scratch_sizes_test.zig").NS(S);
        }
    };
}

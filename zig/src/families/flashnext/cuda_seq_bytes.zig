const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! One stream's device bytes at a rank's heads.
        const std = @import("std");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const pages = @import("cuda_pages.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        const linear_n = wt.linear_n;
        const attn_n = wt.attn_n;
        const index_dim = wt.index_dim;
        const max_tokens = wt.window;
        const page_run_alignment = 256;

        /// One DeltaNet layer's conv window: the last taps - 1 rows of the heads' conv channels, bf16.
        pub fn convBytes(h: Heads) usize {
            return (gdn.taps - 1) * h.convDim() * 2;
        }

        /// One DeltaNet layer's recurrent state: a dk x dv fp32 matrix for each of the heads' value heads.
        pub fn stateBytes(h: Heads) usize {
            return h.nv * gdn.dk * gdn.dv * 4;
        }

        /// All live DeltaNet recurrence matrices on one stream, including optional loop-overlay slots.
        pub fn gdnStateBytes(h: Heads, extra_linear_slots: usize) usize {
            return (linear_n + extra_linear_slots) * stateBytes(h);
        }

        /// All live DeltaNet conv histories on one stream, including optional loop-overlay slots.
        pub fn gdnConvBytes(h: Heads, extra_linear_slots: usize) usize {
            return (linear_n + extra_linear_slots) * convBytes(h);
        }

        /// Logical fixed-state bytes in each additional DeltaNet loop slot.
        pub fn gdnLinearSlotBytes(h: Heads, slots: usize) usize {
            return slots * (convBytes(h) + stateBytes(h));
        }

        /// One stream's PLE tail, independent of prompt length.
        pub fn pleTailBytes() usize {
            return wt.ple_tail_n * wt.wide * 2;
        }

        /// Fixed target-model state on one stream: DeltaNet matrices and conv histories plus the PLE tail.
        pub fn fixedTargetStateBytes(h: Heads, extra_linear_slots: usize) usize {
            return gdnStateBytes(h, extra_linear_slots) + gdnConvBytes(h, extra_linear_slots) + pleTailBytes();
        }

        /// One stream's fixed target state as laid out in a paged run; each region is aligned independently.
        pub fn fixedTargetStatePageRunBytes(h: Heads) usize {
            const conv = std.mem.alignForward(usize, convBytes(h), page_run_alignment);
            const state = std.mem.alignForward(usize, stateBytes(h), page_run_alignment);
            const tail = std.mem.alignForward(usize, pleTailBytes(), page_run_alignment);
            return linear_n * (conv + state) + tail;
        }

        /// One attention layer's keys (or values) for `cap` positions of the heads' KV heads.
        pub fn kvBytes(cap: usize, h: Heads) usize {
            return cap * h.kvRow();
        }

        /// One loop-adapter attention slot's keys, values, indexer keys and pooled blocks.
        pub fn attentionSlotBytes(cap: usize, h: Heads) usize {
            return 2 * kvBytes(cap, h) + indexBytes(cap) + pooledBytes(cap);
        }

        /// One attention layer's indexer keys for `cap` positions: whole on every rank.
        pub fn indexBytes(cap: usize) usize {
            return cap * index_dim * 2;
        }

        /// One attention layer's pooled indexer keys for a cache of `cap` tokens: a bf16 row of 128 a block of 4.
        pub fn pooledBytes(cap: usize) usize {
            return (cap + wt.index_ratio - 1) / wt.index_ratio * index_dim * 2;
        }

        /// Every attention layer's contiguous caches for `cap` positions: keys, values, indexer keys and pooled blocks.
        fn attnBytes(cap: usize, h: Heads) usize {
            return attn_n * attentionSlotBytes(cap, h);
        }

        /// Device bytes `Engine.newSeq(cap)` allocates.
        pub fn seqBytes(cap: usize, h: Heads) usize {
            return fixedTargetStateBytes(h, 0) + attnBytes(cap, h);
        }

        /// Contiguous storage or the page diagnostic's rounded arena and table, with every live allocation priced.
        pub fn seqBytesPaged(cap: usize, tokens: usize, h: Heads) !usize {
            if (cap == 0 or cap > max_tokens) return error.BadFlashNextPageTest;
            if (tokens == 0) return seqBytes(cap, h);
            // the pages hold the whole layer's KV rows (cuda_pages.zig): a rank's half heads take none
            if (!h.eql(.full)) return error.FlashNextPagesUnsupported;
            const p = try pages.checkedLayout(cap, tokens);
            return std.math.add(usize, fixedTargetStateBytes(h, 0), p.total) catch error.BadFlashNextPageTest;
        }

        test "a sequence's device bytes grow by the twelve attention layers' keys, values, indexer keys and pooled blocks" {
            for ([_]Heads{ .full, .half }) |h| {
                const per_token = attn_n * (2 * h.kv * wt.head_dim * 2 + index_dim * 2);
                try std.testing.expectEqual(per_token, seqBytes(6, h) - seqBytes(5, h));
                try std.testing.expectEqual(per_token + attn_n * index_dim * 2, seqBytes(5, h) - seqBytes(4, h));
                try std.testing.expect(seqBytes(max_tokens, h) > max_tokens * per_token);
            }
        }

        test "fixed target state accounts for matrices, conv histories, PLE tail and loop slots" {
            const h = Heads.full;
            const base_matrices = gdnStateBytes(h, 0);
            const base_conv = gdnConvBytes(h, 0);
            const tail = pleTailBytes();
            try std.testing.expectEqual(linear_n * stateBytes(h), base_matrices);
            try std.testing.expectEqual(linear_n * convBytes(h), base_conv);
            try std.testing.expectEqual(wt.ple_tail_n * wt.wide * 2, tail);
            try std.testing.expectEqual(base_matrices + base_conv + tail, fixedTargetStateBytes(h, 0));
            try std.testing.expectEqual(stateBytes(h) + convBytes(h), fixedTargetStateBytes(h, 1) - fixedTargetStateBytes(h, 0));
            try std.testing.expectEqual(gdnLinearSlotBytes(h, 1), fixedTargetStateBytes(h, 1) - fixedTargetStateBytes(h, 0));
            if (flashnext_geom.isQwen4Moe(S)) {
                try std.testing.expectEqual(@as(usize, 62_914_560), base_matrices);
                try std.testing.expectEqual(@as(usize, 2_097_152), stateBytes(h));
            }
        }

        test "a stream at 65,536 tokens: 1.84 GiB with the whole layer, 1.04 GiB with a rank's half of the heads" {
            const cap = 65536;
            // 36 DeltaNet layers: 3 conv rows of 10,240 or 5,120 bf16 channels, 48 or 24 fp32 states of 128 x 128
            const full_linear: usize = 36 * (3 * 10240 * 2 + 48 * 128 * 128 * 4);
            const half_linear: usize = 36 * (3 * 5120 * 2 + 24 * 128 * 128 * 4);
            // 12 attention layers: 2 or 1 KV heads of 256 bf16 keys and values
            const full_attn: usize = 12 * (cap * (2 * 2 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
            const half_attn: usize = 12 * (cap * (2 * 1 * 256 * 2 + 128 * 2) + cap / 4 * 128 * 2);
            const tail: usize = 9 * 4 * 2560 * 2;
            try std.testing.expectEqual(full_linear + full_attn + tail, seqBytes(cap, .full));
            try std.testing.expectEqual(half_linear + half_attn + tail, seqBytes(cap, .half));
            try std.testing.expectEqual(@as(usize, 1_977_913_344), seqBytes(cap, .full));
            try std.testing.expectEqual(@as(usize, 1_114_877_952), seqBytes(cap, .half));
            try std.testing.expectEqual(@as(usize, 30720), convBytes(.half));
            try std.testing.expectEqual(@as(usize, 1_572_864), stateBytes(.half));
            try std.testing.expectEqual(@as(usize, cap * 512), kvBytes(cap, .half));
        }

        test "the page diagnostic prices the whole layer's pages and refuses a rank's half of the heads" {
            try std.testing.expectEqual(seqBytes(64, .half), try seqBytesPaged(64, 0, .half));
            try std.testing.expectError(error.FlashNextPagesUnsupported, seqBytesPaged(64, 16, .half));
            try std.testing.expect(try seqBytesPaged(64, 16, .full) > 0);
            try std.testing.expectError(error.BadFlashNextPageTest, seqBytesPaged(0, 0, .half));
        }
    };
}

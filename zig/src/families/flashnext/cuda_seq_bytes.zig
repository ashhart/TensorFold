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

        /// One DeltaNet layer's conv window: the last taps - 1 rows of the heads' conv channels, bf16.
        pub fn convBytes(h: Heads) usize {
            return (gdn.taps - 1) * h.convDim() * 2;
        }

        /// One DeltaNet layer's recurrent state: a dk x dv fp32 matrix for each of the heads' value heads.
        pub fn stateBytes(h: Heads) usize {
            return h.nv * gdn.dk * gdn.dv * 4;
        }

        /// One attention layer's keys (or values) for `cap` positions of the heads' KV heads.
        pub fn kvBytes(cap: usize, h: Heads) usize {
            return cap * h.kvRow();
        }

        /// One attention layer's indexer keys for `cap` positions: whole on every rank.
        pub fn indexBytes(cap: usize) usize {
            return cap * index_dim * 2;
        }

        /// One attention layer's pooled indexer keys for `cap` tokens, with the model-qualified QSA row width.
        pub fn pooledBytes(cap: usize) usize {
            return (cap + wt.index_ratio - 1) / wt.index_ratio * wt.qsa_pooled_row_bytes;
        }

        /// Every attention layer's contiguous caches for `cap` positions: keys, values, indexer keys and pooled blocks.
        fn attnBytes(cap: usize, h: Heads) usize {
            return attn_n * (2 * kvBytes(cap, h) + indexBytes(cap) + pooledBytes(cap));
        }

        /// Device bytes `Engine.newSeq(cap)` allocates.
        pub fn seqBytes(cap: usize, h: Heads) usize {
            const linear = linear_n * (convBytes(h) + stateBytes(h));
            return linear + attnBytes(cap, h) + wt.ple_tail_n * wt.wide * 2;
        }

        /// Contiguous storage or the page diagnostic's rounded arena and table, with every live allocation priced.
        pub fn seqBytesPaged(cap: usize, tokens: usize, h: Heads) !usize {
            if (cap == 0 or cap > max_tokens) return error.BadFlashNextPageTest;
            if (tokens == 0) return seqBytes(cap, h);
            // the pages hold the whole layer's KV rows (cuda_pages.zig): a rank's half heads take none
            if (!h.eql(.full)) return error.FlashNextPagesUnsupported;
            const p = try pages.checkedLayout(cap, tokens);
            return std.math.add(usize, seqBytes(cap, h) - attnBytes(cap, h), p.total) catch error.BadFlashNextPageTest;
        }

        test "a sequence's device bytes grow by the shape's attention keys, values, indexer keys and pooled blocks" {
            for ([_]Heads{ .full, .half }) |h| {
                const per_token = attn_n * (2 * h.kv * wt.head_dim * 2 + index_dim * 2);
                try std.testing.expectEqual(per_token, seqBytes(6, h) - seqBytes(5, h));
                try std.testing.expectEqual(per_token + attn_n * wt.qsa_pooled_row_bytes, seqBytes(5, h) - seqBytes(4, h));
                try std.testing.expect(seqBytes(max_tokens, h) > max_tokens * per_token);
            }
        }

        test "Qwen4 target and MTP QSA cache accounting derives bytes from the selected descriptor" {
            if (!flashnext_geom.isQwen4Moe(S)) return error.SkipZigTest;
            const source_tokens = wt.index_ratio;
            const kv_and_raw_per_token = 2 * Heads.full.kvRow() + index_dim * 2;
            const bf16_pooled_row = index_dim * @as(usize, 2);
            const fp8_pooled_row = wt.qsa_pooled_row_bytes;

            try std.testing.expectEqual(@as(usize, 2048), 2 * Heads.full.kvRow());
            try std.testing.expectEqual(@as(usize, 256), index_dim * 2);
            try std.testing.expectEqual(@as(usize, 256), bf16_pooled_row);
            try std.testing.expectEqual(wt.index_dim * wt.qsa_pooled_bytes, fp8_pooled_row);
            try std.testing.expectEqual(@as(usize, 2368), kv_and_raw_per_token + bf16_pooled_row / source_tokens);
            try std.testing.expectEqual(if (wt.qsa_fp8) @as(usize, 2336) else 2368, kv_and_raw_per_token + fp8_pooled_row / source_tokens);
            try std.testing.expectEqual(if (wt.qsa_fp8) @as(usize, 128) else 0, bf16_pooled_row - fp8_pooled_row);
        }

        test "a stream at 65,536 tokens: shape-qualified bytes with the whole layer and a rank's half of the heads" {
            const cap = 65536;
            const full_linear = linear_n * (convBytes(.full) + stateBytes(.full));
            const half_linear = linear_n * (convBytes(.half) + stateBytes(.half));
            const pooled_rows = cap / wt.index_ratio;
            const full_bf16_attn = attn_n * (cap * (2 * Heads.full.kvRow() + index_dim * 2) + pooled_rows * index_dim * 2);
            const half_bf16_attn = attn_n * (cap * (2 * Heads.half.kvRow() + index_dim * 2) + pooled_rows * index_dim * 2);
            const tail = wt.ple_tail_n * wt.wide * 2;
            const qsa_saving = if (wt.qsa_fp8) attn_n * (cap / wt.index_ratio) * index_dim else 0;
            try std.testing.expectEqual(full_linear + full_bf16_attn + tail - qsa_saving, seqBytes(cap, .full));
            try std.testing.expectEqual(half_linear + half_bf16_attn + tail - qsa_saving, seqBytes(cap, .half));
            if (flashnext_geom.isQwen4Moe(S)) {
                try std.testing.expectEqual(if (wt.qsa_fp8) @as(usize, 1_595_457_536) else 1_616_429_056, seqBytes(cap, .full));
                try std.testing.expectEqual(if (wt.qsa_fp8) @as(usize, 892_174_336) else 913_145_856, seqBytes(cap, .half));
            } else {
                // Fixed BF16 regression goldens for the existing Flash Next shape.
                try std.testing.expectEqual(@as(usize, 1_977_913_344), seqBytes(cap, .full));
                try std.testing.expectEqual(@as(usize, 1_114_877_952), seqBytes(cap, .half));
            }
            try std.testing.expectEqual((gdn.taps - 1) * Heads.half.convDim() * 2, convBytes(.half));
            try std.testing.expectEqual(Heads.half.nv * gdn.dk * gdn.dv * 4, stateBytes(.half));
            try std.testing.expectEqual(cap * Heads.half.kvRow(), kvBytes(cap, .half));
        }

        test "the page diagnostic prices the whole layer's pages and refuses a rank's half of the heads" {
            try std.testing.expectEqual(seqBytes(64, .half), try seqBytesPaged(64, 0, .half));
            try std.testing.expectError(error.FlashNextPagesUnsupported, seqBytesPaged(64, 16, .half));
            try std.testing.expect(try seqBytesPaged(64, 16, .full) > 0);
            try std.testing.expectError(error.BadFlashNextPageTest, seqBytesPaged(0, 0, .half));
        }
    };
}

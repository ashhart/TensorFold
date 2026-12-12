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

        /// One attention layer's pooled indexer keys for a cache of `cap` tokens: a bf16 row of 128 a block of 4.
        pub fn pooledBytes(cap: usize) usize {
            return (cap + wt.index_ratio - 1) / wt.index_ratio * index_dim * 2;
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

        test "a sequence's device bytes grow by each attention layer's keys, values, indexer keys and pooled blocks" {
            for ([_]Heads{ .full, .half }) |h| {
                const per_token = attn_n * (2 * h.kv * wt.head_dim * 2 + index_dim * 2);
                try std.testing.expectEqual(per_token, seqBytes(6, h) - seqBytes(5, h));
                try std.testing.expectEqual(per_token + attn_n * index_dim * 2, seqBytes(5, h) - seqBytes(4, h));
                try std.testing.expect(seqBytes(max_tokens, h) > max_tokens * per_token);
            }
        }

        test "a stream at 65,536 tokens prices the whole layer and a rank's half of the heads" {
            const cap = 65536;
            // The 40-layer model has 32 DeltaNet value heads, and the 48-layer model has 48.
            const qwen4 = flashnext_geom.isQwen4Moe(S);
            try std.testing.expectEqual(@as(usize, if (qwen4) 1_616_429_056 else 1_977_913_344), seqBytes(cap, .full));
            try std.testing.expectEqual(@as(usize, if (qwen4) 913_145_856 else 1_114_877_952), seqBytes(cap, .half));
            try std.testing.expectEqual(@as(usize, if (qwen4) 24_576 else 30_720), convBytes(.half));
            try std.testing.expectEqual(@as(usize, if (qwen4) 1_048_576 else 1_572_864), stateBytes(.half));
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

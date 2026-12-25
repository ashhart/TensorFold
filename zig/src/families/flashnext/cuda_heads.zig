const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A layer's head geometry: DeltaNet key/value heads, attention heads, widths.

        const std = @import("std");
        const gdn = @import("cuda_gdn.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);

        pub const Heads = struct {
            nk: u32,
            nv: u32,
            q: u32,
            kv: u32,

            /// The checkpoint's whole layer: what one rank holds today, and the MTP head always.
            pub const full: Heads = .{ .nk = @intCast(S.nk), .nv = @intCast(S.nv), .q = @intCast(S.q_heads), .kv = @intCast(S.kv_heads) };
            /// One rank's half under the head split: every head count halved.
            pub const half: Heads = .{ .nk = @intCast(S.nk / 2), .nv = @intCast(S.nv / 2), .q = @intCast(S.q_heads / 2), .kv = @intCast(S.kv_heads / 2) };
            /// One rank's quarter under the TP=4 head split (KV heads replicate per rank pair when kv_heads == 2).
            pub const quarter: Heads = .{ .nk = @intCast(S.nk / 4), .nv = @intCast(S.nv / 4), .q = @intCast(S.q_heads / 4), .kv = @intCast(@max(1, S.kv_heads / 4)) };

            pub fn eql(a: Heads, b: Heads) bool {
                return a.nk == b.nk and a.nv == b.nv and a.q == b.q and a.kv == b.kv;
            }

            /// The DeltaNet conv channels: q and k of every key head, v of every value head.
            pub fn convDim(h: Heads) usize {
                return 2 * h.nk * gdn.dk + h.nv * gdn.dv;
            }

            /// A DeltaNet projection row: the conv channels, then z, b and a.
            pub fn projWidth(h: Heads) usize {
                return h.convDim() + h.nv * gdn.dv + 2 * h.nv;
            }

            /// A DeltaNet output row, the out projection's input (an attention row's q * head_dim is the same width).
            pub fn valueDim(h: Heads) usize {
                return h.nv * gdn.dv;
            }

            /// An attention projection row: q and gate, k and v of each KV head, the indexer.
            pub fn projN(h: Heads) usize {
                return (2 * h.q + 2 * h.kv) * wt.head_dim + wt.index_heads * wt.index_dim + wt.index_dim;
            }

            /// Bytes of one position's keys (or values) in the bf16 attention cache.
            pub fn kvRow(h: Heads) usize {
                return h.kv * wt.head_dim * 2;
            }

            /// What each of `world` ranks computes of a layer the head split cuts.
            pub fn split(world: usize) error{UnevenHeadSplit}!Heads {
                return switch (world) {
                    1 => .full,
                    2 => if (S.nk % 2 == 0 and S.nv % 2 == 0 and S.q_heads % 2 == 0 and S.kv_heads % 2 == 0)
                        .half
                    else
                        error.UnevenHeadSplit,
                    4 => if (S.nk % 4 == 0 and S.nv % 4 == 0 and S.q_heads % 4 == 0 and (S.kv_heads % 4 == 0 or S.kv_heads == 2))
                        .quarter
                    else
                        error.UnevenHeadSplit,
                    else => error.UnevenHeadSplit,
                };
            }
        };

        comptime {
            const f = Heads.full;
            std.debug.assert(f.nk == gdn.nk and f.nv == gdn.nv and f.q == wt.q_heads and f.kv == wt.kv_heads);
            std.debug.assert(f.convDim() == gdn.conv_dim and f.projWidth() == gdn.proj_width and f.valueDim() == gdn.value_dim);
            std.debug.assert(f.projN() == wt.proj_n and f.kvRow() == wt.kv_heads * wt.head_dim * 2);
            for ([_]Heads{ f, Heads.half, Heads.quarter }) |h| std.debug.assert(h.q * wt.head_dim == h.valueDim() and h.nv * S.nk == h.nk * S.nv and h.q % h.kv == 0);
        }

        test "the full heads' widths are the checkpoint constants they replace" {
            const f = Heads.full;
            try std.testing.expectEqual(gdn.conv_dim, f.convDim());
            try std.testing.expectEqual(gdn.proj_width, f.projWidth());
            try std.testing.expectEqual(gdn.value_dim, f.valueDim());
            try std.testing.expectEqual(wt.proj_n, f.projN());
            try std.testing.expectEqual(wt.out_k, f.q * wt.head_dim);
            try std.testing.expectEqual(@as(usize, wt.kv_heads * wt.head_dim * 2), f.kvRow());
            if (S.kv_heads == 2) try std.testing.expectEqual(@as(usize, 1024), f.kvRow());
        }

        /// Whether S has Flash Next's heads and widths, KV heads aside: what the literal half widths assume.
        fn flashNextHeads() bool {
            const f = flashnext_geom.flashnext;
            return S.nk == f.nk and S.nv == f.nv and S.dk == f.dk and S.dv == f.dv and S.q_heads == f.q_heads and
                S.head_dim == f.head_dim and S.index_heads == f.index_heads and S.index_dim == f.index_dim;
        }

        test "half the heads: 5,120 conv channels, 8,240-wide DeltaNet rows, 3,072 values, 7,296-wide attention rows" {
            if (comptime !flashNextHeads()) return error.SkipZigTest;
            const h = Heads.half;
            try std.testing.expectEqual(@as(usize, 5120), h.convDim());
            try std.testing.expectEqual(@as(usize, 8240), h.projWidth());
            try std.testing.expectEqual(@as(usize, 3072), h.valueDim());
            if (S.kv_heads == 2) {
                try std.testing.expectEqual(@as(usize, 7296), h.projN());
                try std.testing.expectEqual(@as(usize, 512), h.kvRow());
            } else {
                try std.testing.expectEqual(@as(usize, h.kv * wt.head_dim * 2), h.kvRow());
            }
            try std.testing.expectEqual(h.q / h.kv, Heads.full.q / Heads.full.kv);
        }

        test "half the heads at any shape: each width halves its head counts; qwen4_moe's 4,096, 6,176, 2,048, 5,248" {
            const h = Heads.half;
            const nk = S.nk / 2;
            const nv = S.nv / 2;
            try std.testing.expectEqual(nk * S.dk * 2 + nv * S.dv, h.convDim());
            try std.testing.expectEqual(nk * S.dk * 2 + 2 * nv * S.dv + 2 * nv, h.projWidth());
            try std.testing.expectEqual(nv * S.dv, h.valueDim());
            const attn_n = (2 * (S.q_heads / 2) + 2 * (S.kv_heads / 2)) * S.head_dim + (S.index_heads + 1) * S.index_dim;
            try std.testing.expectEqual(attn_n, h.projN());
            try std.testing.expectEqual((S.kv_heads / 2) * S.head_dim * 2, h.kvRow());
            try std.testing.expectEqual(h.q / h.kv, Heads.full.q / Heads.full.kv);
            if (flashnext_geom.isQwen4Moe(S)) {
                try std.testing.expectEqual(@as(usize, 4096), h.convDim());
                try std.testing.expectEqual(@as(usize, 6176), h.projWidth());
                try std.testing.expectEqual(@as(usize, 2048), h.valueDim());
                try std.testing.expectEqual(@as(usize, 5248), h.projN());
                try std.testing.expectEqual(@as(usize, 512), h.kvRow());
            }
        }

        test "one rank holds the whole layer, each of two half of it, and no other world splits" {
            try std.testing.expect((try Heads.split(1)).eql(.full));
            try std.testing.expect((try Heads.split(2)).eql(.half));
            for ([_]usize{ 0, 3 }) |w| try std.testing.expectError(error.UnevenHeadSplit, Heads.split(w));
            const q4 = try Heads.split(4);
            try std.testing.expect(q4.eql(.quarter));
            try std.testing.expectEqual(@max(1, S.kv_heads / 4), q4.kv);
            try std.testing.expect(!Heads.half.eql(.full));
            try std.testing.expect(!Heads.quarter.eql(.half));
            try std.testing.expectEqual(@as(u32, 1), Heads.quarter.kv);
        }
    };
}

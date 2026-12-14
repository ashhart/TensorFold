const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A prompt pass's routed-expert exchange at --tp 2 or --tp 4: each rank sums its slots.
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const moe = @import("cuda_batch_moe.zig").NS(S);

        const dims = wt.dims;

        /// Rows past any decode round or verify window: `world` and `n` are what every rank's pass agrees on.
        pub fn rowSplit(world: usize, n: usize) bool {
            return (world == 2 or world == 4) and n > mtp.round_rows;
        }

        /// Rows of each rank's reduce-scatter block at TP=2 (kept for existing callers and tests).
        pub fn block(n: usize) usize {
            return blockFor(n, 2);
        }

        /// Uniform reduce-scatter / all-gather block rows per rank across `world` ranks.
        pub fn blockFor(n: usize, world: usize) usize {
            return (n + world - 1) / world;
        }

        /// Exact owned [lo, hi) rows summed by `rank` inside its uniform `blockFor(n, world)` slice.
        pub fn rankRange(n: usize, world: usize, rank: usize) [2]usize {
            const h = blockFor(n, world);
            const lo = @min(rank * h, n);
            const hi = @min(lo + h, n);
            return .{ lo, hi };
        }

        /// Rows of y the clear spans: a split pass's padded world blocks, else the pass's own.
        pub fn clearedRows(world: usize, n: usize) usize {
            return if (rowSplit(world, n)) world * blockFor(n, world) else n;
        }

        /// y's slots, a rank's values and the peers' +0, to their fp32 sum across `c.world` ranks.
        pub fn run(pass: anytype, c: anytype, n: usize) !void {
            const s = pass.s;
            const w = c.world;
            const h = blockFor(n, w);
            const own = rankRange(n, w, c.rank);
            try c.sumBlock(pass.stream, s.y, h * s.slots * dims);
            if (own[1] > own[0]) try moe.sumSlots(pass, own[0], own[1] - own[0]);
            try c.gatherF32(pass.stream, s.moe_f32 + c.rank * h * dims * 4, s.moe_f32, h * dims);
            pass.pending_f32 = true;
        }

        test {
            if (@import("builtin").os.tag != .windows) _ = @import("cuda_moe_exchange_test.zig").NS(S); // over a Unix socket pair
        }
    };
}

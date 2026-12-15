//! Multi-rank (TP=1/2/4) geometry validation, exact collective planning, and >262k BF16 KV groundwork.

const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const sizes = @import("cuda_scratch_sizes.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const rope_cfg = @import("cuda_config_rope.zig").NS(S);

        pub const max_world: usize = 4;
        pub const max_extended_multiplier: usize = 4;
        pub const max_extended_window: usize = S.window * max_extended_multiplier;

        pub const CollectiveMode = enum { none, two_rank_pair, multi_rank_ring };

        /// True for tensor-parallel worlds Flash Next CUDA serves: 1, 2 or 4 ranks.
        pub fn isSupportedWorld(world: usize) bool {
            return world == 1 or world == 2 or world == 4;
        }

        /// Validates world and rank before any control channel, weight load or device allocation.
        pub fn validateRank(world: usize, rank: usize) error{ FlashNextRanksOverTwo, BadRank }!void {
            if (!isSupportedWorld(world)) return error.FlashNextRanksOverTwo;
            if (rank >= world) return error.BadRank;
        }

        /// Whether every GDN and full-attention head count, hidden width and shared width divide evenly by `world`.
        pub fn canSplitHeads(world: usize) bool {
            if (!isSupportedWorld(world)) return false;
            if (world == 1) return true;
            return S.nk % world == 0 and
                S.nv % world == 0 and
                S.q_heads % world == 0 and
                S.kv_heads % world == 0 and
                S.dims % world == 0 and
                S.shared % world == 0;
        }

        /// Whether routed experts partition evenly across `world` ranks with zero rounding.
        pub fn canShardExperts(world: usize) bool {
            return isSupportedWorld(world) and S.experts > 0 and S.experts % world == 0;
        }

        /// Whether the BF16 vocabulary output head splits cleanly on 128-row boundaries across `world` ranks.
        pub fn canShardHead(world: usize) bool {
            if (!isSupportedWorld(world) or world == 1) return false;
            return S.vocab > 0 and S.vocab % (world * 128) == 0;
        }

        /// Exact per-rank placement and collective plan for one Flash Next CUDA rank.
        pub const RankPlan = struct {
            world: usize,
            rank: usize,
            experts_first: usize,
            experts_count: usize,
            heads: Heads,
            dense_split: bool,
            shard_head: bool,
            head_vocab_rows: usize,
            kv_heads_per_rank: u32,
            moe_pad_rows: usize,
            roce_default_on: bool,
            collective_mode: CollectiveMode,
        };

        /// Builds a validated per-rank plan; strictly refuses unsupported worlds, ranks, or invalid geometry.
        pub fn planRank(
            world: usize,
            rank: usize,
            dense_split_requested: bool,
            require_head_split: bool,
            shard_head_requested: bool,
        ) error{ FlashNextRanksOverTwo, BadRank, UnevenExpertSplit, UnevenHeadSplit, BadHeadSharding }!RankPlan {
            try validateRank(world, rank);
            if (!canShardExperts(world)) return error.UnevenExpertSplit;

            const split_possible = world > 1 and canSplitHeads(world);
            if (require_head_split and world > 1 and !split_possible) return error.UnevenHeadSplit;
            const dense_split = dense_split_requested and split_possible;
            const heads = if (dense_split) try Heads.split(world) else Heads.full;

            if (shard_head_requested and world > 1 and !canShardHead(world)) return error.BadHeadSharding;
            const shard_head = shard_head_requested and world > 1;

            const per_rank_experts = S.experts / world;
            const mode: CollectiveMode = switch (world) {
                1 => .none,
                2 => .two_rank_pair,
                4 => .multi_rank_ring,
                else => unreachable,
            };

            return .{
                .world = world,
                .rank = rank,
                .experts_first = rank * per_rank_experts,
                .experts_count = per_rank_experts,
                .heads = heads,
                .dense_split = dense_split,
                .shard_head = shard_head,
                .head_vocab_rows = if (shard_head) S.vocab / world else S.vocab,
                .kv_heads_per_rank = heads.kv,
                .moe_pad_rows = @import("cuda_scratch_sizes.zig").extraMoeRows(world), // shape-independent helper
                .roce_default_on = if (world > 1) cuda.roce.asked(world, null) else false,
                .collective_mode = mode,
            };
        }

        /// Exact per-rank BF16 attention KV + indexer + pooled cache bytes per token for `heads`.
        pub fn bf16KvBytesPerToken(heads: Heads) usize {
            const kv_row = heads.kvRow();
            const index_row = S.index_dim * 2;
            const per_layer = 2 * kv_row + index_row + index_row / S.index_ratio;
            return S.attn_n * per_layer;
        }

        /// Exact >262k BF16 KV & YaRN context plan for a Flash Next CUDA rank (no lossy KV quantization).
        pub const ContextPlan = struct {
            context_tokens: usize,
            yarn_factor: f64,
            yarn_mscale: f32,
            page_tokens: usize,
            pages_per_stream: usize,
            bf16_kv_bytes_per_token: usize,
            page_bytes: u64,
            stream_kv_bytes: u64,
            score_scratch_bytes: u64,
            fits_pg_i64: bool,

            /// Maximum full-context exact BF16 streams fitting in `free_vram_bytes` on one rank.
            pub fn streamsFitting(self: ContextPlan, free_vram_bytes: u64, state_bytes: u64) u32 {
                const per_stream = std.math.add(u64, self.stream_kv_bytes, state_bytes) catch return 0;
                if (per_stream == 0 or free_vram_bytes < self.score_scratch_bytes) return 0;
                const avail = free_vram_bytes - self.score_scratch_bytes;
                return @intCast(@min(avail / per_stream, std.math.maxInt(u32)));
            }
        };

        /// Validates native (<=262k) or YaRN-extended (>262k..1M) exact BF16 paged KV geometry.
        pub fn planContext(
            heads: Heads,
            context_tokens: usize,
            page_tokens: usize,
            yarn_factor: f64,
            chunk_rows: usize,
        ) error{ ContextOverWindow, UnsupportedYarnConfig, BadFlashNextKvPages }!ContextPlan {
            if (context_tokens == 0 or context_tokens > max_extended_window) return error.ContextOverWindow;
            if (!std.math.isFinite(yarn_factor) or yarn_factor < 1.0) return error.UnsupportedYarnConfig;
            if (context_tokens > S.window) {
                // Extended >262k contexts require explicit YaRN scaling covering the requested window.
                const needed_factor = @as(f64, @floatFromInt(context_tokens)) / @as(f64, @floatFromInt(S.window));
                if (yarn_factor < needed_factor) return error.ContextOverWindow;
            } else if (yarn_factor != 1.0) {
                return error.UnsupportedYarnConfig;
            }

            if (page_tokens == 0 or page_tokens > context_tokens or
                page_tokens > std.math.maxInt(c_int) or page_tokens % S.index_ratio != 0)
            {
                return error.BadFlashNextKvPages;
            }

            const yarn_mscale: f32 = if (yarn_factor > 1.0) blk: {
                const table = core.rope_yarn.yarn(rope_cfg.rope_theta, yarn_factor, S.window);
                if (!std.math.isFinite(table.scale) or table.scale <= 0.0) return error.UnsupportedYarnConfig;
                for (table.freq) |f| if (!std.math.isFinite(f) or f <= 0.0) return error.UnsupportedYarnConfig;
                break :blk table.scale;
            } else 1.0;

            const total_slots = std.math.add(usize, context_tokens, mtp.bufferRows()) catch return error.ContextOverWindow;
            const pages_per_stream = (total_slots + page_tokens - 1) / page_tokens;
            if (pages_per_stream > std.math.maxInt(c_int)) return error.BadFlashNextKvPages;

            const per_tok = bf16KvBytesPerToken(heads);
            const page_bytes = std.math.mul(u64, page_tokens, per_tok) catch return error.BadFlashNextKvPages;
            const stream_kv = std.math.mul(u64, pages_per_stream, page_bytes) catch return error.BadFlashNextKvPages;
            const fits_pg_i64 = (page_bytes / 2) <= std.math.maxInt(i64) and (stream_kv / 2) <= std.math.maxInt(i64);
            if (!fits_pg_i64) return error.BadFlashNextKvPages;

            const score_bytes: u64 = sizes.scoreBytes(context_tokens, @max(chunk_rows, 1));
            return .{
                .context_tokens = context_tokens,
                .yarn_factor = yarn_factor,
                .yarn_mscale = yarn_mscale,
                .page_tokens = page_tokens,
                .pages_per_stream = pages_per_stream,
                .bf16_kv_bytes_per_token = per_tok,
                .page_bytes = page_bytes,
                .stream_kv_bytes = stream_kv,
                .score_scratch_bytes = score_bytes,
                .fits_pg_i64 = fits_pg_i64,
            };
        }
    };
}

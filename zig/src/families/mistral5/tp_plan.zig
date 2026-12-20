//! Mistral 5 TP1/TP2 + EP2 sharding planner, EXL3 128-block slicer, and 2x R9700 VRAM budget checker.
const std = @import("std");
const config_mod = @import("config.zig");
const Allocator = std.mem.Allocator;

pub const max_ranks: usize = 2;

pub const ShardMode = enum {
    replicated,
    column_split,
    row_split,
};

pub const RankDims = struct {
    rank: usize,
    world: usize,
    gdp_heads: u32,
    gdp_head_start: u32,
    mqa_heads: u32,
    mqa_head_start: u32,
    dense_hidden: u32,
    shared_hidden: u32,
    vocab_shard: u32,
    vocab_start: u32,

    pub fn compute(cfg: *const config_mod.Config, rank: usize, world: usize) !RankDims {
        if (world == 0 or world > max_ranks or rank >= world) return error.InvalidTpTopology;
        const w: u32 = @intCast(world);
        if (cfg.gdp.n_qk_heads % w != 0 or cfg.gdp.n_v_heads % w != 0) return error.GdpHeadsNotDivisible;
        if (cfg.n_heads % w != 0) return error.MqaHeadsNotDivisible;
        if (cfg.hidden_dim % w != 0) return error.DenseHiddenNotDivisible;
        if (cfg.moe.expert_hidden_dim % w != 0) return error.SharedHiddenNotDivisible;
        if (cfg.vocab_size % w != 0) return error.VocabNotDivisible;

        const gdp_h = cfg.gdp.n_qk_heads / w;
        const mqa_h = cfg.n_heads / w;
        const dense_h = cfg.hidden_dim / w;
        const shared_h = cfg.moe.expert_hidden_dim / w;
        const v_sh = cfg.vocab_size / w;

        // Verify EXL3 128-element Walsh-Hadamard block alignment for every sharded dense projection.
        const gdp_q = gdp_h * cfg.gdp.qk_head_dim;
        const gdp_v = gdp_h * cfg.gdp.v_head_dim;
        const mqa_q = mqa_h * cfg.head_dim;
        if (world > 1) {
            if ((gdp_q % 128) != 0 or (gdp_v % 128) != 0 or (mqa_q % 128) != 0) return error.Exl3ShardMisaligned;
            if ((dense_h % 128) != 0 or (shared_h % 128) != 0 or (v_sh % 128) != 0) return error.Exl3ShardMisaligned;
        }

        const r: u32 = @intCast(rank);
        return .{
            .rank = rank,
            .world = world,
            .gdp_heads = gdp_h,
            .gdp_head_start = r * gdp_h,
            .mqa_heads = mqa_h,
            .mqa_head_start = r * mqa_h,
            .dense_hidden = dense_h,
            .shared_hidden = shared_h,
            .vocab_shard = v_sh,
            .vocab_start = r * v_sh,
        };
    }

    pub fn ownsExpert(self: RankDims, expert_id: usize) bool {
        return (expert_id % self.world) == self.rank;
    }

    pub fn localExpertIndex(self: RankDims, expert_id: usize) ?usize {
        if (!self.ownsExpert(expert_id)) return null;
        return expert_id / self.world;
    }

    pub fn localExpertCount(self: RankDims, total_experts: usize) usize {
        return (total_experts + self.world - 1 - self.rank) / self.world;
    }
};

/// Slices a 2D row-major matrix `[N, K]` (elem_bytes per element) for `column_split` (rows) or `row_split` (cols).
pub fn sliceMatrix2D(
    a: Allocator,
    src: []const u8,
    n_rows: usize,
    k_cols: usize,
    elem_bytes: usize,
    mode: ShardMode,
    rank: usize,
    world: usize,
) ![]u8 {
    const expected = n_rows * k_cols * elem_bytes;
    if (src.len != expected) return error.BadTensorByteLength;
    if (world == 1 or mode == .replicated) return try a.dupe(u8, src);

    switch (mode) {
        .column_split => {
            if (n_rows % world != 0) return error.ShardDimNotDivisible;
            const shard_rows = n_rows / world;
            const row_bytes = k_cols * elem_bytes;
            const start = rank * shard_rows * row_bytes;
            return try a.dupe(u8, src[start .. start + shard_rows * row_bytes]);
        },
        .row_split => {
            if (k_cols % world != 0) return error.ShardDimNotDivisible;
            const shard_cols = k_cols / world;
            const src_row_b = k_cols * elem_bytes;
            const dst_row_b = shard_cols * elem_bytes;
            const col_off = rank * dst_row_b;
            const out = try a.alloc(u8, n_rows * dst_row_b);
            for (0..n_rows) |r| {
                const s_off = r * src_row_b + col_off;
                @memcpy(out[r * dst_row_b .. (r + 1) * dst_row_b], src[s_off .. s_off + dst_row_b]);
            }
            return out;
        },
        .replicated => unreachable,
    }
}

/// Slices a 1D vector `[len]` (elem_bytes per element) across `world` ranks.
pub fn sliceVector1D(a: Allocator, src: []const u8, len: usize, elem_bytes: usize, rank: usize, world: usize) ![]u8 {
    if (src.len != len * elem_bytes) return error.BadTensorByteLength;
    if (world == 1) return try a.dupe(u8, src);
    if (len % world != 0) return error.ShardDimNotDivisible;
    const shard = len / world;
    const start = rank * shard * elem_bytes;
    return try a.dupe(u8, src[start .. start + shard * elem_bytes]);
}

/// Slices an EXL3 trellis tensor `[K/16, N/16, 8*K2]` (I16) preserving exact 128-wide Hadamard blocks.
pub fn sliceExl3Trellis(
    a: Allocator,
    src: []const u8,
    kt: usize,
    nt: usize,
    tile_bytes: usize,
    mode: ShardMode,
    rank: usize,
    world: usize,
) ![]u8 {
    if (src.len != kt * nt * tile_bytes) return error.BadExl3TrellisBytes;
    if (world == 1 or mode == .replicated) return try a.dupe(u8, src);

    switch (mode) {
        .row_split => {
            if (kt % (world * 8) != 0) return error.Exl3ShardMisaligned;
            const kt_sh = kt / world;
            const row_b = nt * tile_bytes;
            const start = rank * kt_sh * row_b;
            return try a.dupe(u8, src[start .. start + kt_sh * row_b]);
        },
        .column_split => {
            if (nt % (world * 8) != 0) return error.Exl3ShardMisaligned;
            const nt_sh = nt / world;
            const src_row_b = nt * tile_bytes;
            const dst_row_b = nt_sh * tile_bytes;
            const off = rank * dst_row_b;
            const out = try a.alloc(u8, kt * dst_row_b);
            for (0..kt) |k_idx| {
                const s_off = k_idx * src_row_b + off;
                @memcpy(out[k_idx * dst_row_b .. (k_idx + 1) * dst_row_b], src[s_off .. s_off + dst_row_b]);
            }
            return out;
        },
        .replicated => unreachable,
    }
}

pub const VramEstimate = struct {
    weights_per_rank_bytes: u64,
    kv_indexer_vram_bytes: u64,
    kv_hot_vram_bytes: u64,
    gdp_state_per_rank_bytes: u64,
    scratch_bytes: u64,

    pub fn totalPerRankBytes(self: VramEstimate) u64 {
        return self.weights_per_rank_bytes + self.kv_indexer_vram_bytes + self.kv_hot_vram_bytes + self.gdp_state_per_rank_bytes + self.scratch_bytes;
    }
};

/// Estimates per-rank VRAM for Mistral 5 on TP1/TP2 with optional NVMe KV offload.
pub fn estimateVramPerRank(
    cfg: *const config_mod.Config,
    world: usize,
    routed_bpw: f64,
    dense_bpw: f64,
    max_seq: usize,
    num_slots: usize,
    kv_nvme: bool,
    hot_blocks_per_layer: usize,
    block_tokens: usize,
    include_mtp: bool,
) VramEstimate {
    const w_f: f64 = @floatFromInt(world);
    const n_moe_total: f64 = @floatFromInt(cfg.countKind(.moe) + (if (include_mtp and cfg.mtp != null and cfg.mtp.?.is_moe) @as(usize, 1) else 0));
    const expert_params: f64 = n_moe_total * @as(f64, @floatFromInt(cfg.moe.num_experts)) *
        @as(f64, @floatFromInt(2 * @as(u64, cfg.moe.expert_hidden_dim) * cfg.moe.expert_latent_dim));
    const routed_per_rank = (expert_params * routed_bpw / 8.0) / w_f;

    const n_gdp: f64 = @floatFromInt(cfg.countKind(.gdp));
    const dim: f64 = @floatFromInt(cfg.dim);
    const q_dim: f64 = @floatFromInt(cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim);
    const k_dim: f64 = q_dim * @as(f64, @floatFromInt(cfg.gdp.num_householder));
    const v_dim: f64 = @floatFromInt(cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder);
    const o_dim: f64 = @floatFromInt(cfg.gdp.n_v_heads * cfg.gdp.v_head_dim);
    const gdp_params = n_gdp * dim * (q_dim + k_dim + v_dim + 2.0 * o_dim);

    const n_mqa: f64 = @floatFromInt(cfg.countKind(.sparse_mqa) + (if (include_mtp and cfg.mtp != null) @as(usize, 1) else 0));
    const mqa_q: f64 = @floatFromInt(cfg.n_heads * cfg.head_dim);
    const mqa_params = n_mqa * dim * (2.0 * mqa_q + 2.0 * @as(f64, @floatFromInt(cfg.head_dim)));

    const n_dense: f64 = @floatFromInt(cfg.countKind(.dense_ffn));
    const dense_ffn_params = n_dense * 2.0 * dim * @as(f64, @floatFromInt(cfg.hidden_dim));
    const shared_params = n_moe_total * 2.0 * dim * @as(f64, @floatFromInt(cfg.moe.expert_hidden_dim));
    const latent_params = n_moe_total * 2.0 * dim * @as(f64, @floatFromInt(cfg.moe.expert_latent_dim));
    const lm_head_params = @as(f64, @floatFromInt(cfg.vocab_size)) * dim;
    const sharded_dense = (gdp_params + mqa_params + dense_ffn_params + shared_params + lm_head_params) / w_f;
    const emb_q8_bytes: f64 = @as(f64, @floatFromInt(cfg.vocab_size)) * dim;
    const dense_per_rank = (sharded_dense + latent_params) * dense_bpw / 8.0 + emb_q8_bytes;

    const n_mqa_main = cfg.countKind(.sparse_mqa);
    const n_mqa_all = n_mqa_main + (if (include_mtp and cfg.mtp != null) @as(usize, 1) else 0);
    const idx_bytes_per_tok: usize = cfg.dsa.head_dim + 4;
    const kv_idx_vram: u64 = @intCast(num_slots * n_mqa_all * max_seq * idx_bytes_per_tok);

    const kv_per_tok: usize = 2 * cfg.head_dim + 8;
    const kv_hot_vram: u64 = if (kv_nvme)
        @intCast(num_slots * n_mqa_all * (hot_blocks_per_layer * block_tokens + cfg.dsa.topk) * kv_per_tok)
    else
        @intCast(num_slots * n_mqa_all * max_seq * kv_per_tok);

    const snap_depth: usize = if (include_mtp and cfg.mtp != null) cfg.mtp.?.depth + 1 else 0;
    const gdp_per_rank: u64 = @intCast((num_slots * cfg.gdpStateBytesPerStream(snap_depth)) / world);

    return .{
        .weights_per_rank_bytes = @intFromFloat(routed_per_rank + dense_per_rank),
        .kv_indexer_vram_bytes = kv_idx_vram,
        .kv_hot_vram_bytes = kv_hot_vram,
        .gdp_state_per_rank_bytes = gdp_per_rank,
        .scratch_bytes = 512 * 1024 * 1024,
    };
}

test "tp_plan: NemoChonk-Nano 72L TP2+EP2 alignment, EXL3 128-block slicing, and 2x R9700 500K budget" {
    const a = std.testing.allocator;
    const nano_json =
        \\{"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,
        \\"norm_eps":1e-5,"vocab_size":262144,"max_position_embeddings":1048576,
        \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\"squared_relu_tanh_clamp_scale":16.0,
        \\"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3,"decay":{"activation":"softplus","lower_bound":null}},
        \\"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6,"fp8_indexer":true,"fp8_kv_cache":true},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":4096,"num_shared_experts":1,"expert_latent_dim":768,"router_bias_space":"score"},
        \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
        \\"mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true}}
    ;
    var cfg = try config_mod.Config.parse(a, nano_json);
    defer cfg.deinit(a);

    const r0 = try RankDims.compute(&cfg, 0, 2);
    const r1 = try RankDims.compute(&cfg, 1, 2);
    try std.testing.expectEqual(@as(u32, 12), r0.gdp_heads);
    try std.testing.expectEqual(@as(u32, 12), r1.gdp_head_start);
    try std.testing.expectEqual(@as(u32, 8), r0.mqa_heads);
    try std.testing.expectEqual(@as(u32, 6144), r0.dense_hidden);
    try std.testing.expectEqual(@as(u32, 2048), r0.shared_hidden);
    try std.testing.expectEqual(@as(u32, 131072), r0.vocab_shard);
    try std.testing.expectEqual(@as(usize, 256), r0.localExpertCount(512));
    try std.testing.expectEqual(@as(usize, 256), r1.localExpertCount(512));
    try std.testing.expect(r0.ownsExpert(0) and !r0.ownsExpert(1));
    try std.testing.expect(!r1.ownsExpert(0) and r1.ownsExpert(1));

    // Verify 2D row_split and column_split exactness.
    const mat = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const c1 = try sliceMatrix2D(a, &mat, 4, 4, 1, .column_split, 1, 2);
    defer a.free(c1);
    try std.testing.expectEqualSlices(u8, &.{ 8, 9, 10, 11, 12, 13, 14, 15 }, c1);
    const rs1 = try sliceMatrix2D(a, &mat, 4, 4, 1, .row_split, 1, 2);
    defer a.free(rs1);
    try std.testing.expectEqualSlices(u8, &.{ 2, 3, 6, 7, 10, 11, 14, 15 }, rs1);

    // Verify EXL3 trellis slicing on 16x16 tile grid (K=256 -> kt=16, N=256 -> nt=16, tile=1B).
    const trellis = try a.alloc(u8, 16 * 16);
    defer a.free(trellis);
    for (trellis, 0..) |*b, i| b.* = @intCast(i & 0xff);
    const tr_col = try sliceExl3Trellis(a, trellis, 16, 16, 1, .column_split, 1, 2);
    defer a.free(tr_col);
    try std.testing.expectEqual(@as(usize, 16 * 8), tr_col.len);
    try std.testing.expectEqual(@as(u8, 8), tr_col[0]);
    try std.testing.expectEqual(@as(u8, 24), tr_col[8]);

    // Verify 2x R9700 (31.86 GiB/card) VRAM budget at 3.5 bpw EXL3 + 512K NVMe KV x 4 streams.
    const est = estimateVramPerRank(&cfg, 2, 3.5, 6.0, 512_000, 4, true, 256, 64, true);
    const card_bytes: u64 = 31 * 1024 * 1024 * 1024;
    try std.testing.expect(est.totalPerRankBytes() < card_bytes);
}

// Deterministic checked SP/EP cost estimation; profile values are assumptions, not hardware receipts.
const std = @import("std");
const types = @import("sp_types.zig");
pub const gib = types.gib;
pub const mib = types.mib;
pub const max_ranks = types.max_ranks;
pub const row_align = types.row_align;
pub const min_col_group = types.min_col_group;
pub const max_col_group = types.max_col_group;
pub const candidate_chunks = types.candidate_chunks;
pub const Backend = types.Backend;
pub const LinkKind = types.LinkKind;
pub const MoeMode = types.MoeMode;
pub const LinkSpec = types.LinkSpec;
pub const NodeSpec = types.NodeSpec;
pub const ModelSpec = types.ModelSpec;
pub const ClusterSpec = types.ClusterSpec;
pub const PlanOptions = types.PlanOptions;
pub const ModeCost = types.ModeCost;
pub const SpEpDecision = types.SpEpDecision;
/// Native BF16 row wire size, matching fabric/mcdma_sp.zig without activation conversion.
pub fn rowBytes(cols: u32) u64 {
    return std.mem.alignForward(u64, @as(u64, cols) * 2, 16);
}

/// Largest 64-aligned column group width G <= hidden keeping rank-fold dout partials within half of cache_bytes.
pub fn chooseColGroupWidth(max_shard_rows: u32, hidden: u32, world: u32, cache_bytes: usize) u32 {
    const budget = @max(cache_bytes / 2, 65536);
    const bytes_per_col = @as(u128, @max(max_shard_rows, 1)) * (@as(u128, @max(world, 1)) * 4 + 2);
    const clamped = @min(@min(budget / @max(bytes_per_col, 1), hidden), max_col_group);
    const aligned: u32 = @intCast((clamped / min_col_group) * min_col_group);
    return @min(hidden, @max(aligned, @min(hidden, min_col_group)));
}

/// Expected fraction of experts activated at least once by `rows` uniformly routed tokens.
pub fn expertActiveProb(experts: u32, top_k: u32, rows: u32) f64 {
    if (experts == 0 or top_k == 0 or rows == 0) return 0.0;
    const p = @min(@as(f64, @floatFromInt(top_k)) / @as(f64, @floatFromInt(experts)), 1.0);
    return 1.0 - std.math.pow(f64, 1.0 - p, @floatFromInt(rows));
}

/// Expected max active experts on the busiest of `ranks` EP shards each holding `per` experts (normal order-stat).
pub fn expectedMaxActive(ranks: u32, per: u32, q: f64) f64 {
    const pf: f64 = @floatFromInt(per);
    if (ranks <= 1 or per == 0 or q <= 0.0) return pf * q;
    if (q >= 1.0) return pf;
    const mean = pf * q;
    const sigma = @sqrt(pf * q * (1.0 - q));
    const z: f64 = switch (ranks) {
        2 => 0.564,
        3 => 0.846,
        4 => 1.029,
        else => @sqrt(2.0 * @log(@as(f64, @floatFromInt(ranks)))),
    };
    return @min(pf, mean + z * sigma);
}

/// Tile efficiency penalty when TP splits moe_inter below native NAX/TensorCore 256-col saturation width.
fn gemmTileEff(n_width: u32) f64 {
    if (n_width >= 512) return 1.0;
    if (n_width >= 256) return 0.94;
    if (n_width >= 128) return 0.84;
    return 0.72;
}

/// Assign 16-row aligned sequence shards proportional to each node's roofline compute+DRAM score.
pub fn assignRowShards(cluster: ClusterSpec, model: ModelSpec, rows: u32) ![max_ranks]u32 {
    try cluster.validate();
    try model.validate();
    var out: [max_ranks]u32 = @splat(0);
    const w = cluster.world();
    if (w == 0 or rows == 0) return out;
    // u64 throughout: near maxInt(u32) the padded total (tiles * 16) needs a 33rd bit until the padding is trimmed
    const tiles: u64 = std.math.divCeil(u64, rows, row_align) catch unreachable;
    var weights: [max_ranks]f64 = @splat(0.0);
    var sum_w: f64 = 0.0;
    for (cluster.nodes, 0..) |n, i| {
        const s = n.effectiveTflops(model.expert_bits) * 0.6 + (n.effectiveDramBps() / 1e10) * 0.4;
        weights[i] = s;
        sum_w += s;
        try types.positive(sum_w);
    }
    var padded: [max_ranks]u64 = @splat(0);
    var used_tiles: u64 = 0;
    for (0..w) |i| {
        const rem_tiles = tiles - used_tiles;
        const ideal: u64 = if (i + 1 == w or sum_w <= 0.0)
            rem_tiles
        else
            @intFromFloat(@round(@as(f64, @floatFromInt(tiles)) * (weights[i] / sum_w)));
        const share: u64 = @min(ideal, rem_tiles);
        padded[i] = share * row_align;
        used_tiles += share;
    }
    var trim: u64 = tiles * row_align - rows;
    var r: usize = w;
    while (trim > 0 and r > 0) {
        r -= 1;
        const take = @min(padded[r], trim);
        padded[r] -= take;
        trim -= take;
    }
    // trimmed shards sum to `rows`, so each one fits in u32
    for (0..w) |i| out[i] = @intCast(padded[i]);
    return out;
}

/// Assign EP expert counts proportional to node DRAM BW and GPU memory capacity (sums exactly to model.experts).
pub fn assignExperts(cluster: ClusterSpec, model: ModelSpec) ![max_ranks]u32 {
    try cluster.validate();
    try model.validate();
    var out: [max_ranks]u32 = @splat(0);
    const w = cluster.world();
    if (model.experts == 0) return out;
    var weights: [max_ranks]f64 = @splat(0.0);
    var sum_w: f64 = 0.0;
    for (cluster.nodes, 0..) |n, i| {
        const mem_gib: f64 = @as(f64, @floatFromInt(n.gpu_limit_bytes)) / @as(f64, @floatFromInt(gib));
        const s = @min(n.effectiveDramBps() / 1e11, 20.0) * @sqrt(@max(mem_gib, 16.0));
        weights[i] = s;
        sum_w += s;
        try types.positive(sum_w);
    }
    var used: u32 = 0;
    for (0..w) |i| {
        const share: u64 = if (i + 1 == w) model.experts -| used else @max(1, @as(u64, @intFromFloat(@round(@as(f64, @floatFromInt(model.experts)) * (weights[i] / sum_w)))));
        out[i] = @intCast(@min(share, model.experts -| used));
        used += out[i];
    }
    return out;
}

/// Evaluate roofline prefill cost for one (mode, chunk_rows) across all ranks in `cluster`.
pub fn evaluateMode(cluster: ClusterSpec, model: ModelSpec, mode: MoeMode, chunk_rows: u32, opts: PlanOptions) !ModeCost {
    try validate(cluster, model, opts);
    if (chunk_rows == 0) return error.InvalidPlan;
    const w = cluster.world();
    const peers: u32 = if (w > 1) w - 1 else 0;
    const shards = try assignRowShards(cluster, model, chunk_rows);
    const ep_counts = try assignExperts(cluster, model);
    var max_shard: u32 = 0;
    for (0..w) |i| max_shard = @max(max_shard, shards[i]);
    const col_g = chooseColGroupWidth(max_shard, model.hidden, w, cluster.minCacheBytes());
    const slc_ws = std.math.cast(usize, @as(u128, max_shard) * col_g * (@as(u128, w) * 4 + 2)) orelse return error.TooLarge;
    const q_active = expertActiveProb(model.experts, model.top_k, chunk_rows);
    const e_bytes: f64 = @floatFromInt(try model.expertBytes());
    const e_params: f64 = @floatFromInt(try model.expertParams());
    const d_moe_bytes = @as(f64, @floatFromInt(try model.denseLayerParams())) * ModelSpec.bitsWithScale(model.dense_bits) / 8.0;
    const d_only_bytes = @as(f64, @floatFromInt(try model.denseOnlyLayerParams())) * ModelSpec.bitsWithScale(model.dense_bits) / 8.0;
    const dense_layers: f64 = @floatFromInt(model.layers - model.moe_layers);
    const moe_layers: f64 = @floatFromInt(model.moe_layers);
    const wf: f64 = @floatFromInt(w);
    const mf: f64 = @floatFromInt(chunk_rows);
    const q_hidden: f64 = @floatFromInt(rowBytes(model.hidden));
    const q_latent: f64 = @floatFromInt(rowBytes(model.latent));
    const q_woa: f64 = @floatFromInt(rowBytes(model.compressed_dim));
    const kv_total = try types.mul(try types.mul(opts.context_tokens, model.layers), model.kv_bytes_per_tok_layer);
    const act_bytes = try types.add(try types.mul(try types.mul(max_shard, model.hidden), 24), slc_ws);
    var worst: ModeCost = .{
        .mode = mode,
        .chunk_rows = chunk_rows,
        .col_group_width = col_g,
        .slc_working_set_bytes = slc_ws,
        .fits_memory = true,
        .bottleneck_rank = 0,
        .dram_expert_ms = 0,
        .dram_dense_ms = 0,
        .compute_ms = 0,
        .sp_attn_comm_ms = 0,
        .moe_comm_ms = 0,
        .total_ms = -1.0,
        .tokens_per_sec = 0,
        .wire_bytes_per_layer = 0,
        .max_rank_resident_bytes = 0,
        .row_shards = shards,
        .expert_counts = ep_counts,
    };
    var all_fit = true;
    var max_res: u64 = 0;
    for (cluster.nodes, 0..) |node, r| {
        const mr: f64 = @floatFromInt(shards[r]);
        const er: u32 = if (mode == .hybrid_sp_ep and w > 1) ep_counts[r] else model.experts;
        const dram_bps = node.effectiveDramBps();
        const dense_w_rank = (moe_layers * d_moe_bytes + dense_layers * d_only_bytes) / wf;
        const moe_w_rank: f64 = if (mode == .hybrid_sp_ep and w > 1) moe_layers * @as(f64, @floatFromInt(er)) * e_bytes else moe_layers * @as(f64, @floatFromInt(model.experts)) * e_bytes / wf;
        const resident = try types.add(try types.add(try types.bytes(dense_w_rank + moe_w_rank), kv_total / w), act_bytes);
        if (resident > node.gpu_limit_bytes) all_fit = false;
        max_res = @max(max_res, resident);
        const dram_dense_ms = dense_w_rank / dram_bps * 1e3;
        var dram_expert_ms: f64 = 0.0;
        var moe_flops: f64 = 0.0;
        var moe_tile_eff: f64 = 1.0;
        var moe_comm_ms: f64 = 0.0;
        var moe_wire_layer: u64 = 0;
        if (mode == .solo or w == 1) {
            dram_expert_ms = moe_layers * q_active * @as(f64, @floatFromInt(model.experts)) * e_bytes / dram_bps * 1e3;
            moe_flops = moe_layers * 2.0 * mf * @as(f64, @floatFromInt(model.top_k)) * e_params;
            moe_tile_eff = gemmTileEff(model.moe_inter);
        } else if (mode == .tp) {
            const act_extra = mf * @as(f64, @floatFromInt(model.top_k)) * @as(f64, @floatFromInt(model.latent)) * 2.0;
            dram_expert_ms = moe_layers * (q_active * @as(f64, @floatFromInt(model.experts)) * e_bytes / wf + act_extra) / dram_bps * 1e3;
            moe_flops = moe_layers * 2.0 * mf * @as(f64, @floatFromInt(model.top_k)) * e_params / wf;
            moe_tile_eff = gemmTileEff(@max(model.moe_inter / w, 64));
            if (chunk_rows <= 128) {
                const ar_peer = mf * @as(f64, @floatFromInt(model.hidden)) * 2.0;
                moe_comm_ms = moe_layers * cluster.link.stepMs(peers, ar_peer);
                moe_wire_layer = try types.bytes(@as(f64, @floatFromInt(peers)) * ar_peer);
            } else {
                const ag_peer = mr * q_latent;
                const rs_peer = mr * @as(f64, @floatFromInt(model.hidden)) * 4.0;
                moe_comm_ms = moe_layers * (cluster.link.stepMs(peers, ag_peer) + cluster.link.stepMs(peers, rs_peer));
                moe_wire_layer = try types.bytes(@as(f64, @floatFromInt(peers)) * (ag_peer + rs_peer));
            }
        } else {
            const exp_share = @as(f64, @floatFromInt(er)) / @as(f64, @floatFromInt(@max(model.experts, 1)));
            const active_er = expectedMaxActive(w, er, q_active);
            const act_local = mf * @as(f64, @floatFromInt(model.top_k)) * exp_share * @as(f64, @floatFromInt(model.latent)) * 2.0;
            dram_expert_ms = moe_layers * (active_er * e_bytes + act_local) / dram_bps * 1e3;
            moe_flops = moe_layers * 2.0 * mf * @as(f64, @floatFromInt(model.top_k)) * e_params * exp_share;
            moe_tile_eff = gemmTileEff(model.moe_inter);
            const peer_share = (1.0 - exp_share) / @as(f64, @floatFromInt(peers));
            const p_hit_peer = 1.0 - std.math.pow(f64, 1.0 - peer_share, @floatFromInt(model.top_k));
            const disp_peer = mr * p_hit_peer * q_latent;
            const comb_peer = mr * p_hit_peer * @as(f64, @floatFromInt(model.latent)) * 2.0;
            moe_comm_ms = moe_layers * (cluster.link.stepMs(peers, disp_peer) + cluster.link.stepMs(peers, comb_peer));
            moe_wire_layer = try types.bytes(@as(f64, @floatFromInt(peers)) * (disp_peer + comb_peer));
        }
        const dense_flops = 2.0 * mf * (moe_layers * @as(f64, @floatFromInt(try model.denseLayerParams())) + dense_layers * @as(f64, @floatFromInt(try model.denseOnlyLayerParams()))) / wf;
        const attn_flops = @as(f64, @floatFromInt(model.layers)) * 4.0 * mr * (@as(f64, @floatFromInt(opts.context_tokens)) + mf * 0.5) * @as(f64, @floatFromInt(model.hidden));
        const compute_ms = (dense_flops + attn_flops) / (node.effectiveTflops(model.dense_bits) * 1e12) * 1e3 + moe_flops / (node.effectiveTflops(model.expert_bits) * moe_tile_eff * 1e12) * 1e3;
        const attn_peer_bytes = if (w > 1) mr * (q_woa + q_hidden * 0.5) else 0.0;
        const sp_attn_comm_ms = @as(f64, @floatFromInt(model.layers)) * cluster.link.stepMs(peers, attn_peer_bytes);
        const attn_wire_layer: u64 = try types.bytes(@as(f64, @floatFromInt(peers)) * attn_peer_bytes);
        const exec_ms = @max(dram_dense_ms + dram_expert_ms, compute_ms) + 0.15 * @min(dram_dense_ms + dram_expert_ms, compute_ms);
        const total_ms = exec_ms + sp_attn_comm_ms + moe_comm_ms;
        try types.positive(total_ms);
        if (total_ms > worst.total_ms) {
            worst.bottleneck_rank = @intCast(r);
            worst.dram_expert_ms = dram_expert_ms;
            worst.dram_dense_ms = dram_dense_ms;
            worst.compute_ms = compute_ms;
            worst.sp_attn_comm_ms = sp_attn_comm_ms;
            worst.moe_comm_ms = moe_comm_ms;
            worst.total_ms = total_ms;
            worst.tokens_per_sec = mf * 1000.0 / total_ms;
            try types.positive(worst.tokens_per_sec);
            worst.wire_bytes_per_layer = try types.add(attn_wire_layer, moe_wire_layer);
        }
    }
    worst.fits_memory = all_fit;
    worst.max_rank_resident_bytes = max_res;
    return worst;
}

/// Select optimal solo chunk size M, MoE parallelism mode (solo / TP / Hybrid SP+EP), and SLC/L2 column group G.
pub fn planPrefill(cluster: ClusterSpec, model: ModelSpec, opts: PlanOptions) !SpEpDecision {
    try validate(cluster, model, opts);
    const w = cluster.world();
    var best_mode: ModeCost = undefined;
    var best_tp: ModeCost = undefined;
    var best_ep: ModeCost = undefined;
    var have_best = false;
    for (candidate_chunks) |m| {
        if (m < opts.min_chunk or m > opts.max_chunk) continue;
        const tp = try evaluateMode(cluster, model, if (w == 1) .solo else .tp, m, opts);
        const ep = try evaluateMode(cluster, model, if (w == 1) .solo else .hybrid_sp_ep, m, opts);
        const pick = if (w == 1) tp else if (ep.total_ms <= tp.total_ms) ep else tp;
        if (!have_best) {
            best_mode = pick;
            best_tp = tp;
            best_ep = ep;
            have_best = true;
            continue;
        }
        const under_cap = pick.total_ms <= opts.max_chunk_ms;
        const rel_gain = (pick.tokens_per_sec - best_mode.tokens_per_sec) / @max(best_mode.tokens_per_sec, 1e-6);
        if (under_cap and rel_gain >= opts.marginal_gain_floor) {
            best_mode = pick;
            best_tp = tp;
            best_ep = ep;
        }
    }
    if (!have_best) return error.NoCandidate;
    var solo_buf: [max_ranks]NodeSpec = undefined;
    const solo_cl = try ClusterSpec.homogeneous(&solo_buf, 1, cluster.nodes[0], LinkSpec.localOnly());
    var solo_best: ?ModeCost = null;
    for (candidate_chunks) |m| {
        if (m < opts.min_chunk or m > opts.max_chunk) continue;
        const cand = try evaluateMode(solo_cl, model, .solo, m, opts);
        if (solo_best) |current| {
            const gain = (cand.tokens_per_sec - current.tokens_per_sec) / @max(current.tokens_per_sec, 1e-6);
            if (cand.total_ms <= opts.max_chunk_ms and gain >= opts.marginal_gain_floor) solo_best = cand;
        } else solo_best = cand;
    }
    return .{
        .chosen = best_mode,
        .tp_at_chosen = best_tp,
        .ep_at_chosen = best_ep,
        .solo_chunk_rows = solo_best.?.chunk_rows,
        .col_group_width = best_mode.col_group_width,
        .heterogeneous = cluster.isHeterogeneous(),
    };
}

test {
    _ = @import("sp_plan_test.zig");
    _ = @import("sp_plan_safety_test.zig");
}

fn validate(cluster: ClusterSpec, model: ModelSpec, opts: PlanOptions) !void {
    try cluster.validate();
    try model.validate();
    _ = try model.totalWeightBytes();
    if (opts.min_chunk == 0 or opts.min_chunk > opts.max_chunk) return error.InvalidPlan;
    try types.positive(opts.max_chunk_ms);
    try types.nonnegative(opts.marginal_gain_floor);
    if (opts.marginal_gain_floor > 1) return error.InvalidPlan;
}

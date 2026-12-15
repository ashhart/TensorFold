//! Hybrid SP + EP prefill roofline planner for homogeneous/heterogeneous multi-Mac TB5 and multi-Spark RoCE clusters.
const std = @import("std");

pub const gib: u64 = 1 << 30;
pub const mib: u64 = 1 << 20;
pub const max_ranks: usize = 16;
pub const row_align: u32 = 16;
pub const min_col_group: u32 = 64;
pub const max_col_group: u32 = 4096;
pub const candidate_chunks = [_]u32{ 128, 256, 512, 1024, 2048, 4096, 8192 };

pub const Backend = enum(u8) { metal, cuda };
pub const LinkKind = enum(u8) { local, tb5, roce_200g, cx5 };
pub const MoeMode = enum(u8) { solo, tp, hybrid_sp_ep };

/// Link performance model matching fabric/cost.zig measured TB5 and 200GbE ConnectX-7 RoCE v2 parameters.
pub const LinkSpec = struct {
    kind: LinkKind,
    bw_bps: f64,
    node_bw_bps: ?f64 = null,
    latency_ns: f64,
    handoff_ns: f64,
    mesh: bool = true,

    pub fn tb5() LinkSpec {
        return .{ .kind = .tb5, .bw_bps = 9.38e9, .latency_ns = 3_500, .handoff_ns = 110_000, .mesh = true };
    }

    pub fn roce200g() LinkSpec {
        return .{ .kind = .roce_200g, .bw_bps = 23.5e9, .node_bw_bps = 45.0e9, .latency_ns = 2_500, .handoff_ns = 5_000, .mesh = true };
    }

    pub fn cx5Mixed() LinkSpec {
        return .{ .kind = .cx5, .bw_bps = 3.675e9, .node_bw_bps = 3.85e9, .latency_ns = 7_625, .handoff_ns = 110_000, .mesh = false };
    }

    pub fn localOnly() LinkSpec {
        return .{ .kind = .local, .bw_bps = 400.0e9, .latency_ns = 1_000, .handoff_ns = 0, .mesh = true };
    }

    /// Time in milliseconds for one collective step moving `per_peer_bytes` to `peers` peers.
    pub fn stepMs(l: LinkSpec, peers: u32, per_peer_bytes: f64) f64 {
        if (peers == 0) return 0.0;
        const pf: f64 = @floatFromInt(peers);
        const link_bytes = if (l.mesh) per_peer_bytes else pf * per_peer_bytes;
        var wire_s = link_bytes / l.bw_bps;
        if (l.node_bw_bps) |nbw| wire_s = @max(wire_s, (pf * per_peer_bytes) / nbw);
        return (l.handoff_ns + l.latency_ns) * 1e-6 + wire_s * 1e3;
    }
};

/// Compute, DRAM bandwidth, SLC/L2 cache, and usable GPU memory profile for one cluster node.
pub const NodeSpec = struct {
    name: []const u8,
    backend: Backend,
    memory_bytes: u64,
    gpu_limit_bytes: u64,
    dram_bw_bps: f64,
    tflops_bf16: f64,
    tflops_fp8: f64,
    tflops_fp4: f64,
    slc_or_l2_bytes: usize,
    dram_eff: f64 = 0.80,
    compute_eff: f64 = 0.72,

    pub fn macStudioM3Ultra() NodeSpec {
        return .{
            .name = "Mac Studio M3 Ultra 512G",
            .backend = .metal,
            .memory_bytes = 512 * gib,
            .gpu_limit_bytes = 450 * gib,
            .dram_bw_bps = 819.0e9,
            .tflops_bf16 = 54.0,
            .tflops_fp8 = 54.0,
            .tflops_fp4 = 54.0,
            .slc_or_l2_bytes = 96 * mib,
        };
    }

    pub fn macStudioM5Max() NodeSpec {
        return .{
            .name = "Mac Studio M5 Max 128G",
            .backend = .metal,
            .memory_bytes = 128 * gib,
            .gpu_limit_bytes = 108 * gib,
            .dram_bw_bps = 614.0e9,
            .tflops_bf16 = 60.1,
            .tflops_fp8 = 62.6,
            .tflops_fp4 = 96.5,
            .slc_or_l2_bytes = 48 * mib,
        };
    }

    pub fn dgxSparkGb10() NodeSpec {
        return .{
            .name = "DGX Spark GB10 128G",
            .backend = .cuda,
            .memory_bytes = 128 * gib,
            .gpu_limit_bytes = 112 * gib,
            .dram_bw_bps = 273.0e9,
            .tflops_bf16 = 95.0,
            .tflops_fp8 = 180.0,
            .tflops_fp4 = 320.0,
            .slc_or_l2_bytes = 24 * mib,
        };
    }

    pub fn effectiveTflops(n: NodeSpec, weight_bits: u32) f64 {
        const peak = if (weight_bits <= 4) n.tflops_fp4 else if (weight_bits <= 8) n.tflops_fp8 else n.tflops_bf16;
        return peak * n.compute_eff;
    }

    pub fn effectiveDramBps(n: NodeSpec) f64 {
        return n.dram_bw_bps * n.dram_eff;
    }
};

/// Architecture and quantization parameters for a dense or MoE transformer model.
pub const ModelSpec = struct {
    name: []const u8,
    hidden: u32,
    layers: u32,
    moe_layers: u32,
    experts: u32,
    top_k: u32,
    moe_inter: u32,
    latent: u32,
    expert_matrices: u32,
    expert_bits: u32,
    dense_bits: u32,
    compressed_dim: u32,
    shared_experts: u32,
    dense_inter: u32,
    kv_bytes_per_tok_layer: u32,

    pub fn glm53() ModelSpec {
        return .{
            .name = "GLM-5.3",
            .hidden = 6144,
            .layers = 78,
            .moe_layers = 75,
            .experts = 256,
            .top_k = 8,
            .moe_inter = 2048,
            .latent = 6144,
            .expert_matrices = 3,
            .expert_bits = 8,
            .dense_bits = 8,
            .compressed_dim = 512,
            .shared_experts = 1,
            .dense_inter = 12288,
            .kv_bytes_per_tok_layer = (512 + 64) * 2,
        };
    }

    pub fn deepseekV41() ModelSpec {
        return .{
            .name = "DeepSeek-V4.1",
            .hidden = 5120,
            .layers = 61,
            .moe_layers = 60,
            .experts = 384,
            .top_k = 6,
            .moe_inter = 2304,
            .latent = 5120,
            .expert_matrices = 3,
            .expert_bits = 4,
            .dense_bits = 8,
            .compressed_dim = 1024,
            .shared_experts = 1,
            .dense_inter = 12288,
            .kv_bytes_per_tok_layer = (512 + 64) * 2,
        };
    }

    pub fn nemotronSuperVl() ModelSpec {
        return .{
            .name = "Nemotron Super VL",
            .hidden = 4096,
            .layers = 88,
            .moe_layers = 40,
            .experts = 512,
            .top_k = 22,
            .moe_inter = 2688,
            .latent = 1024,
            .expert_matrices = 2,
            .expert_bits = 4,
            .dense_bits = 8,
            .compressed_dim = 1024,
            .shared_experts = 1,
            .dense_inter = 4096,
            .kv_bytes_per_tok_layer = 2 * 8 * 128 * 2,
        };
    }

    pub fn flashNext() ModelSpec {
        return .{
            .name = "Flash Next",
            .hidden = 2560,
            .layers = 48,
            .moe_layers = 48,
            .experts = 512,
            .top_k = 10,
            .moe_inter = 640,
            .latent = 2560,
            .expert_matrices = 3,
            .expert_bits = 4,
            .dense_bits = 8,
            .compressed_dim = 512,
            .shared_experts = 1,
            .dense_inter = 2560,
            .kv_bytes_per_tok_layer = (512 + 64) * 2,
        };
    }

    pub fn bitsWithScale(bits: u32) f64 {
        const extra: f64 = if (bits <= 4) 0.25 else if (bits <= 8) 0.125 else 0.0;
        return @as(f64, @floatFromInt(bits)) + extra;
    }

    pub fn expertParams(m: ModelSpec) u64 {
        return @as(u64, m.expert_matrices) * m.latent * m.moe_inter;
    }

    pub fn expertBytes(m: ModelSpec) u64 {
        return @intFromFloat(@as(f64, @floatFromInt(m.expertParams())) * bitsWithScale(m.expert_bits) / 8.0);
    }

    pub fn denseLayerParams(m: ModelSpec) u64 {
        const h: u64 = m.hidden;
        return 4 * h * h + @as(u64, m.shared_experts) * m.expert_matrices * h * m.moe_inter;
    }

    pub fn denseOnlyLayerParams(m: ModelSpec) u64 {
        const h: u64 = m.hidden;
        return 4 * h * h + 3 * h * m.dense_inter;
    }

    pub fn totalWeightBytes(m: ModelSpec) u64 {
        const dense_layers = m.layers - m.moe_layers;
        const dense_params = @as(u64, m.moe_layers) * m.denseLayerParams() + @as(u64, dense_layers) * m.denseOnlyLayerParams();
        const dense_bytes: u64 = @intFromFloat(@as(f64, @floatFromInt(dense_params)) * bitsWithScale(m.dense_bits) / 8.0);
        const moe_bytes = @as(u64, m.moe_layers) * m.experts * m.expertBytes();
        return dense_bytes + moe_bytes;
    }
};

/// Homogeneous or heterogeneous cluster specification with interconnect profile.
pub const ClusterSpec = struct {
    nodes: []const NodeSpec,
    link: LinkSpec,

    pub fn homogeneous(buf: *[max_ranks]NodeSpec, count: usize, spec: NodeSpec, link: LinkSpec) ClusterSpec {
        std.debug.assert(count >= 1 and count <= max_ranks);
        for (0..count) |i| buf[i] = spec;
        return .{ .nodes = buf[0..count], .link = link };
    }

    pub fn world(c: ClusterSpec) u32 {
        return @intCast(c.nodes.len);
    }

    pub fn minCacheBytes(c: ClusterSpec) usize {
        var best = c.nodes[0].slc_or_l2_bytes;
        for (c.nodes[1..]) |n| best = @min(best, n.slc_or_l2_bytes);
        return best;
    }

    pub fn isHeterogeneous(c: ClusterSpec) bool {
        if (c.nodes.len < 2) return false;
        const a = c.nodes[0];
        for (c.nodes[1..]) |b| {
            if (a.backend != b.backend or a.dram_bw_bps != b.dram_bw_bps or a.tflops_bf16 != b.tflops_bf16 or a.gpu_limit_bytes != b.gpu_limit_bytes) return true;
        }
        return false;
    }
};

/// Planner constraints for chunk-size search and KV cache context budget.
pub const PlanOptions = struct {
    context_tokens: u32 = 4096,
    min_chunk: u32 = 128,
    max_chunk: u32 = 8192,
    marginal_gain_floor: f64 = 0.04,
    max_chunk_ms: f64 = 4000.0,
};

/// Detailed roofline cost breakdown on the bottleneck rank for one (mode, chunk M) evaluation.
pub const ModeCost = struct {
    mode: MoeMode,
    chunk_rows: u32,
    col_group_width: u32,
    slc_working_set_bytes: usize,
    fits_memory: bool,
    bottleneck_rank: u32,
    dram_expert_ms: f64,
    dram_dense_ms: f64,
    compute_ms: f64,
    sp_attn_comm_ms: f64,
    moe_comm_ms: f64,
    total_ms: f64,
    tokens_per_sec: f64,
    wire_bytes_per_layer: u64,
    max_rank_resident_bytes: u64,
    row_shards: [max_ranks]u32,
    expert_counts: [max_ranks]u32,
};

/// Final Hybrid SP + EP prefill decision including both TP and EP evaluations at the chosen chunk size.
pub const SpEpDecision = struct {
    chosen: ModeCost,
    tp_at_chosen: ModeCost,
    ep_at_chosen: ModeCost,
    solo_chunk_rows: u32,
    col_group_width: u32,
    heterogeneous: bool,
};

/// Native BF16 row wire size, matching fabric/mcdma_sp.zig without activation conversion.
pub fn rowBytes(cols: u32) u64 {
    return std.mem.alignForward(u64, @as(u64, cols) * 2, 16);
}

/// Largest 64-aligned column group width G <= hidden keeping rank-fold dout partials within half of cache_bytes.
pub fn chooseColGroupWidth(max_shard_rows: u32, hidden: u32, world: u32, cache_bytes: usize) u32 {
    const budget = @max(cache_bytes / 2, 65536);
    const bytes_per_col = @as(usize, @max(max_shard_rows, 1)) * (@as(usize, @max(world, 1)) * 4 + 2);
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
pub fn assignRowShards(cluster: ClusterSpec, model: ModelSpec, rows: u32) [max_ranks]u32 {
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
    }
    var padded: [max_ranks]u64 = @splat(0);
    var used_tiles: u64 = 0;
    for (0..w) |i| {
        const rem_tiles = tiles - used_tiles;
        const ideal: u64 = if (i + 1 == w or sum_w <= 0.0)
            rem_tiles
        else
            @intFromFloat(@round(@as(f64, @floatFromInt(tiles)) * weights[i] / sum_w));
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
pub fn assignExperts(cluster: ClusterSpec, model: ModelSpec) [max_ranks]u32 {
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
    }
    var used: u32 = 0;
    for (0..w) |i| {
        const share: u32 = if (i + 1 == w) model.experts -| used else @max(1, @as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(model.experts)) * weights[i] / sum_w))));
        out[i] = @min(share, model.experts -| used);
        used += out[i];
    }
    return out;
}

/// Evaluate roofline prefill cost for one (mode, chunk_rows) across all ranks in `cluster`.
pub fn evaluateMode(cluster: ClusterSpec, model: ModelSpec, mode: MoeMode, chunk_rows: u32, opts: PlanOptions) ModeCost {
    const w = cluster.world();
    const peers: u32 = if (w > 1) w - 1 else 0;
    const shards = assignRowShards(cluster, model, chunk_rows);
    const ep_counts = assignExperts(cluster, model);
    var max_shard: u32 = 0;
    for (0..w) |i| max_shard = @max(max_shard, shards[i]);
    const col_g = chooseColGroupWidth(max_shard, model.hidden, w, cluster.minCacheBytes());
    const slc_ws: usize = @as(usize, max_shard) * col_g * (@as(usize, w) * 4 + 2);
    const q_active = expertActiveProb(model.experts, model.top_k, chunk_rows);
    const e_bytes: f64 = @floatFromInt(model.expertBytes());
    const e_params: f64 = @floatFromInt(model.expertParams());
    const d_moe_bytes = @as(f64, @floatFromInt(model.denseLayerParams())) * ModelSpec.bitsWithScale(model.dense_bits) / 8.0;
    const d_only_bytes = @as(f64, @floatFromInt(model.denseOnlyLayerParams())) * ModelSpec.bitsWithScale(model.dense_bits) / 8.0;
    const dense_layers: f64 = @floatFromInt(model.layers - model.moe_layers);
    const moe_layers: f64 = @floatFromInt(model.moe_layers);
    const wf: f64 = @floatFromInt(w);
    const mf: f64 = @floatFromInt(chunk_rows);
    const q_hidden: f64 = @floatFromInt(rowBytes(model.hidden));
    const q_latent: f64 = @floatFromInt(rowBytes(model.latent));
    const q_woa: f64 = @floatFromInt(rowBytes(model.compressed_dim));
    const kv_total: u64 = @as(u64, opts.context_tokens) * model.layers * model.kv_bytes_per_tok_layer;
    const act_bytes: u64 = @as(u64, max_shard) * model.hidden * 24 + slc_ws;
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
        const resident: u64 = @as(u64, @intFromFloat(dense_w_rank + moe_w_rank)) + kv_total / w + act_bytes;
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
                moe_wire_layer = @intFromFloat(@as(f64, @floatFromInt(peers)) * ar_peer);
            } else {
                const ag_peer = mr * q_latent;
                const rs_peer = mr * @as(f64, @floatFromInt(model.hidden)) * 4.0;
                moe_comm_ms = moe_layers * (cluster.link.stepMs(peers, ag_peer) + cluster.link.stepMs(peers, rs_peer));
                moe_wire_layer = @intFromFloat(@as(f64, @floatFromInt(peers)) * (ag_peer + rs_peer));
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
            moe_wire_layer = @intFromFloat(@as(f64, @floatFromInt(peers)) * (disp_peer + comb_peer));
        }
        const dense_flops = 2.0 * mf * (moe_layers * @as(f64, @floatFromInt(model.denseLayerParams())) + dense_layers * @as(f64, @floatFromInt(model.denseOnlyLayerParams()))) / wf;
        const attn_flops = @as(f64, @floatFromInt(model.layers)) * 4.0 * mr * (@as(f64, @floatFromInt(opts.context_tokens)) + mf * 0.5) * @as(f64, @floatFromInt(model.hidden));
        const compute_ms = (dense_flops + attn_flops) / (node.effectiveTflops(model.dense_bits) * 1e12) * 1e3 + moe_flops / (node.effectiveTflops(model.expert_bits) * moe_tile_eff * 1e12) * 1e3;
        const attn_peer_bytes = if (w > 1) mr * (q_woa + q_hidden * 0.5) else 0.0;
        const sp_attn_comm_ms = @as(f64, @floatFromInt(model.layers)) * cluster.link.stepMs(peers, attn_peer_bytes);
        const attn_wire_layer: u64 = @intFromFloat(@as(f64, @floatFromInt(peers)) * attn_peer_bytes);
        const exec_ms = @max(dram_dense_ms + dram_expert_ms, compute_ms) + 0.15 * @min(dram_dense_ms + dram_expert_ms, compute_ms);
        const total_ms = exec_ms + sp_attn_comm_ms + moe_comm_ms;
        if (total_ms > worst.total_ms) {
            worst.bottleneck_rank = @intCast(r);
            worst.dram_expert_ms = dram_expert_ms;
            worst.dram_dense_ms = dram_dense_ms;
            worst.compute_ms = compute_ms;
            worst.sp_attn_comm_ms = sp_attn_comm_ms;
            worst.moe_comm_ms = moe_comm_ms;
            worst.total_ms = total_ms;
            worst.tokens_per_sec = mf * 1000.0 / total_ms;
            worst.wire_bytes_per_layer = attn_wire_layer + moe_wire_layer;
        }
    }
    worst.fits_memory = all_fit;
    worst.max_rank_resident_bytes = max_res;
    return worst;
}

/// Select optimal solo chunk size M, MoE parallelism mode (solo / TP / Hybrid SP+EP), and SLC/L2 column group G.
pub fn planPrefill(cluster: ClusterSpec, model: ModelSpec, opts: PlanOptions) SpEpDecision {
    const w = cluster.world();
    var best_mode: ModeCost = undefined;
    var best_tp: ModeCost = undefined;
    var best_ep: ModeCost = undefined;
    var have_best = false;
    for (candidate_chunks) |m| {
        if (m < opts.min_chunk or m > opts.max_chunk) continue;
        const tp = evaluateMode(cluster, model, if (w == 1) .solo else .tp, m, opts);
        const ep = evaluateMode(cluster, model, if (w == 1) .solo else .hybrid_sp_ep, m, opts);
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
    var solo_buf: [max_ranks]NodeSpec = undefined;
    const solo_cl = ClusterSpec.homogeneous(&solo_buf, 1, cluster.nodes[0], LinkSpec.localOnly());
    var solo_best: ModeCost = evaluateMode(solo_cl, model, .solo, opts.min_chunk, opts);
    for (candidate_chunks) |m| {
        if (m <= opts.min_chunk or m > opts.max_chunk) continue;
        const cand = evaluateMode(solo_cl, model, .solo, m, opts);
        const gain = (cand.tokens_per_sec - solo_best.tokens_per_sec) / @max(solo_best.tokens_per_sec, 1e-6);
        if (cand.total_ms <= opts.max_chunk_ms and gain >= opts.marginal_gain_floor) solo_best = cand;
    }
    return .{
        .chosen = best_mode,
        .tp_at_chosen = best_tp,
        .ep_at_chosen = best_ep,
        .solo_chunk_rows = solo_best.chunk_rows,
        .col_group_width = best_mode.col_group_width,
        .heterogeneous = cluster.isHeterogeneous(),
    };
}

test {
    _ = @import("sp_plan_test.zig");
}

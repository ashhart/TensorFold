// Shared checked model, link and node inputs for the additive SP prefill estimator.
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

    pub fn validate(m: ModelSpec) !void {
        if (m.hidden == 0 or m.layers == 0 or m.moe_layers > m.layers or m.dense_bits == 0 or m.dense_bits > 32 or
            m.compressed_dim == 0 or m.dense_inter == 0) return error.InvalidModel;
        if (m.moe_layers > 0 and (m.experts == 0 or m.top_k == 0 or m.top_k > m.experts or m.moe_inter == 0 or m.latent == 0 or
            m.expert_matrices == 0 or m.expert_bits == 0 or m.expert_bits > 32)) return error.InvalidModel;
    }
    pub fn expertParams(m: ModelSpec) !u64 {
        return mul(try mul(m.expert_matrices, m.latent), m.moe_inter);
    }

    pub fn expertBytes(m: ModelSpec) !u64 {
        return bytes(@as(f64, @floatFromInt(try m.expertParams())) * bitsWithScale(m.expert_bits) / 8.0);
    }

    pub fn denseLayerParams(m: ModelSpec) !u64 {
        const h: u64 = m.hidden;
        return add(try mul(4, try mul(h, h)), try mul(try mul(m.shared_experts, m.expert_matrices), try mul(h, m.moe_inter)));
    }

    pub fn denseOnlyLayerParams(m: ModelSpec) !u64 {
        const h: u64 = m.hidden;
        return add(try mul(4, try mul(h, h)), try mul(3, try mul(h, m.dense_inter)));
    }

    pub fn totalWeightBytes(m: ModelSpec) !u64 {
        try m.validate();
        const dense_layers = m.layers - m.moe_layers;
        const dense_params = try add(try mul(m.moe_layers, try m.denseLayerParams()), try mul(dense_layers, try m.denseOnlyLayerParams()));
        const dense_bytes = try bytes(@as(f64, @floatFromInt(dense_params)) * bitsWithScale(m.dense_bits) / 8.0);
        const moe_bytes = try mul(try mul(m.moe_layers, m.experts), try m.expertBytes());
        return add(dense_bytes, moe_bytes);
    }
};

/// Homogeneous or heterogeneous cluster specification with interconnect profile.
pub const ClusterSpec = struct {
    nodes: []const NodeSpec,
    link: LinkSpec,

    pub fn homogeneous(buf: *[max_ranks]NodeSpec, count: usize, spec: NodeSpec, link: LinkSpec) !ClusterSpec {
        if (count == 0 or count > max_ranks) return error.InvalidCluster;
        for (0..count) |i| buf[i] = spec;
        return .{ .nodes = buf[0..count], .link = link };
    }

    pub fn validate(c: ClusterSpec) !void {
        if (c.nodes.len == 0 or c.nodes.len > max_ranks) return error.InvalidCluster;
        try positive(c.link.bw_bps);
        try nonnegative(c.link.latency_ns);
        try nonnegative(c.link.handoff_ns);
        if (c.link.node_bw_bps) |bw| try positive(bw);
        for (c.nodes) |n| {
            try positive(n.dram_bw_bps);
            try positive(n.dram_eff);
            try positive(n.compute_eff);
            try positive(n.effectiveDramBps());
            for ([_]f64{ n.tflops_bf16, n.tflops_fp8, n.tflops_fp4 }) |v| try positive(v * n.compute_eff);
            if (n.memory_bytes == 0 or n.gpu_limit_bytes == 0 or n.gpu_limit_bytes > n.memory_bytes or n.slc_or_l2_bytes < 65536) return error.InvalidCluster;
            if (n.compute_eff > 1 or n.dram_eff > 1) return error.InvalidCluster;
        }
    }
    pub fn world(c: ClusterSpec) u32 {
        return if (c.nodes.len > max_ranks) 0 else @intCast(c.nodes.len);
    }

    pub fn minCacheBytes(c: ClusterSpec) usize {
        if (c.nodes.len == 0) return 0;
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

pub fn mul(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b);
}
pub fn add(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b);
}
pub fn bytes(v: f64) !u64 {
    if (!std.math.isFinite(v) or v < 0 or v >= 0x1p64) return error.TooLarge;
    return @intFromFloat(v);
}
pub fn positive(v: f64) !void {
    if (!std.math.isFinite(v) or v <= 0) return error.InvalidProfile;
}
pub fn nonnegative(v: f64) !void {
    if (!std.math.isFinite(v) or v < 0) return error.InvalidProfile;
}

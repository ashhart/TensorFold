//! Every DeepSeek V4.1 Metal kernel a layer launches, compiled once at the config's literal shapes.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const Config = @import("dsv41").config.Config;
pub const fp8 = @import("fp8_rows.zig");
pub const fp8_mma = @import("fp8_mma.zig");
pub const fp8_tile = @import("fp8_tile.zig");
pub const fp8_nax = @import("fp8_nax.zig");
pub const attn = @import("csa2_attn.zig");
pub const index = @import("index.zig");
pub const experts = @import("experts.zig");
pub const glue = @import("glue.zig");
pub const mv_mma = @import("mv_mma.zig");
pub const compress = @import("compress.zig");
pub const engram = @import("engram.zig");
pub const cand = @import("cand.zig");
pub const xmma = @import("experts_mma.zig");
pub const fused = @import("fused.zig");
pub const hc = @import("hc.zig");
pub const glue_k = @import("glue_k.zig");
pub const fold = @import("fold.zig");
pub const exl3 = @import("exl3_lane.zig");
pub const gate_fast = @import("gate_fast.zig");
pub const tfq6 = @import("moe_tfq6.zig");

/// Rows a decode launch carries at most (FP8 kernels use fp8_mma above 16; EXL3 NAX runs up to 64 directly).
pub const max_rows = 64;

/// The shapes the kernels fix at compile time: a config that differs is refused before anything is built.
pub fn check(c: *const Config) !void {
    try attn.checkPromptHeads(c.heads);
    if (c.head_dim != attn.head_dim or c.rope_dim != attn.rope_dims or c.window != attn.window) return error.UnsupportedAttention;
    if (c.index_heads != index.heads or c.index_dim != index.dim or c.index_topk != attn.max_selected) return error.UnsupportedIndexer;
    if (c.candidate_block_size != index.block) return error.UnsupportedIndexer;
    if (c.topk != experts.topk or c.experts > 1024 or c.experts < c.topk) return error.UnsupportedExperts;
    if (c.mtp_layers > 0 and c.dspark_experts > 0) {
        if (c.dspark_experts > c.experts or c.dspark_experts % 8 != 0 or c.dspark_topk == 0 or c.dspark_topk > c.topk) return error.UnsupportedDspark;
    }
    if (c.hidden > experts.hidden or c.expert_width > 3072 or c.shared_experts != 1) return error.UnsupportedExperts;
    if (c.hc_mult != 4 or c.q_lora % 32 != 0 or c.o_lora % 32 != 0) return error.UnsupportedShape;
    if (c.heads % c.o_groups != 0 or (c.heads / c.o_groups * c.head_dim) % 32 != 0) return error.UnsupportedShape;
    const eng_k = c.hashCols() * c.engram_head_dim;
    if (c.engram_layers.len > 0 and (c.engram_head_dim != engram.head or c.engram_gate_clamp != 1e-6 or fp8.tilesOf(eng_k, 1) > fp8.max_tiles)) return error.UnsupportedEngram;
    try exl3.check(c);
}

pub const Pipelines = struct {
    fp8: fp8.Pipelines,
    /// the decode rows' FP8 projections at 2-16 rows
    tile: fp8_tile.Pipelines,
    mma: fp8_mma.Pipelines,
    /// Metal 4 NAX block-FP8 projections (1-64 rows, bit-invariant across row counts; null before Metal 4)
    fp8_nax: ?fp8_nax.Pipelines = null,
    attn: attn.Pipelines,
    index: index.Pipelines,
    experts: experts.Pipelines,
    glue: glue.Pipelines,
    /// prompt bf16 matvecs on simdgroup MMA (bit-equal to glue.mv)
    mv_mma: mv_mma.Pipelines,
    compress: compress.Pipelines,
    engram: engram.Pipelines,
    route: mtl.Pipeline,
    /// route_select + EXL3 gate/up fused_ids and fused_sources in one launch (for 7-wave overlapped EXL3 MoE)
    route_exl3: ?mtl.Pipeline = null,
    /// the DSpark blocks' route at their own expert count and top-k (null without blocks)
    route_dspark: ?mtl.Pipeline,
    /// the backbone's gate matvec, route and experts' plan in one launch (moe.zig's decode MoE)
    gate_plan: mtl.Pipeline,
    /// the DSpark blocks' fused gate matvec, route and experts' plan (null without blocks)
    gate_plan_dspark: ?mtl.Pipeline = null,
    gate_plan_dspark_256: ?mtl.Pipeline = null,
    gate_plan_256: ?mtl.Pipeline,
    topk512: mtl.Pipeline,
    cand: mtl.Pipeline,
    cand_segs: mtl.Pipeline,
    xmma: xmma.Pipelines,
    fused: fused.Pipelines,
    hc: hc.Pipelines,
    glue_k: glue_k.Pipelines,
    /// an EXL3 pack's projections, gate/up and routed experts; null for the release's format
    x3: ?exl3.Pipes,
    /// native Metal 4 TFQ routed MoE pipelines; null when no .tffp6 shards are present
    tfq6: ?tfq6.Pipelines = null,
    fold: fold.Pipelines,
    gate_fast: gate_fast.Pipelines,

    pub const LoadOptions = struct {
        exl3_fast: bool = false,
        exl3_moe128: ?bool = null,
        /// TF_EXL3_ROW_SPLIT_K: K slices for the opt-in Split-K Compensated TwoSum; 0 keeps the default.
        split_k: u32 = 0,
        /// TF_EXL3_PREFILL_TENSOROPS: eligible dense and routed-MoE EXL3 launches take the Metal 4 tensor-unit path.
        prefill_tensorops: bool = false,
        /// TF_DSV41_EXL3_REGLEAN: the register-lean exact EXL3 slot kernels on Apple10+ GPUs.
        exl3_reglean: bool = false,
        /// TF_EXL3_FAST_DECODE: 1-8-row compensated TwoSum mul1 SWAR dense and shared decode; 0 keeps the exact path.
        fast_decode: bool = false,
    };

    pub fn load(a: std.mem.Allocator, device: mtl.Device, c: *const Config) !Pipelines {
        return loadWith(a, device, c, .{});
    }

    pub fn loadWith(a: std.mem.Allocator, device: mtl.Device, c: *const Config, opts: LoadOptions) !Pipelines {
        try check(c);
        var p: Pipelines = undefined;
        p.tfq6 = null;
        p.fp8 = try fp8.Pipelines.load(device);
        errdefer p.fp8.deinit();
        p.tile = try fp8_tile.Pipelines.load(device);
        errdefer p.tile.deinit();
        p.mma = try fp8_mma.Pipelines.load(device);
        errdefer p.mma.deinit();
        p.fp8_nax = if (device.hasMetal4()) try fp8_nax.Pipelines.load(device) else null;
        errdefer if (p.fp8_nax) |*n| n.deinit();
        p.attn = if (c.mtp_layers > 0) try attn.Pipelines.loadWithDspark(device) else try attn.Pipelines.load(device);
        errdefer p.attn.deinit();
        if (try @import("sys").environment.read(bool, "TF_DSV41_CSA2_SGMM", false)) try p.attn.enableSgmm(device);
        if (try attn.nax.chosen()) try p.attn.enableNax(device);
        p.index = try index.Pipelines.load(device);
        errdefer p.index.deinit();
        p.experts = try experts.Pipelines.load(a, device);
        errdefer p.experts.deinit();
        p.glue = try glue.Pipelines.load(device, sources.dsv41.glue_tmp);
        errdefer p.glue.deinit();
        p.mv_mma = try mv_mma.Pipelines.load(device);
        errdefer p.mv_mma.deinit();
        p.compress = try compress.Pipelines.load(device);
        errdefer p.compress.deinit();
        p.engram = try engram.Pipelines.load(device);
        errdefer p.engram.deinit();
        p.route = try routeAt(a, device, c.experts, c.topk, "tf_dsv41_route_select");
        errdefer p.route.deinit();
        p.route_exl3 = if (c.format == .exl3) try routeAt(a, device, c.experts, c.topk, "tf_dsv41_route_select_exl3") else null;
        errdefer if (p.route_exl3) |r| r.deinit();
        p.route_dspark = if (c.mtp_layers > 0 and c.dspark_experts > 0) try routeAt(a, device, c.dspark_experts, c.dspark_topk, "tf_dsv41_route_select") else null;
        errdefer if (p.route_dspark) |r| r.deinit();
        p.gate_plan = try routeAt(a, device, c.experts, c.topk, "tf_dsv41_route_gate_plan");
        errdefer p.gate_plan.deinit();
        p.gate_plan_dspark = if (c.mtp_layers > 0 and c.dspark_experts > 0) try routeAt(a, device, c.dspark_experts, c.dspark_topk, "tf_dsv41_route_gate_plan") else null;
        errdefer if (p.gate_plan_dspark) |gp| gp.deinit();
        p.gate_plan_dspark_256 = if (c.mtp_layers > 0 and c.dspark_experts > 0 and c.dspark_experts <= 512) try routeAt(a, device, c.dspark_experts, c.dspark_topk, "tf_dsv41_route_gate_plan_256") else null;
        errdefer if (p.gate_plan_dspark_256) |gp| gp.deinit();
        p.gate_plan_256 = if (c.experts <= 512) try routeAt(a, device, c.experts, c.topk, "tf_dsv41_route_gate_plan_256") else null;
        errdefer if (p.gate_plan_256) |r| r.deinit();
        p.topk512 = try one(device, sources.dsv41.topk512, "tf_topk512_fast");
        errdefer p.topk512.deinit();
        p.cand = try cand.load(device);
        errdefer p.cand.deinit();
        p.cand_segs = try cand.loadSegs(device);
        errdefer p.cand_segs.deinit();
        p.xmma = try xmma.Pipelines.load(a, device);
        errdefer p.xmma.deinit();
        p.fused = try fused.Pipelines.load(device);
        errdefer p.fused.deinit();
        p.hc = try hc.Pipelines.load(device);
        errdefer p.hc.deinit();
        p.glue_k = try glue_k.Pipelines.load(device);
        errdefer p.glue_k.deinit();
        p.fold = try fold.Pipelines.load(device);
        errdefer p.fold.deinit();
        p.gate_fast = try gate_fast.Pipelines.load(device);
        errdefer p.gate_fast.deinit();
        p.x3 = if (c.format == .exl3) try exl3.Pipes.loadWith(device, .{ .fast_moe = opts.exl3_fast, .moe128 = opts.exl3_moe128, .split_k = opts.split_k, .prefill_tensorops = opts.prefill_tensorops, .reglean = opts.exl3_reglean, .fast_decode = opts.fast_decode }) else null;
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.fp8.deinit();
        p.tile.deinit();
        p.mma.deinit();
        if (p.fp8_nax) |*n| n.deinit();
        p.attn.deinit();
        p.index.deinit();
        p.experts.deinit();
        p.glue.deinit();
        p.mv_mma.deinit();
        p.compress.deinit();
        p.engram.deinit();
        p.route.deinit();
        if (p.route_exl3) |r| r.deinit();
        if (p.route_dspark) |r| r.deinit();
        p.gate_plan.deinit();
        if (p.gate_plan_dspark) |gp| gp.deinit();
        if (p.gate_plan_dspark_256) |gp| gp.deinit();
        if (p.gate_plan_256) |r| r.deinit();
        p.topk512.deinit();
        p.cand.deinit();
        p.cand_segs.deinit();
        p.xmma.deinit();
        p.fused.deinit();
        p.hc.deinit();
        if (p.x3) |*x| x.deinit();
        if (p.tfq6) |*t| t.deinit();
        p.glue_k.deinit();
        p.fold.deinit();
        p.gate_fast.deinit();
    }

    /// Loads native Metal 4 TFQ routed MoE pipelines on demand when TFQ sidecars are active.
    pub fn enableTfq6(p: *Pipelines, device: mtl.Device) !void {
        if (p.tfq6 != null) return;
        p.tfq6 = try tfq6.Pipelines.load(device);
    }
};

/// A route kernel (`name`) compiled for `e` experts and `topk` picks.
fn routeAt(a: std.mem.Allocator, device: mtl.Device, e: u32, topk: u32, name: []const u8) !mtl.Pipeline {
    const text = try routeSource(a, e, topk);
    defer a.free(text);
    return one(device, text, name);
}

fn one(device: mtl.Device, text: []const u8, name: []const u8) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, name, false);
}

/// The exact routing specialization compiled by routeAt.
pub fn routeSource(a: std.mem.Allocator, e: u32, topk: u32) ![]u8 {
    return try std.fmt.allocPrint(a, "#define TF_DSV41_E {d}\n#define TF_DSV41_TOPK {d}\n{s}", .{ e, topk, sources.dsv41.route });
}

//! Every DeepSeek V4.1 Metal kernel a layer launches, compiled once at the config's literal shapes.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const Config = @import("dsv41").config.Config;
pub const fp8 = @import("fp8_rows.zig");
pub const fp8_mma = @import("fp8_mma.zig");
pub const fp8_tile = @import("fp8_tile.zig");
pub const attn = @import("csa2_attn.zig");
pub const index = @import("index.zig");
pub const experts = @import("experts.zig");
pub const glue = @import("glue.zig");
pub const mv_mma = @import("exl3_proj").metal_mv_mma;
pub const compress = @import("compress.zig");
pub const engram = @import("engram.zig");
pub const cand = @import("cand.zig");
pub const xmma = @import("experts_mma.zig");
pub const xnax = @import("experts_mxfp4_nax.zig");
pub const xdec = @import("experts_mxfp4_dec.zig");
pub const fp8_nax_dec = @import("fp8_nax_dec.zig");
pub const decode_turbo = @import("decode_turbo.zig");
pub const decode_fused = @import("decode_fused.zig");
pub const prefill_fused = @import("prefill_fused.zig");
pub const fused = @import("fused.zig");
pub const hc = @import("hc.zig");
pub const glue_k = @import("glue_k.zig");
pub const fold = @import("fold.zig");
pub const exl3 = @import("exl3_lane.zig");
pub const Mode = exl3.Mode;
pub const gate_fast = @import("gate_fast.zig");
pub const tfq6 = @import("moe_tfq6.zig");
pub const topk_bounded = @import("topk_bounded.zig");

/// Rows a decode launch carries at most (the row kernels' widest tier).
pub const max_rows = @import("launch_rows.zig").max_rows;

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

/// CSA2 NAX attention scope split between prompt prefill and ordinary/segmented decode.
pub const NaxScope = struct { prefill: bool, decode: bool };

/// Explicit TF_DSV41_CSA2_NAX beats both flags; unset turbo enables prefill only, nax_turbo keeps both.
pub fn resolveNaxScope(csa2_nax_override: ?bool, nax_turbo: bool, prefill_tensorops: Mode, available: bool) NaxScope {
    if (!available) return .{ .prefill = false, .decode = false };
    if (csa2_nax_override) |explicit| return .{ .prefill = explicit, .decode = explicit };
    if (nax_turbo) return .{ .prefill = true, .decode = true };
    return .{ .prefill = prefill_tensorops == .turbo, .decode = false };
}

pub const Pipelines = struct {
    fp8: fp8.Pipelines,
    /// the decode rows' FP8 projections at 2-16 rows
    tile: fp8_tile.Pipelines,
    mma: fp8_mma.Pipelines,
    attn: attn.Pipelines,
    index: index.Pipelines,
    experts: experts.Pipelines,
    glue: glue.Pipelines,
    /// prompt bf16 matvecs on simdgroup MMA (bit-equal to glue.mv)
    mv_mma: mv_mma.Pipelines,
    compress: compress.Pipelines,
    engram: engram.Pipelines,
    route: mtl.Pipeline,
    /// the DSpark blocks' route at their own expert count and top-k (null without blocks)
    route_dspark: ?mtl.Pipeline,
    /// the backbone's gate matvec, route and experts' plan in one launch (moe.zig's decode MoE)
    gate_plan: mtl.Pipeline,
    /// the DSpark blocks' fused gate matvec, route and experts' plan (null without blocks)
    gate_plan_dspark: ?mtl.Pipeline = null,
    gate_plan_256: ?mtl.Pipeline,
    gate_plan_turbo: ?mtl.Pipeline = null,
    gate_plan_dspark_turbo: ?mtl.Pipeline = null,
    topk512: mtl.Pipeline,
    /// the decode top-512 of rows past topk_bounded.long keys: chunk bounds, then their candidates
    topk_bounded: topk_bounded.Pipelines,
    cand: mtl.Pipeline,
    cand_segs: mtl.Pipeline,
    xmma: xmma.Pipelines,
    xnax: ?xnax.Pipelines = null,
    xdec: ?xdec.Pipelines = null,
    fp8_dec: ?fp8_nax_dec.Pipelines = null,
    decode_turbo: ?decode_turbo.Pipelines = null,
    decode_fused: ?decode_fused.Pipelines = null,
    prefill_fused: ?prefill_fused.Pipelines = null,
    fused: fused.Pipelines,
    hc: hc.Pipelines,
    glue_k: glue_k.Pipelines,
    /// an EXL3 pack's projections, gate/up and routed experts; null for the release's format
    x3: ?exl3.Pipes,
    /// native Metal 4 TFQ routed MoE pipelines; null when no .tffp6 shards are present
    tfq6: ?tfq6.Pipelines = null,
    fold: fold.Pipelines,
    gate_fast: gate_fast.Pipelines,
    lbf11: ?mtl.lbf11.GemvPipelines = null,

    pub const LoadOptions = struct {
        exl3_fast: bool = false,
        exl3_moe128: ?bool = null,
        /// Split-K Compensated TwoSum slices; 0 keeps tf_exl3_matmul_row (the server passes TF_EXL3_ROW_SPLIT_K).
        split_k: u32 = 0,
        /// TF_EXL3_PREFILL_TENSOROPS: off, twosum, or turbo; turbo enables NAX prefill attention only.
        prefill_tensorops: Mode = .off,
        /// TF_EXL3_PREFILL_OZAKI: exact-rounded dense/shared EXL3 across rows = 1..N (default 1 when TensorOps=0).
        prefill_ozaki: bool = false,
        /// TF_DSV41_EXL3_REGLEAN: the register-lean exact EXL3 slot kernels on Apple10+ GPUs.
        exl3_reglean: bool = false,
        /// TF_EXL3_FAST_DECODE: compensated-TwoSum mul1 SWAR 1-8-row decode; default on; =0 exact.
        fast_decode: bool = true,
        /// TF_DSV41_EXL3_EXACT: decode's dense mcg EXL3 sums on the tensor units, in the default's bits (off).
        exl3_exact: bool = false,
        nax_turbo: ?bool = null,
        csa2_nax: ?bool = null,
        csa2_nax_source: ?[]const u8 = null,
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
        const nax_turbo = (opts.nax_turbo orelse try @import("sys").environment.read(bool, "TF_DSV41_NAX_TURBO", false)) and device.tensorUnits();
        p.mma = if (nax_turbo) (fp8_mma.Pipelines.loadTurbo(device) catch try fp8_mma.Pipelines.load(device)) else try fp8_mma.Pipelines.load(device);
        errdefer p.mma.deinit();
        p.attn = if (c.mtp_layers > 0) try attn.Pipelines.loadWithDspark(device) else try attn.Pipelines.load(device);
        errdefer p.attn.deinit();
        if (try @import("sys").environment.read(bool, "TF_DSV41_CSA2_SGMM", false)) try p.attn.enableSgmm(device);
        const nax_override = if (opts.csa2_nax) |ov| ov else try @import("sys").environment.read(?bool, "TF_DSV41_CSA2_NAX", null);
        const nax_src = opts.csa2_nax_source orelse sources.dsv41.csa2_nax;
        if (nax_override == true) {
            if (opts.csa2_nax_source != null) {
                try p.attn.enableNaxSourceMode(device, nax_src, true, true);
            } else {
                try p.attn.enableNaxSourceMode(device, nax_src, true, false);
            }
        } else {
            const nax_scope = resolveNaxScope(nax_override, nax_turbo, opts.prefill_tensorops, attn.nax.available(device));
            if (nax_scope.prefill or nax_scope.decode) {
                _ = p.attn.tryEnableNaxSourceWith(device, nax_src, nax_scope.decode);
            }
        }
        p.index = if (nax_turbo) (index.Pipelines.loadTurbo(device) catch try index.Pipelines.load(device)) else try index.Pipelines.load(device);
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
        p.route_dspark = if (c.mtp_layers > 0 and c.dspark_experts > 0) try routeAt(a, device, c.dspark_experts, c.dspark_topk, "tf_dsv41_route_select") else null;
        errdefer if (p.route_dspark) |r| r.deinit();
        p.gate_plan = try routeAt(a, device, c.experts, c.topk, "tf_dsv41_route_gate_plan");
        errdefer p.gate_plan.deinit();
        p.gate_plan_dspark = if (c.mtp_layers > 0 and c.dspark_experts > 0) try routeAt(a, device, c.dspark_experts, c.dspark_topk, "tf_dsv41_route_gate_plan") else null;
        errdefer if (p.gate_plan_dspark) |gp| gp.deinit();
        p.gate_plan_256 = if (c.experts <= 512) try routeAt(a, device, c.experts, c.topk, "tf_dsv41_route_gate_plan_256") else null;
        errdefer if (p.gate_plan_256) |r| r.deinit();
        p.gate_plan_turbo = if (nax_turbo and c.experts <= 512) (routeTurboAt(a, device, c.experts, c.topk) catch null) else null;
        errdefer if (p.gate_plan_turbo) |r| r.deinit();
        p.gate_plan_dspark_turbo = if (nax_turbo and c.mtp_layers > 0 and c.dspark_experts > 0 and c.dspark_experts <= 512) (routeTurboAt(a, device, c.dspark_experts, c.dspark_topk) catch null) else null;
        errdefer if (p.gate_plan_dspark_turbo) |r| r.deinit();
        p.topk512 = try one(device, sources.dsv41.topk512, "tf_topk512");
        errdefer p.topk512.deinit();
        p.topk_bounded = try topk_bounded.Pipelines.load(device);
        errdefer p.topk_bounded.deinit();
        p.cand = try cand.load(device);
        errdefer p.cand.deinit();
        p.cand_segs = try cand.loadSegs(device);
        errdefer p.cand_segs.deinit();
        p.xmma = try xmma.Pipelines.load(a, device);
        errdefer p.xmma.deinit();
        p.xnax = if (nax_turbo) xnax.Pipelines.load(device) catch null else null;
        errdefer if (p.xnax) |*q| q.deinit();
        p.xdec = if (nax_turbo) xdec.Pipelines.load(device) catch null else null;
        errdefer if (p.xdec) |*q| q.deinit();
        p.fp8_dec = if (nax_turbo) fp8_nax_dec.Pipelines.load(device) catch null else null;
        errdefer if (p.fp8_dec) |*q| q.deinit();
        p.decode_turbo = if (nax_turbo) decode_turbo.Pipelines.load(device) catch null else null;
        errdefer if (p.decode_turbo) |*q| q.deinit();
        p.decode_fused = if (nax_turbo) decode_fused.Pipelines.load(device) catch null else null;
        errdefer if (p.decode_fused) |*q| q.deinit();
        p.prefill_fused = if (nax_turbo) prefill_fused.Pipelines.load(device) catch null else null;
        errdefer if (p.prefill_fused) |*q| q.deinit();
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
        p.lbf11 = if (nax_turbo and (@import("sys").environment.read(bool, "TF_DSV41_LBF11", true) catch true))
            mtl.lbf11.GemvPipelines.load(device, sources.lbf11_gemv) catch null
        else
            null;
        errdefer if (p.lbf11) |*lb| lb.deinit();
        p.x3 = if (c.format == .exl3) try exl3.Pipes.loadWith(device, .{ .fast_moe = opts.exl3_fast, .moe128 = opts.exl3_moe128, .split_k = opts.split_k, .prefill_tensorops = opts.prefill_tensorops, .prefill_ozaki = opts.prefill_ozaki, .reglean = opts.exl3_reglean, .fast_decode = opts.fast_decode, .exact = opts.exl3_exact }) else null;
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.fp8.deinit();
        p.tile.deinit();
        p.mma.deinit();
        p.attn.deinit();
        p.index.deinit();
        p.experts.deinit();
        p.glue.deinit();
        p.mv_mma.deinit();
        p.compress.deinit();
        p.engram.deinit();
        p.route.deinit();
        if (p.route_dspark) |r| r.deinit();
        p.gate_plan.deinit();
        if (p.gate_plan_dspark) |gp| gp.deinit();
        if (p.gate_plan_256) |r| r.deinit();
        if (p.gate_plan_turbo) |r| r.deinit();
        if (p.gate_plan_dspark_turbo) |r| r.deinit();
        p.topk512.deinit();
        p.topk_bounded.deinit();
        p.cand.deinit();
        p.cand_segs.deinit();
        p.xmma.deinit();
        if (p.xnax) |*q| q.deinit();
        if (p.xdec) |*q| q.deinit();
        if (p.fp8_dec) |*q| q.deinit();
        if (p.decode_turbo) |*q| q.deinit();
        if (p.decode_fused) |*q| q.deinit();
        if (p.prefill_fused) |*q| q.deinit();
        p.fused.deinit();
        p.hc.deinit();
        if (p.x3) |*x| x.deinit();
        if (p.tfq6) |*t| t.deinit();
        p.glue_k.deinit();
        p.fold.deinit();
        if (p.lbf11) |*lb| lb.deinit();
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

/// The exact 0-ULP 256-thread parallel-softplus turbo routing specialization compiled by routeTurboAt.
pub fn routeTurboSource(a: std.mem.Allocator, e: u32, topk: u32) ![]u8 {
    return try std.fmt.allocPrint(a, "#define TF_DSV41_E {d}\n#define TF_DSV41_TOPK {d}\n{s}\n{s}", .{ e, topk, sources.dsv41.route, sources.dsv41.route_turbo });
}

fn routeTurboAt(a: std.mem.Allocator, device: mtl.Device, e: u32, topk: u32) !mtl.Pipeline {
    const text = try routeTurboSource(a, e, topk);
    defer a.free(text);
    return one(device, text, "tf_dsv41_route_gate_plan_turbo");
}

test "decode launches stay inside the 1..16 rows whose bits do not depend on the row count" {
    // csa2_nax keeps one Split-K count over these rows; the non-BOS guard's row mask holds 64
    try std.testing.expectEqual(attn_nax_rows, max_rows);
    try std.testing.expect(max_rows <= 64);
}

const attn_nax_rows = @import("csa2_nax.zig").max_decode_rows;

test "dsv41 pipelines: CSA2 NAX tri-state override and turbo decode isolation" {
    const overrides = [_]?bool{ null, false, true };
    const modes = [_]Mode{ .off, .twosum, .turbo };
    for ([_]bool{ false, true }) |available| {
        for ([_]bool{ false, true }) |nax_turbo| {
            for (modes) |mode| {
                for (overrides) |ov| {
                    const got = resolveNaxScope(ov, nax_turbo, mode, available);
                    if (!available) {
                        try std.testing.expectEqual(NaxScope{ .prefill = false, .decode = false }, got);
                    } else if (ov) |explicit| {
                        try std.testing.expectEqual(NaxScope{ .prefill = explicit, .decode = explicit }, got);
                    } else if (nax_turbo) {
                        try std.testing.expectEqual(NaxScope{ .prefill = true, .decode = true }, got);
                    } else {
                        try std.testing.expectEqual(NaxScope{ .prefill = mode == .turbo, .decode = false }, got);
                    }
                }
            }
        }
    }
    const turbo_prefill = resolveNaxScope(null, false, .turbo, true);
    try std.testing.expect(turbo_prefill.prefill and !turbo_prefill.decode);
    const forced_off = resolveNaxScope(false, true, .turbo, true);
    try std.testing.expect(!forced_off.prefill and !forced_off.decode);
    const forced_on = resolveNaxScope(true, false, .off, true);
    try std.testing.expect(forced_on.prefill and forced_on.decode);
}

test {
    _ = @import("csa2_nax.zig");
    _ = xnax;
    _ = xdec;
    _ = fp8_nax_dec;
    _ = fp8_mma;
    _ = decode_turbo;
}

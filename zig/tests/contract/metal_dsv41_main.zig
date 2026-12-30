//! DeepSeek-V4.1's whole Metal contract behind one hook: routes, suites and their extra gates.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const g = contract.gates;

const dsv41_route = @import("metal_dsv41_route.zig");
const dsv41_fp8_rows = @import("metal_dsv41_fp8_rows.zig");
const dsv41_fp8_mma = @import("metal_dsv41_fp8_mma.zig");
const dsv41_fp8_tile = @import("metal_dsv41_fp8_tile.zig");
const dsv41_topk512 = @import("metal_dsv41_topk512.zig");
const dsv41_topk_bounded = @import("metal_dsv41_topk_bounded.zig");
const dsv41_cand = @import("metal_dsv41_cand.zig");
const dsv41_attn = @import("metal_dsv41_attn.zig");
const dsv41_csa2_sgmm = @import("metal_dsv41_csa2_sgmm.zig");
const dsv41_csa2_nax = @import("metal_dsv41_csa2_nax.zig");
const dsv41_dspark_attn = @import("metal_dsv41_dspark_attn.zig");
const dsv41_experts = @import("metal_dsv41_experts.zig");
const dsv41_xdec = @import("metal_dsv41_xdec.zig");
const dsv41_x3 = @import("metal_dsv41_x3.zig");
const dsv41_xmma = @import("metal_dsv41_xmma.zig");
const dsv41_index = @import("metal_dsv41_index.zig");
const dsv41_engram = @import("metal_dsv41_engram.zig");
const dsv41_glue = @import("metal_dsv41_glue.zig");
const dsv41_compress = @import("metal_dsv41_compress.zig");
const dsv41_mv = @import("metal_dsv41_mv.zig");
const dsv41_mv_mma = @import("metal_dsv41_mv_mma.zig");
const dsv41_vision = @import("metal_dsv41_vision.zig");
const dsv41_hc = @import("metal_dsv41_hc.zig");
const dsv41_fold = @import("metal_dsv41_fold.zig");
const dsv41_glue_tmp = @import("metal_dsv41_glue_tmp.zig");
const dsv41_glue_tmp2 = @import("metal_dsv41_glue_tmp2.zig");
const dsv41_fused = @import("metal_dsv41_fused.zig");
const dsv41_fused2 = @import("metal_dsv41_fused2.zig");
const dsv41_fused3 = @import("metal_dsv41_fused3.zig");
const dsv41_fused4 = @import("metal_dsv41_fused4.zig");
const dsv41_fused5 = @import("metal_dsv41_fused5.zig");
const dsv41_segs = @import("metal_dsv41_segs.zig");
const dsv41_segs_ix = @import("metal_dsv41_segs_ix.zig");
const dsv41_exl3_row = @import("metal_dsv41_exl3_row.zig");
const dsv41_exl3_prefill = @import("metal_dsv41_exl3_prefill.zig");
const small_m = @import("metal_exl3_small_m.zig");
const dsv41_exl3_rows = @import("metal_dsv41_exl3_rows.zig");
const dsv41_exl3_fast = @import("metal_dsv41_exl3_fast.zig");
const dsv41_exl3_fast_multi = @import("metal_dsv41_exl3_fast_multi.zig");
const dsv41_exl3_tensorops = @import("metal_dsv41_exl3_tensorops.zig");
const dsv41_exl3_tensorops_moe = @import("metal_dsv41_exl3_tensorops_moe.zig");
const dsv41_exl3_fast_epi = @import("metal_dsv41_exl3_fast_epi.zig");
const dsv41_exl3_ozaki = @import("metal_dsv41_exl3_ozaki_projection.zig");
const dsv41_exl3_ozaki_moe = @import("metal_dsv41_exl3_ozaki_moe_contract.zig");
const dsv41_exl3_ozaki_batch = @import("metal_dsv41_exl3_ozaki_batch_contract.zig");
const dsv41_exl3_fast_decode = @import("metal_dsv41_exl3_fast_decode.zig");
const dsv41_exl3_exact = @import("metal_dsv41_exl3_exact.zig");
const dsv41_gate_fast = @import("metal_dsv41_gate_fast.zig");

fn wanted(only: ?[]const u8, name: []const u8) bool {
    const text = only orelse return true;
    return std.mem.indexOf(u8, name, text) != null;
}

/// The route probes, registered where the dsv41 registrations sat: their kernels join `kernels` in variant order.
pub const Routes = struct {
    routes: []dsv41_route.Route,
    made: usize = 0,
    a: std.mem.Allocator,

    /// Every route registration in name order: the two served kernels, then a control for each planted fault.
    const list = [_]struct { v: dsv41_route.Variant, name: []const u8 }{
        .{ .v = .{ .kind = .backbone }, .name = "metal dsv41 route backbone tf_dsv41_route_select" },
        .{ .v = .{ .kind = .drafter }, .name = "metal dsv41 route drafter tf_dsv41_route_select" },
        .{ .v = .{ .kind = .backbone, .ctl = 1 }, .name = "metal dsv41 route backbone control: a higher id wins a tie" },
        .{ .v = .{ .kind = .drafter, .ctl = 1 }, .name = "metal dsv41 route drafter control: a higher id wins a tie" },
        .{ .v = .{ .kind = .backbone, .ctl = 2 }, .name = "metal dsv41 route backbone control: a NaN key wins" },
        .{ .v = .{ .kind = .drafter, .ctl = 2 }, .name = "metal dsv41 route drafter control: a NaN key wins" },
        .{ .v = .{ .kind = .backbone, .ctl = 3 }, .name = "metal dsv41 route backbone control: the bias in the weight" },
        .{ .v = .{ .kind = .drafter, .ctl = 3 }, .name = "metal dsv41 route drafter control: the bias in the weight" },
        .{ .v = .{ .kind = .backbone, .ctl = 4 }, .name = "metal dsv41 route backbone control: a write past k" },
        .{ .v = .{ .kind = .drafter, .ctl = 4 }, .name = "metal dsv41 route drafter control: a write past k" },
        .{ .v = .{ .plan = .g1024 }, .name = "metal dsv41 route backbone plan tf_dsv41_route_gate_plan" },
        .{ .v = .{ .plan = .g1024, .ctl = 1 }, .name = "metal dsv41 route backbone plan control: a higher id wins a tie" },
        .{ .v = .{ .plan = .g1024, .ctl = 2 }, .name = "metal dsv41 route backbone plan control: a NaN key wins" },
        .{ .v = .{ .plan = .g1024, .ctl = 3 }, .name = "metal dsv41 route backbone plan control: the bias in the weight" },
        .{ .v = .{ .plan = .g1024, .ctl = 4 }, .name = "metal dsv41 route backbone plan control: a write past k" },
        .{ .v = .{ .kind = .drafter, .plan = .g1024 }, .name = "metal dsv41 route drafter plan tf_dsv41_route_gate_plan" },
        .{ .v = .{ .kind = .drafter, .plan = .g1024, .ctl = 1 }, .name = "metal dsv41 route drafter plan control: a higher id wins a tie" },
        .{ .v = .{ .kind = .drafter, .plan = .g1024, .ctl = 2 }, .name = "metal dsv41 route drafter plan control: a NaN key wins" },
        .{ .v = .{ .kind = .drafter, .plan = .g1024, .ctl = 3 }, .name = "metal dsv41 route drafter plan control: the bias in the weight" },
        .{ .v = .{ .kind = .drafter, .plan = .g1024, .ctl = 4 }, .name = "metal dsv41 route drafter plan control: a write past k" },
        .{ .v = .{ .plan = .g256 }, .name = "metal dsv41 route backbone plan 256 tf_dsv41_route_gate_plan_256" },
        .{ .v = .{ .plan = .g256, .ctl = 1 }, .name = "metal dsv41 route backbone plan 256 control: a higher id wins a tie" },
        .{ .v = .{ .plan = .g256, .ctl = 2 }, .name = "metal dsv41 route backbone plan 256 control: a NaN key wins" },
        .{ .v = .{ .plan = .g256, .ctl = 3 }, .name = "metal dsv41 route backbone plan 256 control: the bias in the weight" },
        .{ .v = .{ .plan = .g256, .ctl = 4 }, .name = "metal dsv41 route backbone plan 256 control: a write past k" },
        .{ .v = .{ .plan = .turbo }, .name = "metal dsv41 route backbone plan turbo tf_dsv41_route_gate_plan_turbo" },
        .{ .v = .{ .plan = .turbo, .ctl = 1 }, .name = "metal dsv41 route backbone plan turbo control: a higher id wins a tie" },
        .{ .v = .{ .plan = .turbo, .ctl = 2 }, .name = "metal dsv41 route backbone plan turbo control: a NaN key wins" },
        .{ .v = .{ .plan = .turbo, .ctl = 3 }, .name = "metal dsv41 route backbone plan turbo control: the bias in the weight" },
        .{ .v = .{ .plan = .turbo, .ctl = 4 }, .name = "metal dsv41 route backbone plan turbo control: a write past k" },
        .{ .v = .{ .kind = .drafter, .plan = .turbo }, .name = "metal dsv41 route drafter plan turbo tf_dsv41_route_gate_plan_turbo" },
        .{ .v = .{ .kind = .drafter, .plan = .turbo, .ctl = 1 }, .name = "metal dsv41 route drafter plan turbo control: a higher id wins a tie" },
        .{ .v = .{ .kind = .drafter, .plan = .turbo, .ctl = 2 }, .name = "metal dsv41 route drafter plan turbo control: a NaN key wins" },
        .{ .v = .{ .kind = .drafter, .plan = .turbo, .ctl = 3 }, .name = "metal dsv41 route drafter plan turbo control: the bias in the weight" },
        .{ .v = .{ .kind = .drafter, .plan = .turbo, .ctl = 4 }, .name = "metal dsv41 route drafter plan turbo control: a write past k" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !Routes {
        var r = Routes{ .routes = try a.alloc(dsv41_route.Route, list.len), .a = a };
        errdefer a.free(r.routes);
        errdefer for (r.routes[0..r.made]) |*p| p.deinit();
        for (list) |entry| {
            if (!wanted(only, entry.name)) continue;
            r.routes[r.made] = try dsv41_route.Route.init(a, device, queue, entry.v, entry.name);
            r.made += 1;
            try kernels.append(a, r.routes[r.made - 1].kernel());
        }
        return r;
    }

    pub fn destroy(r: *Routes) void {
        for (r.routes[0..r.made]) |*p| p.deinit();
        r.a.free(r.routes);
    }
};

/// Every dsv41 suite, created and destroyed in the order main held them.
pub const Suites = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    route_256: bool,
    fp8: *dsv41_fp8_rows.Suite,
    fp8_mma: *dsv41_fp8_mma.Suite,
    fp8_tile: *dsv41_fp8_tile.Suite,
    topk: *dsv41_topk512.Suite,
    topk_bounded: *dsv41_topk_bounded.Suite,
    cand: *dsv41_cand.Suite,
    attn: *dsv41_attn.Suite,
    csa2_sgmm: *dsv41_csa2_sgmm.Suite,
    csa2_nax: *dsv41_csa2_nax.Suite,
    dspark_attn: *dsv41_dspark_attn.Suite,
    experts: *dsv41_experts.Suite,
    xdec: *dsv41_xdec.Suite,
    x3: *dsv41_x3.Suite,
    xmma: *dsv41_xmma.Suite,
    ix: *dsv41_index.Suite,
    engram: *dsv41_engram.Suite,
    glue: *dsv41_glue.Suite,
    compress: *dsv41_compress.Suite,
    mv: *dsv41_mv.Suite,
    mv_mma: *dsv41_mv_mma.Suite,
    vision: *dsv41_vision.Suite,
    hc: *dsv41_hc.Suite,
    fold: *dsv41_fold.Suite,
    glue_tmp: *dsv41_glue_tmp.Suite,
    glue_tmp2: *dsv41_glue_tmp2.Suite,
    fused: *dsv41_fused.Suite,
    fused2: *dsv41_fused2.Suite,
    fused3: *dsv41_fused3.Suite,
    fused4: *dsv41_fused4.Suite,
    fused5: *dsv41_fused5.Suite,
    segs: *dsv41_segs.Suite,
    segs_ix: *dsv41_segs_ix.Suite,
    exl3_row: *dsv41_exl3_row.Suite,
    exl3_prefill: *dsv41_exl3_prefill.Suite,
    exl3_rows: *dsv41_exl3_rows.Suite,
    small_m: *small_m.Suite,
    exl3_fast: *dsv41_exl3_fast.Suite,
    exl3_fast_multi: *dsv41_exl3_fast_multi.Suite,
    exl3_tensorops: *dsv41_exl3_tensorops.Suite,
    exl3_tensorops_moe: *dsv41_exl3_tensorops_moe.Suite,
    exl3_fast_epi: *dsv41_exl3_fast_epi.Suite,
    exl3_ozaki: *dsv41_exl3_ozaki.Suite,
    exl3_ozaki_moe: *dsv41_exl3_ozaki_moe.Suite,
    exl3_ozaki_batch: *dsv41_exl3_ozaki_batch.Suite,
    exl3_fast_decode: *dsv41_exl3_fast_decode.Suite,
    exl3_exact: *dsv41_exl3_exact.Suite,
    gate_fast: *dsv41_gate_fast.Suite,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !Suites {
        const fp8 = try dsv41_fp8_rows.Suite.create(a, device, queue, kernels, only);
        errdefer fp8.destroy();
        const fp8_mma = try dsv41_fp8_mma.Suite.create(a, device, queue, kernels, only);
        errdefer fp8_mma.destroy();
        const fp8_tile = try dsv41_fp8_tile.Suite.create(a, device, queue, kernels, only);
        errdefer fp8_tile.destroy();
        const topk = try dsv41_topk512.Suite.create(a, device, queue, kernels, only);
        errdefer topk.destroy();
        const topk_bounded = try dsv41_topk_bounded.Suite.create(a, device, queue, kernels, only);
        errdefer topk_bounded.destroy();
        const cand = try dsv41_cand.Suite.create(a, device, queue, kernels, only);
        errdefer cand.destroy();
        const attn = try dsv41_attn.Suite.create(a, device, queue, kernels, only);
        errdefer attn.destroy();
        const csa2_sgmm = try dsv41_csa2_sgmm.Suite.create(a, device, queue, kernels, only);
        errdefer csa2_sgmm.destroy();
        const csa2_nax = try dsv41_csa2_nax.Suite.create(a, device, queue, kernels, only);
        errdefer csa2_nax.destroy();
        const dspark_attn = try dsv41_dspark_attn.Suite.create(a, device, queue, kernels, only);
        errdefer dspark_attn.destroy();
        const experts = try dsv41_experts.Suite.create(a, device, queue, kernels, only);
        errdefer experts.destroy();
        const xdec = try dsv41_xdec.Suite.create(a, device, queue, kernels, only);
        errdefer xdec.destroy();
        const x3 = try dsv41_x3.Suite.create(a, device, queue, kernels, only);
        errdefer x3.destroy();
        const xmma = try dsv41_xmma.Suite.create(a, device, queue, kernels, only);
        errdefer xmma.destroy();
        const ix = try dsv41_index.Suite.create(a, device, queue, kernels, only);
        errdefer ix.destroy();
        const engram = try dsv41_engram.Suite.create(a, device, queue, kernels, only);
        errdefer engram.destroy();
        const glue = try dsv41_glue.Suite.create(a, device, queue, kernels, only);
        errdefer glue.destroy();
        const compress = try dsv41_compress.Suite.create(a, device, queue, kernels, only);
        errdefer compress.destroy();
        const mv = try dsv41_mv.Suite.create(a, device, queue, kernels, only);
        errdefer mv.destroy();
        const mv_mma = try dsv41_mv_mma.Suite.create(a, device, queue, kernels, only);
        errdefer mv_mma.destroy();
        const vision = try dsv41_vision.Suite.create(a, device, queue, kernels, only);
        errdefer vision.destroy();
        const hc = try dsv41_hc.Suite.create(a, device, queue, kernels, only);
        errdefer hc.destroy();
        const fold = try dsv41_fold.Suite.create(a, device, queue, kernels, only);
        errdefer fold.destroy();
        const glue_tmp = try dsv41_glue_tmp.Suite.create(a, device, queue, kernels, only);
        errdefer glue_tmp.destroy();
        const fused = try dsv41_fused.Suite.create(a, device, queue, kernels, only);
        errdefer fused.destroy();
        const fused2 = try dsv41_fused2.Suite.create(a, device, queue, kernels, only);
        errdefer fused2.destroy();
        const fused3 = try dsv41_fused3.Suite.create(a, device, queue, kernels, only);
        errdefer fused3.destroy();
        const fused4 = try dsv41_fused4.Suite.create(a, device, queue, kernels, only);
        errdefer fused4.destroy();
        const fused5 = try dsv41_fused5.Suite.create(a, device, queue, kernels, only);
        errdefer fused5.destroy();
        const glue_tmp2 = try dsv41_glue_tmp2.Suite.create(a, device, queue, kernels, only);
        errdefer glue_tmp2.destroy();
        const segs = try dsv41_segs.Suite.create(a, device, queue, kernels, only);
        errdefer segs.destroy();
        const segs_ix = try dsv41_segs_ix.Suite.create(a, device, queue, kernels, only);
        errdefer segs_ix.destroy();
        const exl3_row = try dsv41_exl3_row.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_row.destroy();
        const exl3_prefill = try dsv41_exl3_prefill.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_prefill.destroy();
        const small = try small_m.Suite.create(a, device, queue, kernels, only);
        errdefer small.destroy();
        const exl3_rows = try dsv41_exl3_rows.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_rows.destroy();
        const exl3_fast = try dsv41_exl3_fast.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_fast.destroy();
        const exl3_fast_multi = try dsv41_exl3_fast_multi.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_fast_multi.destroy();
        const exl3_tensorops = try dsv41_exl3_tensorops.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_tensorops.destroy();
        const exl3_tensorops_moe = try dsv41_exl3_tensorops_moe.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_tensorops_moe.destroy();
        const exl3_fast_epi = try dsv41_exl3_fast_epi.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_fast_epi.destroy();
        const exl3_ozaki = try dsv41_exl3_ozaki.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_ozaki.destroy();
        const exl3_ozaki_moe = try dsv41_exl3_ozaki_moe.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_ozaki_moe.destroy();
        const exl3_ozaki_batch = try dsv41_exl3_ozaki_batch.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_ozaki_batch.destroy();
        const exl3_fast_decode = try dsv41_exl3_fast_decode.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_fast_decode.destroy();
        const exl3_exact = try dsv41_exl3_exact.Suite.create(a, device, queue, kernels, only);
        errdefer exl3_exact.destroy();
        const gate_fast = try dsv41_gate_fast.Suite.create(a, device, queue, kernels, only);
        errdefer gate_fast.destroy();
        return .{ .a = a, .device = device, .queue = queue, .route_256 = wanted(only, "metal dsv41 route backbone plan 256 tf_dsv41_route_gate_plan_256"), .fp8 = fp8, .fp8_mma = fp8_mma, .fp8_tile = fp8_tile, .topk = topk, .topk_bounded = topk_bounded, .cand = cand, .attn = attn, .csa2_sgmm = csa2_sgmm, .csa2_nax = csa2_nax, .dspark_attn = dspark_attn, .experts = experts, .xdec = xdec, .x3 = x3, .xmma = xmma, .ix = ix, .engram = engram, .glue = glue, .compress = compress, .mv = mv, .mv_mma = mv_mma, .vision = vision, .hc = hc, .fold = fold, .glue_tmp = glue_tmp, .fused = fused, .fused2 = fused2, .fused3 = fused3, .fused4 = fused4, .fused5 = fused5, .glue_tmp2 = glue_tmp2, .segs = segs, .segs_ix = segs_ix, .exl3_row = exl3_row, .exl3_prefill = exl3_prefill, .exl3_rows = exl3_rows, .small_m = small, .exl3_fast = exl3_fast, .exl3_fast_multi = exl3_fast_multi, .exl3_tensorops = exl3_tensorops, .exl3_tensorops_moe = exl3_tensorops_moe, .exl3_ozaki = exl3_ozaki, .exl3_ozaki_moe = exl3_ozaki_moe, .exl3_ozaki_batch = exl3_ozaki_batch, .exl3_fast_decode = exl3_fast_decode, .exl3_exact = exl3_exact, .exl3_fast_epi = exl3_fast_epi, .gate_fast = gate_fast };
    }

    pub fn destroy(s: *Suites) void {
        s.gate_fast.destroy();
        s.exl3_exact.destroy();
        s.exl3_fast_decode.destroy();
        s.exl3_ozaki_batch.destroy();
        s.exl3_ozaki_moe.destroy();
        s.exl3_ozaki.destroy();
        s.exl3_fast_epi.destroy();
        s.exl3_fast_multi.destroy();
        s.exl3_fast.destroy();
        s.small_m.destroy();
        s.exl3_tensorops.destroy();
        s.exl3_tensorops_moe.destroy();
        s.exl3_rows.destroy();
        s.exl3_prefill.destroy();
        s.exl3_row.destroy();
        s.segs_ix.destroy();
        s.segs.destroy();
        s.glue_tmp2.destroy();
        s.fused5.destroy();
        s.fused4.destroy();
        s.fused3.destroy();
        s.fused2.destroy();
        s.fused.destroy();
        s.glue_tmp.destroy();
        s.fold.destroy();
        s.hc.destroy();
        s.mv_mma.destroy();
        s.mv.destroy();
        s.vision.destroy();
        s.compress.destroy();
        s.glue.destroy();
        s.engram.destroy();
        s.ix.destroy();
        s.xmma.destroy();
        s.x3.destroy();
        s.xdec.destroy();
        s.experts.destroy();
        s.dspark_attn.destroy();
        s.csa2_nax.destroy();
        s.csa2_sgmm.destroy();
        s.attn.destroy();
        s.cand.destroy();
        s.topk_bounded.destroy();
        s.topk.destroy();
        s.fp8_tile.destroy();
        s.fp8_mma.destroy();
        s.fp8.destroy();
    }

    /// The dsv41 gates after runAll: equality, invariance and accuracy probes, and timings when asked for.
    pub fn gates(s: *Suites, io: std.Io, seed: u64, t: *g.Tally) !void {
        if (s.route_256) {
            t.failed += try dsv41_route.equality(s.a, s.device, s.queue, io, seed, std.c.getenv("TF_DSV41_TIME") != null);
        }
        if (s.experts.probes.items.len > 0) t.failed += try s.experts.pipeline(seed);
        if (s.x3.probes.items.len > 0) t.failed += try s.x3.lane(seed);
        if (std.c.getenv("TF_DSV41_EXPERTS_TIME") != null) try s.experts.timing(io);
        if (s.xmma.probes.items.len > 0) t.failed += try s.xmma.equality(seed);
        if (std.c.getenv("TF_DSV41_XMMA_TIME") != null) try s.xmma.timing(io);
        t.failed += try s.fp8.invariance(seed);
        if (std.c.getenv("TF_DSV41_TIME") != null) try s.fp8.timing(io);
        t.failed += try s.fp8_mma.invariance(seed);
        t.failed += try s.fp8_mma.accuracy(seed);
        if (std.c.getenv("TF_DSV41_TIME") != null) try s.fp8_mma.timing(io);
        t.failed += try s.fp8_tile.equality(seed);
        t.failed += try s.topk.invariance(seed);
        if (std.c.getenv("TF_DSV41_TIME") != null) try s.topk.timing(io);
        t.failed += try s.cand.invariance(seed);
        t.failed += try s.cand.equality(seed);
        if (std.c.getenv("TF_DSV41_TIME") != null) try s.cand.timing(io);
        try s.attn.invariance(io, seed, t);
        if (std.c.getenv("TF_DSV41_TIME") != null) try s.attn.timing(io);
        try s.csa2_sgmm.segsParity(seed, t);
        try s.csa2_sgmm.rowsParity(seed, t);
        try s.csa2_nax.oqParity(seed, t);
        if (std.c.getenv("TF_DSV41_TIME") != null) try s.csa2_sgmm.timing(io);
        t.failed += try s.ix.invariance(seed);
        t.failed += try s.engram.invariance(seed);
        t.failed += try s.glue.invariance(seed);
        if (s.mv.probes.items.len > 0) {
            t.failed += try s.mv.invariance(seed);
            t.failed += try s.mv.equality(seed);
            t.failed += try s.mv.head(io, seed, std.c.getenv("TF_DSV41_TIME") != null);
        }
        if (s.mv_mma.probes.items.len > 0) {
            t.failed += try s.mv_mma.invariance(seed);
            t.failed += try s.mv_mma.equality(seed);
            if (std.c.getenv("TF_DSV41_TIME") != null) try s.mv_mma.timing(io);
        }
        t.failed += try s.glue.tables();
        t.failed += try s.vision.invariance(seed);
        t.failed += try s.compress.invariance(seed);
        t.failed += try s.compress.equality(seed);
        t.failed += try s.hc.invariance(seed);
        t.failed += try s.fold.invariance(seed);
        t.failed += try s.glue_tmp.invariance(seed);
        t.failed += try s.glue_tmp.bounds(seed);
        t.failed += try s.glue_tmp2.invariance(seed);
        t.failed += try s.fused.invariance(seed);
        t.failed += try s.fused3.invariance(seed);
        t.failed += try s.fused4.invariance(seed);
        t.failed += try s.fused5.invariance(seed);
        if (std.c.getenv("TF_DSV41_TIME") != null) try s.ix.timing(io);
        t.failed += try s.segs.layout();
        t.failed += try s.segs.base(seed);
        t.failed += try s.segs_ix.base(seed);
    }
};

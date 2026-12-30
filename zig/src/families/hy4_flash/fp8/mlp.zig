//! Hy4-flash's MLP sublayer on one rank: post_attention_layernorm, the dense FFN or the LatentMoE, the all-reduce seam.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const partition = @import("partition.zig");
const weights = @import("weights.zig");
const names = @import("../fp8_weights.zig");
pub const cuda_rows = @import("../rows_cuda.zig");
const cuda_route = @import("../route_cuda.zig");
const cuda_prof = @import("prof.zig");
const exl3_mod = @import("exl3.zig");
const fitq2_mod = @import("fitq2.zig");

const Config = config.Config;
const grouped = cuda.grouped;
const experts = cuda.experts;
const qmmf = cuda.qmmf;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;

/// The shared operators the sublayer launches; nothing of the family's own.
pub const Kernels = struct {
    lane: qmmf.Lane,
    fp8x: experts.Fp8Experts,
    fp4x: ?experts.Nvfp4Experts = null, // an NVFP4 build's routed experts; loaded for that build only
    bf16x: ?experts.Bf16Experts = null, // a lossless BF16 build's routed experts; loaded for that build only
    exl3x: ?cuda.exl3_experts.Experts = null, // an EXL3 build's routed experts; loaded for that build only
    fq2: ?fitq2_mod.Kernels = null, // a FITQ 2.0 build's routed experts; loaded for that build only
    plan_mod: cuda.Module, // experts.cu: the plan kernels
    router: grouped.Router,
    norms: cuda.norms.Norms,
    moe: cuda.moe_glue.MoeGlue,
    route: cuda_route.Route,
    dense: cuda.dense_rows.DenseRows,
    rows: cuda_rows.Rows, // the router (and lm_head) at 5 or more rows, dense's bits
    act: cuda.act_rows.ActRows,
    sum: cuda.rank_scatter.RankScatter,

    pub fn load(ctx: *const cuda.Context, stored: names.Stored) !Kernels {
        const d = ctx.d;
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var k: Kernels = undefined;
        k.fp4x = null;
        k.bf16x = null;
        k.exl3x = null;
        k.fq2 = null;
        k.lane = try qmmf.Lane.load(d, (try ctx.capability()) / 10);
        errdefer k.lane.unload();
        try k.lane.loadPrompt(d);
        k.fp8x = try experts.Fp8Experts.load(d, @intCast(try ctx.attribute(.multiprocessor_count)));
        errdefer k.fp8x.unload();
        k.plan_mod = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer k.plan_mod.unload();
        k.router = try grouped.Router.resolve(k.plan_mod);
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.moe = try cuda.moe_glue.MoeGlue.load(d);
        errdefer k.moe.unload();
        k.route = try cuda_route.Route.load(d);
        errdefer k.route.unload();
        k.dense = try cuda.dense_rows.DenseRows.load(d);
        errdefer k.dense.unload();
        k.rows = try cuda_rows.Rows.load(d);
        errdefer k.rows.unload();
        k.act = try cuda.act_rows.ActRows.load(d);
        errdefer k.act.unload();
        k.sum = try cuda.rank_scatter.RankScatter.load(d);
        errdefer k.sum.unload();
        const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
        if (stored == .nvfp4 or stored == .radix41) k.fp4x = try experts.Nvfp4Experts.load(d, sms);
        errdefer if (k.fp4x) |*x| x.unload();
        if (stored == .bf16) k.bf16x = try experts.Bf16Experts.load(d, sms);
        errdefer if (k.bf16x) |*x| x.unload();
        if (stored == .exl3) {
            var ex = try cuda.exl3_experts.Experts.load(d);
            errdefer ex.unload();
            try ex.loadItemKernels();
            k.exl3x = ex;
        }
        errdefer if (k.exl3x) |*x| x.unload();
        if (stored == .fitq2) k.fq2 = try fitq2_mod.Kernels.load(d);
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.fq2) |*x| x.unload();
        if (k.exl3x) |*x| x.unload();
        if (k.bf16x) |*x| x.unload();
        if (k.fp4x) |*x| x.unload();
        k.sum.unload();
        k.act.unload();
        k.rows.unload();
        k.dense.unload();
        k.route.unload();
        k.moe.unload();
        k.norms.unload();
        k.plan_mod.unload();
        k.fp8x.unload();
        k.lane.unload();
        k.* = undefined;
    }
};

/// Device scratch for calls of up to `rows` rows at any world 1, 2 or 4 (sized by world 1's widths).
pub const Scratch = struct {
    gpa: std.mem.Allocator,
    rows: usize,
    bufs: std.ArrayList(DeviceBuffer) = .empty,
    gu: u64 = 0, // bf16 [rows, 2 x FFN width]: gate then up
    act: u64 = 0, // bf16 [rows, FFN width] or [pairs, expert width]
    logits: u64 = 0, // fp32 [rows, experts]
    picks: u64 = 0, // int32 [rows, top_k]
    wts: u64 = 0, // fp32 [rows, top_k]: normalized, scaled
    plan: grouped.Plan = undefined,
    latent: u64 = 0, // bf16 [rows, latent]: routed_expert_down_proj's rows
    y: u64 = 0, // fp32 [pairs, latent]: each pick's expert output
    comb: u64 = 0, // bf16 [rows, latent]: the picks' weighted sum
    two: u64 = 0, // fp32 [2, rows, hidden]: the routed and shared partials
    part: u64 = 0, // the lane's slice partials
    exl3_sc: ?exl3_mod.Scratch = null,
    fq2_sc: ?fitq2_mod.Scratch = null,

    fn alloc(x: *Scratch, d: *const cuda.Driver, len: usize) !u64 {
        var b = try DeviceBuffer.alloc(d, @max(len, 16));
        errdefer b.free();
        try x.bufs.append(x.gpa, b);
        return b.ptr;
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, lane: *const qmmf.Lane, c: Config, rows: usize) !Scratch {
        return initStored(gpa, d, lane, c, rows, .fp8);
    }

    pub fn initStored(gpa: std.mem.Allocator, d: *const cuda.Driver, lane: *const qmmf.Lane, c: Config, rows: usize, stored: names.Stored) !Scratch {
        var x: Scratch = .{ .gpa = gpa, .rows = rows };
        errdefer x.deinit();
        const pairs = rows * c.top_k;
        const widest = @max(c.dense_width, c.shared_width);
        const wide = pairs > grouped.small;
        const items = @max(grouped.maxItems(pairs, c.experts + 1, 16), grouped.maxItems(pairs, c.experts, experts.promptTile(.fp8g)));
        x.gu = try x.alloc(d, rows * 2 * widest * 2);
        x.act = try x.alloc(d, @max(rows * widest, pairs * c.expert_width) * 2);
        x.logits = try x.alloc(d, rows * c.experts * 4);
        x.picks = try x.alloc(d, pairs * 4);
        x.wts = try x.alloc(d, pairs * 4);
        x.plan = .{
            .members = try x.alloc(d, pairs * 4),
            .items = try x.alloc(d, items * 12),
            .counts = try x.alloc(d, 8),
            .rank = try x.alloc(d, (if (wide) pairs else 1) * 4),
            .hist = try x.alloc(d, (if (wide) (pairs + grouped.small - 1) / grouped.small * (c.experts + 1) else 1) * 4),
        };
        x.latent = try x.alloc(d, rows * c.latent * 2);
        x.y = try x.alloc(d, pairs * c.latent * 4);
        x.comb = try x.alloc(d, rows * c.latent * 2);
        x.two = try x.alloc(d, 2 * rows * c.hidden * 4);
        x.part = try x.alloc(d, try partBytes(lane, c, rows));
        if (stored == .exl3) x.exl3_sc = try exl3_mod.Scratch.init(d, rows, c.top_k, c.experts, c.latent, c.expert_width);
        if (stored == .fitq2) x.fq2_sc = try fitq2_mod.Scratch.init(d, rows, c.top_k, c.experts, c.latent, c.expert_width);
        return x;
    }

    pub fn deinit(x: *Scratch) void {
        if (x.fq2_sc) |*s| s.deinit();
        if (x.exl3_sc) |*s| s.deinit();
        for (x.bufs.items) |*b| b.free();
        x.bufs.deinit(x.gpa);
        x.* = undefined;
    }
};

/// The most slice partials any of the sublayer's lane calls needs, at every world and every row count up to `rows`.
fn partBytes(lane: *const qmmf.Lane, c: Config, rows: usize) !usize {
    var most: usize = 0;
    for ([_]usize{ 1, 2, 4 }) |world| {
        const dw = (try partition.ffn(c.dense_width, 0, world)).len;
        const sw = (try partition.ffn(c.shared_width, 0, world)).len;
        const shapes = [_][2]usize{ .{ 2 * dw, c.hidden }, .{ c.hidden, dw }, .{ 2 * sw, c.hidden }, .{ c.hidden, sw }, .{ c.latent, c.hidden }, .{ c.latent + 2 * sw, c.hidden }, .{ c.latent / 2 + 2 * sw, c.hidden }, .{ c.hidden, c.latent }, .{ c.experts, c.hidden } };
        for (shapes) |nk| {
            const w = cuda.modelopt.bf16Weight(0, nk[0], nk[1]);
            const f8 = cuda.fp8.weight(0, 0, nk[0], nk[1]);
            var m: usize = 1;
            while (m <= rows) : (m = if (m < 64) m + 1 else m * 2) {
                most = @max(most, lane.partBytes(m, w));
                most = @max(most, lane.partBytes(m, f8));
            }
            most = @max(most, lane.partBytes(rows, w));
            most = @max(most, lane.partBytes(rows, f8));
        }
    }
    return most;
}

/// post_attention_layernorm on `x` bf16 [rows, hidden] as HYV4FlashRMSNorm rounds: bf16(w bf16(x inv)); replicated.
pub fn norm(k: *const Kernels, s: Stream, c: Config, m: weights.Mlp, x: u64, out: u64, rows: usize) !void {
    try k.norms.addRmsTail(s, x, null, m.norm, 0, out, null, rows, c.hidden, c.eps, .{ .round = true });
}

pub const ShardedComm = struct {
    ctx: *anyopaque,
    rank: u32 = 0,
    gather_bf16: ?*const fn (ctx: *anyopaque, s: Stream, send: u64, recv: u64, count_bf16: usize) anyerror!void = null,
    exchange_f32: ?*const fn (ctx: *anyopaque, s: Stream, send: u64, recv: u64, count_f32: usize) anyerror!void = null,
};

/// A rank's share of the MLP on normed rows `x` (fp32 [rows, hidden] partial sums); `prompt` selects 64-pair items.
pub fn partial(k: *const Kernels, s: Stream, c: Config, m: weights.Mlp, x_: *const Scratch, x: u64, out: u64, rows: usize, prompt: bool) !void {
    return partialProf(k, s, c, m, x_, x, out, rows, prompt, null, null);
}

pub fn partialProf(k: *const Kernels, s: Stream, c: Config, m: weights.Mlp, x_: *const Scratch, x: u64, out: u64, rows: usize, prompt: bool, prof: ?*cuda_prof.Prof, comm: ?ShardedComm) !void {
    if (rows > x_.rows) return error.TooManyRows;
    switch (m.body) {
        .dense => |f| try ffn(k, s, c, f, x_, x, out, rows, prof),
        .moe => |e| try moe(k, s, c, e, x_, x, out, rows, prompt, prof, comm),
    }
}

/// gate and up in one call (NVFP4: one each), bf16(silu(gate) up), then down's fp32 sums over the rank's inputs.
fn ffn(k: *const Kernels, s: Stream, c: Config, f: weights.Ffn, x_: *const Scratch, x: u64, out: u64, rows: usize, prof: ?*cuda_prof.Prof) !void {
    if (f.up) |up| {
        const u = x_.gu + rows * f.width * 2;
        try k.lane.matmul(s, x, c.hidden, rows, f.gate_up, x_.gu, x_.part);
        try k.lane.matmul(s, x, c.hidden, rows, up, u, x_.part);
        try k.act.swiglu(s, x_.gu, f.width, u, f.width, x_.act, null, rows, f.width);
    } else {
        try k.lane.matmul(s, x, c.hidden, rows, f.gate_up, x_.gu, x_.part);
        try k.act.swiglu(s, x_.gu, 2 * f.width, x_.gu + 2 * f.width, 2 * f.width, x_.act, null, rows, f.width);
    }
    try k.lane.matmulF32(s, x_.act, f.width, rows, f.down, out, x_.part);
    if (prof) |p| p.mark(s, .l0_ffn);
}

/// Runs fp32 router, fused `[latent_down, shared.gate, shared.up]`, routed experts, `latent_up`, and shared down.
fn moe(k: *const Kernels, s: Stream, c: Config, e: weights.Moe, x_: *const Scratch, x: u64, out: u64, rows: usize, prompt: bool, prof: ?*cuda_prof.Prof, comm: ?ShardedComm) !void {
    const pairs = rows * c.top_k;
    // Tensor-core router GEMM across all widths (SK = 4 invariant for R = 1..4096: zero R=64 resumed==fresh seam).
    try k.lane.matmulF32(s, x, c.hidden, rows, e.router_q, x_.logits, x_.part);
    const is_ep_quant = (e.exl3 != null or e.fitq2 != null);
    const tile: usize = if (prompt) experts.promptTile(e.experts.format) else 16;
    if (!is_ep_quant and rows == 1 and tile == 16 and cuda_route.serves(c.experts, c.top_k, c.norm_topk)) {
        try k.route.topkPlan1(s, x_.logits, e.bias, c.routed_scale, x_.picks, x_.wts, x_.plan.members, x_.plan.items, x_.plan.counts);
    } else {
        const route: cuda.moe_glue.Route = .{ .experts = c.experts, .topk = c.top_k, .shared = false, .normalize = c.norm_topk, .scale = c.routed_scale, .score = true };
        if (cuda_route.serves(c.experts, c.top_k, c.norm_topk)) try k.route.topk(s, x_.logits, e.bias, c.routed_scale, x_.picks, x_.wts, rows) else try k.moe.topk(s, x_.logits, e.bias, route, x_.picks, x_.wts, rows);
        if (!is_ep_quant) try k.router.route(s, x_.picks, pairs, c.experts, tile, x_.plan);
    }
    if (prof) |p| {
        p.mark(s, .moe_route);
        p.recordMoeItems(s, x_.plan.counts);
    }
    const sw = e.shared_width;
    const use_half_ds = rows <= 64 and e.down_shared_part != null and comm != null and comm.?.gather_bf16 != null;
    const ld_local = if (use_half_ds) c.latent / e.ld_shards else c.latent;
    const ds_stride = ld_local + 2 * sw;
    var up_x: u64 = x_.gu;
    var up_stride: usize = ds_stride;
    // the shared expert's gate and up rows: in the stack after latent_down, or (NVFP4) [rows, sw] each in `gu`
    var sg: u64 = x_.gu + ld_local * 2;
    var su: u64 = x_.gu + (ld_local + sw) * 2;
    var s_stride: usize = ds_stride;
    if (e.shared_gate) |gate| {
        try k.lane.matmul(s, x, c.hidden, rows, e.down_shared, x_.latent, x_.part);
        sg = x_.gu;
        su = x_.gu + rows * sw * 2;
        s_stride = sw;
        try k.lane.matmul(s, x, c.hidden, rows, gate, sg, x_.part);
        try k.lane.matmul(s, x, c.hidden, rows, e.shared_up.?, su, x_.part);
        up_x = x_.latent;
        up_stride = c.latent;
    } else if (use_half_ds) {
        const cm = comm.?;
        try k.lane.matmul(s, x, c.hidden, rows, e.down_shared_part.?, x_.gu, x_.part);
        if (rows == 1) {
            try cm.gather_bf16.?(cm.ctx, s, x_.gu, x_.latent, ld_local);
        } else {
            try k.rows.sliceBf16(s, x_.gu, ds_stride, x_.comb, ld_local, rows);
            try cm.gather_bf16.?(cm.ctx, s, x_.comb, x_.act, rows * ld_local);
            if (e.ld_shards == 2) try k.rows.interleave2Bf16(s, x_.act, x_.latent, ld_local, rows) else try k.rows.interleaveBf16(s, x_.act, x_.latent, ld_local, rows, e.ld_shards, 0);
        }
        up_x = x_.latent;
        up_stride = c.latent;
    } else {
        try k.lane.matmul(s, x, c.hidden, rows, e.down_shared, x_.gu, x_.part);
    }
    if (prof) |p| p.mark(s, .moe_ds);
    if (e.exl3) |ex| {
        const ex_k = if (k.exl3x) |*x3| x3 else return error.FormatNotLoaded;
        const ex_sc = x_.exl3_sc orelse return error.FormatNotLoaded;
        var r0: usize = 0;
        while (r0 < rows) : (r0 += exl3_mod.chunk_rows) {
            const rn = @min(exl3_mod.chunk_rows, rows - r0);
            const pk = x_.picks + r0 * c.top_k * 4;
            const wt = x_.wts + r0 * c.top_k * 4;
            try exl3_mod.forwardChunk(ex_k, &k.router, &k.rows, s, ex, ex_sc, x_.plan, up_x + r0 * up_stride * 2, up_stride, pk, x_.y, rn, c.top_k);
            try k.rows.combineLocalF32(s, x_.y, pk, wt, x_.comb + r0 * c.latent * 2, rn, c.latent, c.top_k, ex.e_lo, ex.e_lo + ex.exl3.experts);
        }
        if (prof) |p| p.mark(s, .moe_comb);
    } else if (e.fitq2) |fq| {
        const fq_k = if (k.fq2) |*f2| f2 else return error.FormatNotLoaded;
        const fq_sc = x_.fq2_sc orelse return error.FormatNotLoaded;
        var r0: usize = 0;
        while (r0 < rows) : (r0 += fitq2_mod.chunk_rows) {
            const rn = @min(fitq2_mod.chunk_rows, rows - r0);
            const pk = x_.picks + r0 * c.top_k * 4;
            const wt = x_.wts + r0 * c.top_k * 4;
            try fitq2_mod.forwardChunk(fq_k, s, fq, fq_sc, up_x + r0 * up_stride * 2, up_stride, pk, x_.y, rn, c.top_k);
            try k.rows.combineLocalF32(s, x_.y, pk, wt, x_.comb + r0 * c.latent * 2, rn, c.latent, c.top_k, fq.e_lo, fq.e_lo + fq.local_experts);
        }
        if (prof) |p| p.mark(s, .moe_comb);
    } else {
        const items = grouped.maxItems(pairs, c.experts, tile);
        const gx: experts.Grouped = .{ .fp8g = &k.fp8x, .nvfp4 = if (k.fp4x) |*f| f else null, .bf16 = if (k.bf16x) |*b| b else null };
        const up_in: experts.Rows = .{ .x = up_x, .stride = up_stride, .slots = c.top_k };
        const down_in: experts.Rows = .{ .x = x_.act, .stride = e.experts.width };
        if (prompt and e.experts.format == .nvfp4) {
            // NVFP4 prompt tiles use decode's sums (runFact) so verify keeps plain decode's bits; down stays fp32.
            const x4 = if (k.fp4x) |*f| f else return error.FormatNotLoaded;
            try x4.runFact(s, .up, up_in, e.experts, x_.plan, x_.act, items, -1);
            if (prof) |p| p.mark(s, .moe_exp_up);
            try x4.runFact(s, .down_f32, down_in, e.experts, x_.plan, x_.y, items, -1);
            if (prof) |p| p.mark(s, .moe_exp_dn);
        } else if (prompt) {
            try gx.prompt(s, .up, up_in, e.experts, x_.plan, x_.act, items, pairs, tile, -1);
            if (prof) |p| p.mark(s, .moe_exp_up);
            try gx.prompt(s, .down_f32, down_in, e.experts, x_.plan, x_.y, items, pairs, tile, -1);
            if (prof) |p| p.mark(s, .moe_exp_dn);
        } else {
            try gx.decode(s, .up, up_in, e.experts, x_.plan, x_.act, items, pairs, tile, -1);
            if (prof) |p| p.mark(s, .moe_exp_up);
            try gx.decode(s, .down_f32, down_in, e.experts, x_.plan, x_.y, items, pairs, tile, -1);
            if (prof) |p| p.mark(s, .moe_exp_dn);
        }
        try k.moe.combine(s, x_.y, .f32, x_.wts, x_.comb, .bf16, rows, c.top_k, c.latent);
        if (prof) |p| p.mark(s, .moe_comb);
    }
    // the routed rows back to hidden and the shared expert's share, each fp32; routed + shared is the partial
    const n = rows * c.hidden;
    try k.lane.matmulF32(s, x_.comb, c.latent, rows, e.latent_up, x_.two, x_.part);
    try k.act.swiglu(s, sg, s_stride, su, s_stride, x_.act, null, rows, sw);
    try k.lane.matmulF32(s, x_.act, sw, rows, e.shared_down, x_.two + n * 4, x_.part);
    try k.sum.rankSum(s, x_.two, x_.two, 2, 0, n, out);
    if (prof) |p| p.mark(s, .moe_lup);
}

/// After the all-reduce: the fp32 sums [rows, hidden] through post_fc2_norm or combine_output_norm into bf16.
pub fn finish(k: *const Kernels, s: Stream, c: Config, m: weights.Mlp, sum: u64, out: u64, rows: usize) !void {
    try k.norms.rms(s, sum, .f32, m.post_norm, out, .bf16, rows, c.hidden, c.eps);
}

/// The ranks' partials [world, rows, hidden] fp32 added in rank order (rank 0 first), as the all-reduce sums them.
pub fn rankSum(k: *const Kernels, s: Stream, partials: u64, world: usize, rows: usize, hidden: usize, out: u64) !void {
    try k.sum.rankSum(s, partials, partials, world, 0, rows * hidden, out);
}

test "every launcher compiles on a host without kernels" {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Kernels);
    std.testing.refAllDecls(Scratch);
    _ = cuda_rows;
}

//! A layer's MoE for one launch: the route, the routed MXFP4 experts, the shared FP8 expert and their join.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");

const Ctx = ctx_.Ctx;
const g = pipelines.glue;
const ex = pipelines.experts;
const f = pipelines.fused;
const cv = ctx_.cv;

/// A block's routed experts: count, picks a token and route kernel; `plan`: gate, route and plan as one launch.
pub const Shape = struct { experts: u32, topk: u32, route: mtl.Pipeline, plan: ?mtl.Pipeline = null, plan_256: ?mtl.Pipeline = null };

/// Where the MoE's output goes: hc_post of it with the residual streams `res` by `post` and `comb` into `out`.
pub const Join = struct { res: ctx_.Ref, post: ctx_.Ref, comb: ctx_.Ref, out: ctx_.Ref };

/// Next layer's attention pre-mix and RMSNorm weight for fused cross-layer combpost+prenorm.
pub const NextPre = struct { pre: ctx_.Ref, norm: ctx_.Ref, h: ?ctx_.Ref = null, hn: ?ctx_.Ref = null, hq: ?ctx_.Ref = null };

/// hn2 and hq2 [rows][hidden] through the routed and shared experts, joined and hc_post'ed into `j.out`.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, j: Join) !void {
    return encodeWith(x, e, w, .{ .experts = x.c.experts, .topk = x.c.topk, .route = x.p.route, .plan = x.p.gate_plan, .plan_256 = x.p.gate_plan_256 }, j, null);
}

/// The same for a block of another shape (a DSpark stage); `fin`: hc mixes whose sums ran beside the first wave.
pub fn encodeWith(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, sh: Shape, j: Join, fin: ?f.Mix) !void {
    return encodeFused(x, e, w, sh, j, fin, null);
}

/// `encodeWith` with optional fused next-layer prenorm folded into the trailing combpost dispatch.
pub fn encodeFused(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, sh: Shape, j: Join, fin: ?f.Mix, next: ?NextPre) !void {
    const c = x.c;
    if (sh.plan != null) try checkPlanTopk(sh.topk, c.topk);
    if (w.non_bos_bias != null and sh.plan != null) {
        var separate = sh;
        separate.plan = null;
        separate.plan_256 = null;
        return encodeFused(x, e, w, separate, j, fin, next);
    }
    if (w.oqh_experts) |mats| {
        const s = x.s;
        const R = x.rows;
        const H = c.hidden;
        const W = c.expert_width;
        const cl = @import("calls.zig");
        try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, H, sh.experts, true);
        try sharedUp(x, e, w, s.hn2);
        e.barrier();
        if (fin) |mix| f.mixFinish(&x.p.fused, e, mix, R);
        g.route(sh.route, e, @import("non_bos_guard.zig").decode(x, w), R, sh.topk, c.routed_scale);
        cl.swiglu(x.p, e, s.sg, s.su, s.sact, s.sactq, R * W, c.swiglu_limit);
        e.barrier();
        try sharedDown(x, e, w, s.sact);
        try pipelines.oqh.routed(x.p.oqh, e, mats, s.hn2, s.picks, s.wts, s.act, s.eout, s.yr, R, sh.topk, H, W, c.swiglu_limit);
        cl.join(x.p, e, s.yr, s.sout, s.mout, R * H);
        e.barrier();
        return cl.hcpost(x.p, e, s.mout, j.res, j.post, j.comb, j.out, R, H);
    }
    if (w.x3) |*m| return @import("moe_exl3.zig").encode(x, e, w, m, sh, j, fin);
    if (w.tfq6) |*m| return @import("moe_tfq6.zig").encode(x, e, w, m, sh, j, fin);
    const s = x.s;
    const gp = &x.p.glue;
    const R = x.rows;
    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const rt = @import("non_bos_guard.zig").decode(x, w);
    const table: ex.Ref = .{ .buf = w.table };
    if (sh.plan) |pp| {
        // the gate's logits, route and plan in one launch beside the shared FP8 w1 and w3 and act_quant(x)
        if (sh.plan_256 != null and sh.experts <= 512 and R <= 64) {
            g.gatePlan256(sh.plan_256.?, e, rt, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale);
        } else {
            g.gatePlan(pp, e, rt, s.plan, s.hn2, w.gate_w, s.sync, R, c.hidden, sh.experts, sh.topk, c.routed_scale);
        }
        try sharedUp(x, e, w, s.hq2);
        const use_xdec = x.p.xdec != null and pipelines.xdec.eligible(call);
        if (!use_xdec) ex.quant(&x.p.experts, e, cv(ex.Ref, s.hn2), cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), call);
        e.barrier();
        // gate/up (the route weight inside) beside the shared SwiGLU and the hc mixes; then down beside the shared w2
        if (fin) |m| f.mixFinish(&x.p.fused, e, m, R);
        f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
        ex.use(e, w.backing());
        if (use_xdec) {
            const xd = &x.p.xdec.?;
            pipelines.xdec.encodeUp(xd, e, cv(ex.Ref, s.hq2), table, route, cv(ex.Ref, s.act), call, c.swiglu_limit);
            e.barrier();
            try sharedDown(x, e, w, s.sactq);
            pipelines.xdec.encodeDown(xd, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
            e.barrier();
        } else {
            ex.upCoded(&x.p.experts, e, cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), table, route, cv(ex.Ref, s.act), call);
            e.barrier();
            try sharedDown(x, e, w, s.sactq);
            ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
            e.barrier();
        }
        return joinWith(x, e, sh, j, call, next);
    }
    // the gate's fp32 logits of the bf16 weight beside the shared expert's FP8 w1 and w3 on act_quant(x)
    try g.mv(gp, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    try sharedUp(x, e, w, s.hq2);
    e.barrier();
    if (fin) |m| f.mixFinish(&x.p.fused, e, m, R);
    // sqrt(softplus) + bias, top-k, weights times the route scale; the shared clamped SwiGLU and its act_quant
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
    f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
    e.barrier();
    // #11577: 805796615's plan and act_quant, then upCoded, then down beside the shared w2 (no xdec here)
    ex.use(e, w.backing());
    ex.plan(&x.p.experts, e, route, call);
    ex.quant(&x.p.experts, e, cv(ex.Ref, s.hn2), cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), call);
    e.barrier();
    ex.upCoded(&x.p.experts, e, cv(ex.Ref, s.xq), cv(ex.Ref, s.xqs), table, route, cv(ex.Ref, s.act), call);
    e.barrier();
    try sharedDown(x, e, w, s.sactq);
    ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
    e.barrier();
    joinWith(x, e, sh, j, call, next);
}

/// Kimi's combine, the join with the shared expert and hc_post in one launch.
pub fn join(x: *const Ctx, e: mtl.ComputeEncoder, sh: Shape, j: Join, call: ex.Call) void {
    joinWith(x, e, sh, j, call, null);
}

fn joinWith(x: *const Ctx, e: mtl.ComputeEncoder, sh: Shape, j: Join, call: ex.Call, next: ?NextPre) void {
    const s = x.s;
    const o = pipelines.fold;
    const r: o.Routed = .{ .out = cv(o.Ref, s.eout), .where = cv(o.Ref, s.plan[3]), .weights = cv(o.Ref, s.ones), .ids = cv(o.Ref, s.picks), .sum = cv(o.Ref, s.yr), .topk = sh.topk, .per_group = ex.perGroup(call) };
    if (next) |np| if (x.p.decode_fused) |*df| if (x.c.hidden <= 5120 and x.c.hidden % 32 == 0) {
        pipelines.decode_fused.combpostPrenorm(df, e, r, s.sout, s.mout, j.res, j.post, j.comb, j.out, np.pre, np.norm, np.h orelse s.h, np.hn orelse s.hn, np.hq orelse s.hq, x.rows, x.c.hidden, x.c.eps);
        return;
    };
    if (x.p.decode_turbo) |*dt| if (x.c.hidden % 4 == 0) {
        pipelines.decode_turbo.combpost(dt, e, r, cv(o.Ref, s.sout), cv(o.Ref, s.mout), cv(o.Ref, j.res), cv(o.Ref, j.post), cv(o.Ref, j.comb), cv(o.Ref, j.out), x.rows, x.c.hidden);
        return;
    };
    o.combpost(&x.p.fold, e, r, cv(o.Ref, s.sout), cv(o.Ref, s.mout), cv(o.Ref, j.res), cv(o.Ref, j.post), cv(o.Ref, j.comb), cv(o.Ref, j.out), x.rows, x.c.hidden);
}

/// The shared expert's w2 of its SwiGLU `in` into sout, in the wave of the routed down (join reads sout after it).
fn sharedDown(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, in: ctx_.Ref) !void {
    try x.proj(e, in, w.shared[1], x.s.sout, false);
}

/// The shared expert's w1 and w3 on one input: one dispatch of two launches when both live in the same buffers.
pub fn sharedUp(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, in: ctx_.Ref) !void {
    const s = x.s;
    const w1 = w.shared[0];
    const w3 = w.shared[2];
    if (w1.mxfp8 or w3.mxfp8 or w1.oqh != null or w1.w.buf.id != w3.w.buf.id or w1.s.buf.id != w3.s.buf.id) {
        try x.proj(e, in, w1, s.sg, false);
        return x.proj(e, in, w3, s.su, false);
    }
    const d = struct {
        fn of(a: ctx_.Ref, b: ctx_.Ref) i64 {
            return @as(i64, @intCast(b.off)) - @as(i64, @intCast(a.off));
        }
    };
    try x.projBatch(e, in, w1, s.sg, false, .{ .n = 2, .ws = d.of(w1.w, w3.w), .ss = d.of(w1.s, w3.s), .ys = d.of(s.sg, s.su) });
}

/// The fused route kernels are compiled with TF_DSV41_TOPK equal to the config's topk.
pub fn checkPlanTopk(topk: u32, compiled_topk: u32) !void {
    if (topk > compiled_topk) return error.BadRouteTopk;
}

test "fused route accepts the published Flash topk and refuses a larger count" {
    const Config = @import("dsv41").config.Config;
    const c: Config = .{};
    try std.testing.expectEqual(@as(u32, 6), c.topk);
    try checkPlanTopk(c.topk, c.topk);
    try checkPlanTopk(c.dspark_topk, c.topk);
    try std.testing.expectError(error.BadRouteTopk, checkPlanTopk(c.topk + 1, c.topk));
    var x: Ctx = undefined;
    x.c = &c;
    try std.testing.expectError(error.BadRouteTopk, encodeWith(&x, undefined, undefined, .{
        .experts = c.experts,
        .topk = c.topk + 1,
        .route = undefined,
        .plan = .{ .id = @ptrFromInt(1) },
    }, undefined, null));
}

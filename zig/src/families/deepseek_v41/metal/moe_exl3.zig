//! DeepSeek-V4.1 EXL3 MoE: fast Metal 3.2 indirect MoE + epilogues + gate_fast, or exact TwoSum fallback.
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const moe = @import("moe.zig");

const Ctx = ctx_.Ctx;
const g = pipelines.glue;
const ex = pipelines.experts;
const f = pipelines.fused;
const lane = pipelines.exl3;
const gf = pipelines.gate_fast;
const cv = ctx_.cv;

/// moe.zig's `encodeWith` on the trellises: each expert reads act_quant(x), as the shared FP8 expert does.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, m: *const weights.X3, sh: moe.Shape, j: moe.Join, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    const rt: g.Route = .{ .logits = s.logits, .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = s.image, .picks = s.picks, .weights = s.wts };

    if (p.fast) |*fp| {
        const scratch_len = s.x3.buf.length() -| s.x3.off;
        const use_nax = p.nax_moe != null and m.expert_kind != null and lane.canNaxExperts(m.experts, c.hidden, c.expert_width, sh.topk, R, scratch_len);
        if (use_nax and p.nax != null) {
            ex.use(e, w.backing());
            if (try lane.tryOverlappedMoeNax(fp, &p.nax.?, &p.nax_moe.?, p.gate_up.swiglu, &p.nax_map, &x.p.gate_fast, &x.p.fused, e, .{
                .shared = m.m.shared,
                .experts = m.experts,
                .kind = m.expert_kind.?,
                .hn2 = s.hn2,
                .hq2 = s.hq2,
                .gate_w = w.gate_w,
                .logits = s.logits,
                .sact = s.sact,
                .sactq = s.sactq,
                .sout = s.sout,
                .mout = s.mout,
                .scratch = s.x3,
                .rt = rt,
                .route_pipe = sh.route,
                .route_exl3_pipe = if (sh.experts == c.experts and sh.topk == c.topk) x.p.route_exl3 else null,
                .fin = fin,
                .hc = .{ .res = j.res, .post = j.post, .comb = j.comb, .out = j.out },
                .rows = R,
                .hidden = c.hidden,
                .expert_width = c.expert_width,
                .num_experts = sh.experts,
                .topk = sh.topk,
                .routed_scale = c.routed_scale,
                .limit = c.swiglu_limit,
            })) {
                return;
            }
        }
        if (use_nax or lane.canFastExperts(m.experts, c.hidden, c.expert_width, sh.topk, R)) {
            gf.encode(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), .{
                .rows = R,
                .k = c.hidden,
                .n = sh.experts,
                .x_stride = c.hidden,
                .bf16_w = 1,
            });
            if (p.fast_decode != null and R <= 8) {
                // the opt-in decode: the shared expert and the routed experts in six overlapped stages, one launch
                if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
                g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
                e.barrier();
                ex.use(e, w.backing());
                lane.moeFastDecode(p, e, m.m.shared[0], m.m.shared[2], m.m.shared[1], m.experts, s.hq2, s.picks, s.wts, s.sact, s.sactq, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit) catch |err| switch (err) {
                    error.ScratchTooSmall, error.UnsupportedExl3FastDecode => {
                        try lane.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
                        try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
                        if (use_nax) {
                            try lane.expertsNax(fp, &p.nax_moe.?, m.expert_kind.?, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true);
                        } else {
                            try lane.expertsFast(fp, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true);
                        }
                    },
                    else => return err,
                };
            } else {
                try lane.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
                if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
                g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
                e.barrier();
                try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
                ex.use(e, w.backing());
                if (use_nax) {
                    try lane.expertsNax(fp, &p.nax_moe.?, m.expert_kind.?, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true);
                } else {
                    try lane.expertsFast(fp, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true);
                }
            }
            g.hcpost(&x.p.glue, e, s.mout, j.res, j.post, j.comb, j.out, R, c.hidden);
            return;
        }
    }

    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    try lane.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
    if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
    e.barrier();
    ex.use(e, w.backing());
    ex.plan(&x.p.experts, e, route, call);
    e.barrier();
    try lane.experts(p, e, s.hq2, m.experts, route, s.act, s.eout, s.x3, call, c.swiglu_limit);
    try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
    moe.join(x, e, sh, j, call);
}

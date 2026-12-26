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
const xx = lane.exact_dense;

/// moe.zig's `encodeWith` on the trellises: each expert reads act_quant(x), as the shared FP8 expert does.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, m: *const weights.X3, sh: moe.Shape, j: moe.Join, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    const rt = @import("non_bos_guard.zig").decode(x, w);
    // the routed combine writes mout and, in the same launch, glue's hc_post of it into j.out
    const hc: lane.HcPost = .{ .res = xv(j.res), .post = xv(j.post), .comb = xv(j.comb), .out = xv(j.out) };

    if (p.ozaki_moe) |*om| {
        const oml = lane.ozaki_moe_lane;
        if (oml.classify(m.experts, c.hidden, c.expert_width, sh.topk)) |kinds| {
            if (p.exact == null) if (p.ozaki) |*oz| if (oml.decodeOverlapLayoutOk(m.m.shared[0], m.m.shared[2], m.m.shared[1], s.x3, R, c.hidden, c.expert_width, sh.topk)) {
                const sv = try oml.decodeSharedViews(m.m.shared[0], m.m.shared[1], R, c.hidden, c.expert_width, sh.topk, s.x3);
                try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
                ex.use(e, w.backing());
                errdefer oz.small_pipes.clearSharedEpochs();
                _ = try lane.fastDecodeSumsStart(p, e, m.m.shared[0], s.hq2, sv.sg, R, 0, true);
                _ = try lane.fastDecodeSumsStart(p, e, m.m.shared[2], s.hq2, sv.su, R, 1, true);
                e.barrier();
                if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
                g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
                try oml.decodeSharedSwiglu(&oz.small_pipes, e, m.m.shared[0], m.m.shared[2], s.hq2, sv.sg, sv.su, s.sact, s.sactq, R, c.swiglu_limit);
                e.barrier();
                try oml.decodeRestPostKinds(&oz.small_pipes, &om.small_pipes, e, m.m.shared[0], m.m.shared[2], m.m.shared[1], m.experts, s.hq2, s.picks, s.wts, s.sact, s.sactq, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc, kinds);
                return;
            };
            try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
            try xx.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
            if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
            g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
            e.barrier();
            try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
            ex.use(e, w.backing());
            try oml.decodeSequentialPost(&om.small_pipes, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc);
            return;
        }
    }

    if (p.fast) |*fp| {
        if (lane.canFastExperts(m.experts, c.hidden, c.expert_width, sh.topk, R)) {
            const gate_args: gf.Args = .{
                .rows = R,
                .k = c.hidden,
                .n = sh.experts,
                .x_stride = c.hidden,
                .bf16_w = 1,
            };
            if (lane.fastDecodeEligible(p, m.m.shared[0], m.m.shared[2], m.m.shared[1], s.x3, R, c.hidden, c.expert_width, sh.topk)) {
                const oz_gu = p.ozaki != null and lane.x3_oz.small.eligible(m.m.shared[0], R) and lane.x3_oz.small.eligible(m.m.shared[2], R);
                // Wave 1: layer mixSums (already encoded) + gate + shared w1, then one barrier.
                const sv = try lane.fastDecodeSharedViews(m.m.shared[0], m.m.shared[1], s.x3, R, c.hidden, c.expert_width, sh.topk);
                gf.encodeNoBarrier(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
                ex.use(e, w.backing());
                _ = try lane.fastDecodeSumsStart(p, e, m.m.shared[0], s.hq2, sv.sg, R, 0, oz_gu);
                e.barrier();

                // Wave 2: mix finish + route + shared w3, then one barrier (fused SwiGLU fixes rare rows).
                if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
                g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
                _ = try lane.fastDecodeSumsStart(p, e, m.m.shared[2], s.hq2, sv.su, R, 1, oz_gu);
                e.barrier();

                lane.moeFastDecodeRestPost(p, e, m.m.shared[0], m.m.shared[2], m.m.shared[1], m.experts, s.hq2, s.picks, s.wts, s.sact, s.sactq, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc) catch |err| switch (err) {
                    error.ScratchTooSmall, error.UnsupportedExl3FastDecode => {
                        try lane.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
                        try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
                        try lane.expertsFastPost(fp, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
                    },
                    else => return err,
                };
            } else {
                gf.encode(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
                try xx.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
                if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
                g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
                e.barrier();
                try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
                ex.use(e, w.backing());
                try lane.expertsFastPost(fp, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
            }
            return;
        }
    }

    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    try xx.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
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

fn xv(r: ctx_.Ref) @FieldType(lane.HcPost, "res") {
    return .{ .buffer = r.buf, .offset = r.off };
}

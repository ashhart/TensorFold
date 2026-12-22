//! Overlapped concurrent-encoder fast paths for FP8 prompt layers (`x.stop == .none` and `w.x3 == null`).
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const kv = @import("kv.zig");
const ps = @import("prompt_scratch.zig");
const pl = @import("prompt_layer.zig");

const Px = pl.Px;
const Rows = pl.Rows;
const g = pipelines.glue;
const cl = @import("calls.zig");
const cp = pipelines.compress;
const ix = pipelines.index;
const attn = pipelines.attn;
const cand = pipelines.cand;
const mma = pipelines.fp8_mma;
const ex = pipelines.experts;
const xm = pipelines.xmma;
const xnax = pipelines.xnax;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;
const back = ps.back;

/// Overlapped FP8 attention (`x.stop == .none`, `w.x3 == null`): KV, compressor, Q, and ix_proj in 6-7 waves.
pub fn attentionFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, rows: Rows) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const l = w.layer;
    const D = c.head_dim;
    const H = c.hidden;
    const k = rows.k;
    const o = rows.o;
    const nk = x.b - k;
    const no = x.b - o;
    const table = x.table(l);
    const pos = x.s.rec.pos;
    const region = &x.slot.regions[l];
    const nw = kv.windowSlots(c);
    const g0 = k -| back;
    const ratio = c.compressRatio(l);
    const do_comp = ratio > 0 and c.isKvSource(l) and rows.compress;
    const do_ix = no > 0 and ratio > 0 and c.isIndexSource(l);
    const QH = c.heads * D;
    const IX = c.index_heads * c.index_dim;
    const IXD = c.index_dim;
    const lin = plus(s.lin, @as(usize, back) * D * 2);
    const cpos = if (do_comp) x.byRatio(s.rec.cpos, ratio, k) else undefined;
    const dest = if (do_comp) x.byRatio(s.rec.dest, ratio, k) else undefined;

    // Wave 1: actq(hn -> hq), pre-window scatter, comp inputs, ix_wp
    try cl.actqRows(x.p, e, x.at(s.hn, k, 2 * H), x.at(s.hq, k, 2 * H), nk, H);
    if (k > g0) g.scatter(gp, e, plus(whole(region.window), @as(usize, g0 % nw) * D * 2), s.lin, s.metaAt(s.rec.iota + back + g0 - x.a), k - g0, D * 2, 1);
    if (do_comp) {
        if (ratio == 1) {
            try x.mv(e, x.at(s.hn, k, 2 * H), w.comp_wkv.?, x.at(s.lat, k, 2 * D), nk, H, D, false);
        } else {
            try x.mv(e, x.at(s.hn, k, 2 * H), w.comp_wkv.?, x.at(s.cf, k, 4 * D), nk, H, D, true);
            try x.mv(e, x.at(s.hn, k, 2 * H), w.comp_wgate.?, x.at(s.cg, k, 4 * D), nk, H, D, true);
        }
    }
    if (do_ix) try x.mv(e, x.at(s.hn, o, 2 * H), w.ix_wp.?, x.at(s.ixw, o, 2 * c.index_heads), no, H, c.index_heads, false);
    e.barrier();

    // Wave 2: wkv, wq_a, comp pool2 (ratio>1) or comp_norm (ratio==1)
    try x.proj(e, x.at(s.hq, k, 2 * H), w.wkv, x.at(s.kv, k, 2 * D), nk);
    if (no > 0) try x.proj(e, x.at(s.hq, o, 2 * H), w.wq_a, x.at(s.qa, o, 2 * c.q_lora), no);
    if (do_comp) {
        if (ratio == 1) {
            g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
        } else {
            cp.pool2(&x.p.compress, e, x.at(s.cf, k, 4 * D), x.at(s.cg, k, 4 * D), whole(region.carry.?), x.rec(pos, k), x.at(s.lat, k, 2 * D), nk, D);
        }
    }
    e.barrier();

    // Wave 3: kv_norm, q_norm, comp_norm (ratio>1) or ix_wk + rope(latr) (ratio==1)
    g.rmsnorm(gp, e, x.at(s.kv, k, 2 * D), w.kv_norm, x.at(s.kvn, k, 2 * D), nk, D, c.eps);
    if (no > 0) try cl.normq(x.p, e, x.at(s.qa, o, 2 * c.q_lora), w.q_norm, x.at(s.qr, o, 2 * c.q_lora), x.at(s.qrq, o, 2 * c.q_lora), no, c.q_lora, c.eps);
    if (do_comp) {
        if (ratio == 1) {
            try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
            try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
        } else {
            g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
        }
    }
    e.barrier();

    // Wave 4: rope(kvr), wq_b, ix_wq_b, comp stage
    try g.rope(gp, e, x.at(s.kvn, k, 2 * D), x.at(s.kvr, k, 2 * D), x.rec(pos, k), table, nk, 1, D, @intCast(x.tables.positions));
    if (no > 0) try x.proj(e, x.at(s.qrq, o, 2 * c.q_lora), w.wq_b, x.at(s.q, o, 2 * QH), no);
    if (do_ix) try x.proj(e, x.at(s.qrq, o, 2 * c.q_lora), w.ix_wq_b.?, x.at(s.ixq, o, 2 * IX), no);
    if (do_comp) {
        if (ratio == 1) {
            g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
            cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
        } else {
            try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
            try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
        }
    }
    e.barrier();

    // Wave 5: actq(lin), rope(qrope), rope(ixqr), comp stage
    try cl.actqRows(x.p, e, x.at(s.kvr, k, 2 * D), x.at(lin, k, 2 * D), nk, D);
    if (no > 0) try g.rope(gp, e, x.at(s.q, o, 2 * QH), x.at(s.qrope, o, 2 * QH), x.rec(pos, o), table, no, c.heads, D, @intCast(x.tables.positions));
    if (do_ix) try g.rope(gp, e, x.at(s.ixq, o, 2 * IX), x.at(s.ixqr, o, 2 * IX), x.rec(pos, o), table, no, c.index_heads, IXD, @intCast(x.tables.positions));
    if (do_comp) {
        if (ratio == 1) {
            try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
        } else {
            g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
            cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
        }
    }
    e.barrier();

    // Wave 6: scatter(window), fp4pack(ixq), comp stage
    const m = @min(nk, nw);
    g.scatter(gp, e, x.at(lin, x.b - m, 2 * D), whole(region.window), x.s.metaAt(s.rec.wdest + 2 * (x.b - m - x.a)), 2 * m, D * 2, 2);
    if (do_ix) cp.fp4pack(&x.p.compress, e, x.at(s.ixqr, o, 2 * IX), x.at(s.ixqc, o, IX / 2), x.at(s.ixqs, o, IX / 32), no, .{ .blocks = IX / 32, .in_stride = IX, .code_row = IX / 2, .scale_row = IX / 32 });
    if (do_comp) {
        if (ratio == 1) {
            const keys = kv.keysRef(region);
            cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
        } else {
            try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
        }
    }
    e.barrier();

    if (do_comp and ratio > 1) {
        const keys = kv.keysRef(region);
        cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
        e.barrier();
    }
    if (no == 0) return;
    if (do_ix) try pl.indexerSelect(x, e, w, ratio, o);
    try pl.attnCoreAndOut(x, e, w, ratio, o);
}

/// Overlapped FP8 MoE (`x.stop == .none`, `!x.expert_loop`, `w.x3 == null`): shared expert with routed waves.
pub fn moeFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const hn2 = x.at(s.hn2, o, 2 * H);
    try x.mv(e, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    try cl.actqRows(x.p, e, hn2, x.at(s.hq2, o, 2 * H), R, H);
    e.barrier();
    g.route(x.p.route, e, .{ .logits = x.at(s.logits, o, 4 * c.experts), .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = x.at(s.image, o, 1), .picks = x.at(s.picks, o, 4 * K), .weights = x.at(s.wts, o, 4 * K) }, R, K, c.routed_scale);
    try x.proj(e, x.at(s.hq2, o, 2 * H), w.shared[0], x.at(s.sg, o, 2 * W), R);
    try x.proj(e, x.at(s.hq2, o, 2 * H), w.shared[2], x.at(s.su, o, 2 * W), R);
    e.barrier();
    ex.use(e, w.backing());
    const table: ex.Ref = .{ .buf = w.table };
    const call: xm.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
    ex.plan(&x.p.experts, e, route, dcall);
    cl.swiglu(x.p, e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
    if (R < 256 and x.p.xdec != null and pipelines.xdec.eligible(dcall)) {
        const xd = &x.p.xdec.?;
        e.barrier();
        pipelines.xdec.encodeUp(xd, e, cv(ex.Ref, x.at(s.hq2, o, 2 * H)), table, route, cv(ex.Ref, s.act), dcall, c.swiglu_limit);
        try x.proj(e, x.at(s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
        e.barrier();
        pipelines.xdec.encodeDown(xd, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), dcall);
        e.barrier();
    } else if (x.p.xnax != null and xnax.eligible(dcall)) {
        const np = &x.p.xnax.?;
        e.barrier();
        xnax.encodeTiles(np, e, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), dcall);
        xnax.encodeGatherX(np, e, cv(xnax.Ref, x.at(s.hq2, o, 2 * H)), route, cv(xnax.Ref, s.eout), dcall);
        e.barrier();
        xnax.encodeUp(np, e, cv(xnax.Ref, s.eout), table, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.act), dcall, c.swiglu_limit);
        try x.proj(e, x.at(s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
        e.barrier();
        xnax.encodeDown(np, e, cv(xnax.Ref, s.act), table, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.eout), dcall);
        e.barrier();
    } else {
        const xp = &x.p.xmma;
        xm.quant(xp, e, cv(xm.Ref, hn2), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
        e.barrier();
        xm.tiles(xp, e, route, cv(xm.Ref, s.xtiles));
        e.barrier();
        xm.up(xp, e, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        try x.proj(e, x.at(s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
        e.barrier();
        xm.down(xp, e, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
        e.barrier();
    }
    ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
    e.barrier();
    cl.join(x.p, e, x.at(s.yr, o, 4 * H), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), R * H);
    e.barrier();
}

/// Staged native MXFP4 Metal 4 NAX routed experts (also used by prompt_time stage cuts).
pub fn expertsXnax(x: *const Px, e: mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const np = &(x.p.xnax orelse return error.MissingProjection);
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const K = c.topk;
    const R = x.b - o;
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts, .topk = K };
    try xnax.check(dcall);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    ex.plan(&x.p.experts, e, route, dcall);
    try cl.actqRows(x.p, e, x.at(s.hn2, o, 2 * H), x.at(s.hq2, o, 2 * H), R, H);
    e.barrier();
    if (R < 256 and x.p.xdec != null and pipelines.xdec.eligible(dcall)) {
        const xd = &x.p.xdec.?;
        if (x.stop == .xe_plan) return error.Stopped;
        pipelines.xdec.encodeUp(xd, e, cv(ex.Ref, x.at(s.hq2, o, 2 * H)), table, route, cv(ex.Ref, s.act), dcall, c.swiglu_limit);
        e.barrier();
        if (x.stop == .xe_up) return error.Stopped;
        pipelines.xdec.encodeDown(xd, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), dcall);
        e.barrier();
    } else {
        xnax.encodeTiles(np, e, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), dcall);
        e.barrier();
        if (x.stop == .xe_plan) return error.Stopped;
        xnax.encodeGatherX(np, e, cv(xnax.Ref, x.at(s.hq2, o, 2 * H)), route, cv(xnax.Ref, s.eout), dcall);
        e.barrier();
        xnax.encodeUp(np, e, cv(xnax.Ref, s.eout), table, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.act), dcall, c.swiglu_limit);
        e.barrier();
        if (x.stop == .xe_up) return error.Stopped;
        xnax.encodeDown(np, e, cv(xnax.Ref, s.act), table, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.eout), dcall);
        e.barrier();
    }
    if (x.stop == .xe_down) return error.Stopped;
    ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
    e.barrier();
}

/// BF16 prompt matvec: M5+ Metal 4 NAX direct-device GEMM at >= 32 rows, else mv_mma / glue.mv.
pub fn mvFast(x: *const Px, e: mtl.ComputeEncoder, in: ctx_.Ref, w: ctx_.Ref, out: ctx_.Ref, rows: u32, k: u32, n: u32, f32_out: bool) !void {
    if (rows == 0) return;
    if (rows >= 32 and k >= 32) {
        if (x.p.mv_nax) |*mn| return pipelines.mv_nax.encode(mn, e, .{ .buf = in.buf, .off = in.off }, .{ .buf = w.buf, .off = w.off }, .{ .buf = out.buf, .off = out.off }, .{ .k = k, .n = n, .rows = rows, .out = if (f32_out) .f32 else .bf16 });
    }
    if (rows >= 16 and k >= 32) {
        return pipelines.mv_mma.encode(&x.p.mv_mma, e, .{ .buf = in.buf, .off = in.off }, .{ .buf = w.buf, .off = w.off }, .{ .buf = out.buf, .off = out.off }, .{ .k = k, .n = n, .rows = rows, .out = if (f32_out) .f32 else .bf16 });
    }
    return pipelines.glue.mv(&x.p.glue, e, in, w, out, rows, k, n, f32_out);
}

/// Direct-device pre-unpacked BK=128 NAX indexer select (reuses dead s.ixqr & s.ixq scratch).
pub fn indexerSelectDirect(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, o: u32) !bool {
    const c = x.c;
    const s = x.s;
    const total_rows = x.b - o;
    if (!ix.hasDirect(&x.p.index) or total_rows < 16 or x.b / ratio < 16 or c.index_heads != ix.heads or c.index_dim != ix.dim) return false;
    const IX = c.index_heads * c.index_dim;
    const src = x.slot.source(c, w.layer).?;
    const masked = c.usesCandidates(w.layer);
    const q_bf = cv(ix.Ref, x.at(s.ixqr, o, 2 * IX));
    const w_t = cv(ix.Ref, x.at(s.ixq, o, 2 * IX));
    ix.encodeUnpackQ(&x.p.index, e, cv(ix.Ref, x.at(s.ixqc, o, IX / 2)), cv(ix.Ref, x.at(s.ixqs, o, IX / 32)), cv(ix.Ref, x.at(s.ixw, o, 2 * c.index_heads)), q_bf, w_t, total_rows, c.index_heads, 0x1p-6);
    e.barrier();
    const cap_elems = @as(usize, s.ix_rows) * s.keys;
    var t = o;
    var rows: u32 = s.ix_rows;
    while (t < x.b) : (t += rows) {
        const dyn: usize = if (c.isCandidateSource(w.layer)) s.ix_rows else @max(@as(usize, s.ix_rows), cap_elems / @as(usize, @max(x.b / ratio, 1)));
        rows = @intCast(@min(dyn, @as(usize, x.b - t)));
        const keys = (t + rows) / ratio;
        if (keys > s.keys) return error.PastLimit;
        const vis = x.byRatio(s.rec.vis, ratio, t);
        const cmask = x.at(s.cmask, t, s.blocks);
        if (keys > 0) {
            if (rows >= 16 and keys >= 16) {
                try ix.encodeDirect(&x.p.index, e, q_bf, w_t, cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, s.scores), cv(ix.Ref, if (masked) cmask else s.scores), total_rows, t - o, .{ .rows = rows, .keys = keys, .start = t + 1, .ratio = ratio, .mask_stride = if (masked) s.blocks else 0 });
            } else {
                try ix.encode(&x.p.index, e, cv(ix.Ref, x.at(s.ixqc, t, IX / 2)), cv(ix.Ref, x.at(s.ixqs, t, IX / 32)), cv(ix.Ref, x.at(s.ixw, t, 2 * c.index_heads)), cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, s.scores), cv(ix.Ref, if (masked) cmask else s.scores), .{ .rows = rows, .keys = keys, .start = t + 1, .ratio = ratio, .mask_stride = if (masked) s.blocks else 0 });
            }
            e.barrier();
            if (c.isCandidateSource(w.layer)) cand.encode(x.p.cand, e, s.scores, vis, s.bscore, cmask, rows, keys, s.blocks, c.candidate_blocks);
        }
        if (x.stop != .ix_score) g.topk512(x.p.topk512, e, s.scores, vis, x.at(s.sel, t, 4 * attn.max_selected), rows, @max(keys, 1));
        e.barrier();
    }
    return true;
}

/// Batched wo_a (single 128x64x64 NAX dispatch over all G groups) or per-group fallback.
pub fn encodeWoA(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, R: u32, G: u32, kg: u32, ol: u32) !void {
    const s = x.s;
    if (w.x3 == null and w.wo_a.n != 0) {
        const xs = std.math.mul(u32, R, kg) catch null;
        const ws = std.math.mul(u32, ol, kg) catch null;
        const ss = std.math.mul(u32, ol / 32, kg / 32) catch null;
        const ys = std.math.mul(u32, R, ol) catch null;
        if (xs != null and ws != null and ss != null and ys != null) {
            if (try mma.encodeBatched(&x.p.mma, e, cv(mma.Ref, s.oq), cv(mma.Ref, w.wo_a.w), cv(mma.Ref, w.wo_a.s), cv(mma.Ref, s.oa), .{ .k = kg, .n = ol, .rows = R, .out = .bf16 }, G, xs.?, ws.?, ss.?, ys.?)) return;
        }
    }
    for (0..G) |gi| {
        const in = plus(s.oq, gi * R * kg * 2);
        const out = plus(s.oa, gi * R * ol * 2);
        if (w.x3) |*m| {
            try x.x3Proj(e, m.m.wo_a[gi] orelse return error.MissingProjection, in, out, R, false);
            e.barrier();
            continue;
        }
        const wg: weights.Fp8 = .{ .w = plus(w.wo_a.w, gi * ol * kg), .s = plus(w.wo_a.s, gi * ol / 32 * (kg / 32)), .k = kg, .n = ol };
        try x.proj(e, in, wg, out, R);
    }
}

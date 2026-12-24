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
const Io = pl.Io;
const Rows = pl.Rows;
const Ref = ctx_.Ref;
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
const pf = pipelines.prefill_fused;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;
const back = ps.back;

fn hcArgs(x: *const Px) cl.Hc {
    const c = x.c;
    return .{ .dim = c.hc_mult * c.hidden, .iters = c.hc_sinkhorn_iters, .eps = c.eps, .hc_eps = c.hc_eps, .alpha = c.hc_post_alpha };
}

fn encodeHcMix(x: *const Px, e: mtl.ComputeEncoder, x_in: Ref, w: [3]Ref, out: [3]Ref, rows: u32) void {
    const h = hcArgs(x);
    if (x.p.prefill_fused) |*p| if (pf.canHcMixNax(p, rows, h.dim)) return pf.hcmixNax(p, e, cv(pf.Ref, x_in), .{ cv(pf.Ref, w[0]), cv(pf.Ref, w[1]), cv(pf.Ref, w[2]) }, .{ cv(pf.Ref, out[0]), cv(pf.Ref, out[1]), cv(pf.Ref, out[2]) }, rows, h);
    cl.hcmix(x.p, e, x_in, w, out, rows, h);
}

fn projDual(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w0: weights.Fp8, out0: Ref, w1: weights.Fp8, out1: Ref, rows: u32) !void {
    if (w0.n != 0 and w1.n != 0 and w0.k == w1.k and try mma.encodeDual(&x.p.mma, e, cv(mma.Ref, in), cv(mma.Ref, w0.w), cv(mma.Ref, w0.s), cv(mma.Ref, out0), w0.n, cv(mma.Ref, w1.w), cv(mma.Ref, w1.s), cv(mma.Ref, out1), w1.n, w0.k, rows)) return;
    try x.proj(e, in, w0, out0, rows);
    try x.proj(e, in, w1, out1, rows);
}

/// Fused attention input: NAX hcmix + fused hcpre+rmsnorm+actq (writes both s.hn and s.hq in one pass).
pub fn attnInputFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, from: u32) bool {
    const p = if (x.p.prefill_fused) |*q| q else return false;
    const c = x.c;
    const H = c.hidden;
    const n = x.b - from;
    if (n == 0 or !pf.canNorm(H)) return false;
    const s = x.s;
    const mix = [3]Ref{ x.at(s.mix_a[0], from, 16), x.at(s.mix_a[1], from, 16), x.at(s.mix_a[2], from, 64) };
    encodeHcMix(x, e, x.at(io.x, from, 8 * H), w.hc_attn, mix, n);
    pf.prenormActq(p, e, cv(pf.Ref, x.at(io.x, from, 8 * H)), cv(pf.Ref, x.at(io.pre, from, 16)), cv(pf.Ref, w.attn_norm), cv(pf.Ref, x.at(s.hn, from, 2 * H)), cv(pf.Ref, x.at(s.hq, from, 2 * H)), n, H, c.eps);
    e.barrier();
    return true;
}

/// Vectorized uint4 8-wide act_quant when prefill_fused is active and strides are 8-elem aligned, else cl.actq.
pub fn actqFast(x: *const Px, e: mtl.ComputeEncoder, in: Ref, out: Ref, s: cl.Strides) !void {
    if (s.nb == 0 or s.na == 0) return;
    if (x.p.prefill_fused) |*p| if (pf.canActqV8(cv(pf.Ref, in), cv(pf.Ref, out), s)) return pf.actqV8(p, e, cv(pf.Ref, in), cv(pf.Ref, out), s);
    try cl.actq(x.p, e, in, out, s);
}

/// In-place RoPE on last 64 dims when prefill_fused is active, else g.rope(src -> dst).
pub fn ropeDirectFast(x: *const Px, e: mtl.ComputeEncoder, src: Ref, dst: Ref, pos: Ref, table: Ref, rows: u32, heads: u32, head: u32) !void {
    if (x.p.prefill_fused) |*p| if (head >= 64 and head % 2 == 0) return pf.ropeInplace(p, e, cv(pf.Ref, dst), cv(pf.Ref, pos), cv(pf.Ref, table), rows, heads, head, @intCast(x.tables.positions));
    try g.rope(&x.p.glue, e, src, dst, pos, table, rows, heads, head, @intCast(x.tables.positions));
}

pub fn hasFusedNorm(x: *const Px) bool {
    return x.p.prefill_fused != null and pf.canNorm(x.c.hidden);
}

/// Fused ffn_in (hcpost+hcpre+rmsnorm+actq + NAX hcmix) + MoE + vectorized joinpost.
pub fn ffnAndPostFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, o: u32) !void {
    const p = &(x.p.prefill_fused.?);
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const n = x.b - o;
    const mix_f = [3]Ref{ x.at(io.pre_out, o, 16), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64) };
    pf.postPrenormActq(p, e, cv(pf.Ref, x.at(s.aout, o, 2 * H)), cv(pf.Ref, x.at(io.x, o, 8 * H)), cv(pf.Ref, x.at(s.mix_a[1], o, 16)), cv(pf.Ref, x.at(s.mix_a[2], o, 64)), cv(pf.Ref, x.at(s.mix_a[0], o, 16)), cv(pf.Ref, w.ffn_norm), cv(pf.Ref, x.at(s.x1, o, 8 * H)), cv(pf.Ref, x.at(s.hn2, o, 2 * H)), cv(pf.Ref, x.at(s.hq2, o, 2 * H)), n, H, c.eps);
    e.barrier();
    if (x.stop == .none and !x.expert_loop and w.x3 == null and w.tfq6 == null) {
        try moeAndPostFast(x, e, w, io, mix_f, o);
        return;
    }
    encodeHcMix(x, e, x.at(s.x1, o, 8 * H), w.hc_ffn, mix_f, n);
    e.barrier();
    if (x.stop == .ffn_in) return error.Stopped;
    try pl.moeSeq(x, e, w, o);
    cl.hcpost(x.p, e, x.at(s.mout, o, 2 * H), x.at(s.x1, o, 8 * H), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64), x.at(io.x_out, o, 8 * H), n, H);
    e.barrier();
}

/// Overlapped FP8 attention (`x.stop == .none`, `w.x3 == null`): KV, compressor, Q, and ix_proj.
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
    const hq_ready = hasFusedNorm(x);

    // Wave 1: pre-window scatter, comp inputs, ix_wp (+ wkv & wq_a immediately when hq_ready!)
    if (!hq_ready) try cl.actqRows(x.p, e, x.at(s.hn, k, 2 * H), x.at(s.hq, k, 2 * H), nk, H);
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
    if (hq_ready) {
        if (k == o and no > 0) {
            try projDual(x, e, x.at(s.hq, o, 2 * H), w.wkv, x.at(s.kv, o, 2 * D), w.wq_a, x.at(s.qa, o, 2 * c.q_lora), no);
        } else {
            try x.proj(e, x.at(s.hq, k, 2 * H), w.wkv, x.at(s.kv, k, 2 * D), nk);
            if (no > 0) try x.proj(e, x.at(s.hq, o, 2 * H), w.wq_a, x.at(s.qa, o, 2 * c.q_lora), no);
        }
    }
    e.barrier();

    if (!hq_ready) {
        // Legacy Wave 2: wkv, wq_a, comp pool2 (ratio>1) or comp_norm (ratio==1)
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
    }

    // Wave 2 (fused) / Wave 3 (legacy): kv_norm, q_norm, comp stage
    g.rmsnorm(gp, e, x.at(s.kv, k, 2 * D), w.kv_norm, if (hq_ready) x.at(s.kvr, k, 2 * D) else x.at(s.kvn, k, 2 * D), nk, D, c.eps);
    if (no > 0) try cl.normq(x.p, e, x.at(s.qa, o, 2 * c.q_lora), w.q_norm, x.at(s.qr, o, 2 * c.q_lora), x.at(s.qrq, o, 2 * c.q_lora), no, c.q_lora, c.eps);
    if (do_comp) {
        if (hq_ready) {
            if (ratio == 1) {
                g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
            } else {
                cp.pool2(&x.p.compress, e, x.at(s.cf, k, 4 * D), x.at(s.cg, k, 4 * D), whole(region.carry.?), x.rec(pos, k), x.at(s.lat, k, 2 * D), nk, D);
            }
        } else if (ratio == 1) {
            try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
            try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
        } else {
            g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
        }
    }
    e.barrier();

    // Wave 3 (fused) / Wave 4 (legacy): rope(kvr), wq_b, ix_wq_b, comp stage
    try ropeDirectFast(x, e, x.at(s.kvn, k, 2 * D), x.at(s.kvr, k, 2 * D), x.rec(pos, k), table, nk, 1, D);
    if (do_ix) {
        try projDual(x, e, x.at(s.qrq, o, 2 * c.q_lora), w.wq_b, if (hq_ready) x.at(s.qrope, o, 2 * QH) else x.at(s.q, o, 2 * QH), w.ix_wq_b.?, if (hq_ready) x.at(s.ixqr, o, 2 * IX) else x.at(s.ixq, o, 2 * IX), no);
    } else if (no > 0) {
        try x.proj(e, x.at(s.qrq, o, 2 * c.q_lora), w.wq_b, if (hq_ready) x.at(s.qrope, o, 2 * QH) else x.at(s.q, o, 2 * QH), no);
    }
    if (do_comp) {
        if (hq_ready) {
            if (ratio == 1) {
                try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
                try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
            } else {
                g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
            }
        } else if (ratio == 1) {
            g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
            cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
        } else {
            try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
            try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
        }
    }
    e.barrier();

    // Wave 4 (fused) / Wave 5 (legacy): actq(lin), rope(qrope), rope(ixqr), comp stage
    try actqFast(x, e, x.at(s.kvr, k, 2 * D), x.at(lin, k, 2 * D), .{ .k = D, .nb = nk, .sb = D, .tb = D });
    if (no > 0) try ropeDirectFast(x, e, x.at(s.q, o, 2 * QH), x.at(s.qrope, o, 2 * QH), x.rec(pos, o), table, no, c.heads, D);
    if (do_ix) try ropeDirectFast(x, e, x.at(s.ixq, o, 2 * IX), x.at(s.ixqr, o, 2 * IX), x.rec(pos, o), table, no, c.index_heads, IXD);
    if (do_comp) {
        if (hq_ready) {
            if (ratio == 1) {
                g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
                cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
            } else {
                try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
                try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
            }
        } else if (ratio == 1) {
            try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
        } else {
            g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
            cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
        }
    }
    e.barrier();

    // Wave 5 (fused) / Wave 6 (legacy): scatter(window), fp4pack(ixq), comp stage
    const m = @min(nk, nw);
    g.scatter(gp, e, x.at(lin, x.b - m, 2 * D), whole(region.window), x.s.metaAt(s.rec.wdest + 2 * (x.b - m - x.a)), 2 * m, D * 2, 2);
    if (do_ix) cp.fp4pack(&x.p.compress, e, x.at(s.ixqr, o, 2 * IX), x.at(s.ixqc, o, IX / 2), x.at(s.ixqs, o, IX / 32), no, .{ .blocks = IX / 32, .in_stride = IX, .code_row = IX / 2, .scale_row = IX / 32 });
    if (do_comp) {
        if (hq_ready) {
            if (ratio == 1) {
                try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
            } else {
                g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
                cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
            }
        } else if (ratio == 1) {
            const keys = kv.keysRef(region);
            cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
        } else {
            try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
        }
    }
    e.barrier();

    if (do_comp) {
        const keys = kv.keysRef(region);
        if (hq_ready) {
            if (ratio > 1) {
                try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
                e.barrier();
            }
            cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
            e.barrier();
        } else if (ratio > 1) {
            cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
            e.barrier();
        }
    }
    if (no == 0) return;
    if (do_ix) try pl.indexerSelect(x, e, w, ratio, o);
    try pl.attnCoreAndOut(x, e, w, ratio, o);
}

fn encodeRoutedAndSh2(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, o: u32, R: u32, table: ex.Ref, route: ex.Route, dcall: ex.Call, call: xm.Call) !void {
    const s = x.s;
    const hq2 = x.at(s.hq2, o, 2 * x.c.hidden);
    const sout = x.at(s.sout, o, 2 * x.c.hidden);
    const sh_in = x.at(s.sactq, o, 2 * x.c.expert_width);
    if (R < 256 and x.p.xdec != null and pipelines.xdec.eligible(dcall)) {
        e.barrier();
        pipelines.xdec.encodeUp(&x.p.xdec.?, e, cv(ex.Ref, hq2), table, route, cv(ex.Ref, s.act), dcall, x.c.swiglu_limit);
        try x.proj(e, sh_in, w.shared[1], sout, R);
        e.barrier();
        pipelines.xdec.encodeDown(&x.p.xdec.?, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), dcall);
    } else if (R * x.c.topk >= 128 and x.p.xnax != null and xnax.eligible(dcall)) {
        e.barrier();
        xnax.encodeTiles(&x.p.xnax.?, e, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), dcall);
        xnax.encodeGatherX(&x.p.xnax.?, e, cv(xnax.Ref, hq2), route, cv(xnax.Ref, s.eout), dcall);
        e.barrier();
        xnax.encodeUp(&x.p.xnax.?, e, cv(xnax.Ref, s.eout), table, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.act), dcall, x.c.swiglu_limit);
        try x.proj(e, sh_in, w.shared[1], sout, R);
        e.barrier();
        xnax.encodeDown(&x.p.xnax.?, e, cv(xnax.Ref, s.act), table, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.eout), dcall);
    } else {
        xm.quant(&x.p.xmma, e, cv(xm.Ref, x.at(s.hn2, o, 2 * x.c.hidden)), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
        e.barrier();
        xm.tiles(&x.p.xmma, e, route, cv(xm.Ref, s.xtiles));
        e.barrier();
        xm.up(&x.p.xmma, e, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        try x.proj(e, sh_in, w.shared[1], sout, R);
        e.barrier();
        xm.down(&x.p.xmma, e, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
    }
    e.barrier();
}

/// Overlapped FP8 MoE + deferred NAX hcmix + fused vectorized joinpost.
fn moeAndPostFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, mix_f: [3]Ref, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const hn2 = x.at(s.hn2, o, 2 * H);
    const hq2 = x.at(s.hq2, o, 2 * H);
    const sout = x.at(s.sout, o, 2 * H);
    encodeHcMix(x, e, x.at(s.x1, o, 8 * H), w.hc_ffn, mix_f, R);
    try x.mv(e, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    try projDual(x, e, hq2, w.shared[0], x.at(s.sg, o, 2 * W), w.shared[2], x.at(s.su, o, 2 * W), R);
    e.barrier();
    g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
    cl.swiglu(x.p, e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
    e.barrier();
    ex.use(e, w.backing());
    const table: ex.Ref = .{ .buf = w.table };
    const call: xm.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
    ex.plan(&x.p.experts, e, route, dcall);
    try encodeRoutedAndSh2(x, e, w, o, R, table, route, dcall, call);
    if (H % 4 == 0 and c.experts % 8 == 0) {
        pf.combineJoinpostV4(&(x.p.prefill_fused.?), e, cv(pf.Ref, s.eout), cv(pf.Ref, s.plan[3]), cv(pf.Ref, x.at(s.picks, o, 4 * K)), cv(pf.Ref, sout), cv(pf.Ref, x.at(s.x1, o, 8 * H)), cv(pf.Ref, x.at(s.mix_f[1], o, 16)), cv(pf.Ref, x.at(s.mix_f[2], o, 64)), cv(pf.Ref, x.at(io.x_out, o, 8 * H)), R, H, K, ex.perGroup(dcall));
    } else {
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
        e.barrier();
        cl.join(x.p, e, x.at(s.yr, o, 4 * H), sout, x.at(s.mout, o, 2 * H), R * H);
        e.barrier();
        cl.hcpost(x.p, e, x.at(s.mout, o, 2 * H), x.at(s.x1, o, 8 * H), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64), x.at(io.x_out, o, 8 * H), R, H);
    }
    e.barrier();
}

/// Overlapped FP8 MoE (`x.stop == .none`, `!x.expert_loop`, `w.x3 == null`) without prefill_fused.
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
    g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
    try projDual(x, e, x.at(s.hq2, o, 2 * H), w.shared[0], x.at(s.sg, o, 2 * W), w.shared[2], x.at(s.su, o, 2 * W), R);
    e.barrier();
    ex.use(e, w.backing());
    const table: ex.Ref = .{ .buf = w.table };
    const call: xm.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
    ex.plan(&x.p.experts, e, route, dcall);
    cl.swiglu(x.p, e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
    try encodeRoutedAndSh2(x, e, w, o, R, table, route, dcall, call);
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
    if (!hasFusedNorm(x)) try cl.actqRows(x.p, e, x.at(s.hn2, o, 2 * H), x.at(s.hq2, o, 2 * H), R, H);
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

/// The kernels a BF16 prompt matvec may run: both give glue.mv's bits, whatever NAX turbo is.
pub const MvKernel = enum { mv_mma, glue };

/// mv_mma tiles at >= 16 rows and K >= 32, else glue.mv; the choice reads the shape alone.
pub fn mvKernel(rows: u32, k: u32) MvKernel {
    return if (rows >= 16 and k >= 32) .mv_mma else .glue;
}

/// BF16 prompt matvec (router gate_w, indexer ix_wp, compressor): exact mv_mma or glue.mv, never NAX.
pub fn mvFast(x: *const Px, e: mtl.ComputeEncoder, in: ctx_.Ref, w: ctx_.Ref, out: ctx_.Ref, rows: u32, k: u32, n: u32, f32_out: bool) !void {
    if (rows == 0) return;
    return switch (mvKernel(rows, k)) {
        .mv_mma => pipelines.mv_mma.encode(&x.p.mv_mma, e, .{ .buf = in.buf, .off = in.off }, .{ .buf = w.buf, .off = w.off }, .{ .buf = out.buf, .off = out.off }, .{ .k = k, .n = n, .rows = rows, .out = if (f32_out) .f32 else .bf16 }),
        .glue => pipelines.glue.mv(&x.p.glue, e, in, w, out, rows, k, n, f32_out),
    };
}

/// Direct-device pre-unpacked INT8xINT8->INT32 32x32x32 NAX indexer select (reuses dead s.ixqr & s.ixq scratch).
pub fn indexerSelectDirect(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, o: u32) !bool {
    const c = x.c;
    const s = x.s;
    const total_rows = x.b - o;
    if (!ix.hasDirect(&x.p.index) or total_rows < 16 or x.b / ratio < 16 or c.index_heads != ix.heads or c.index_dim != ix.dim or (s.ix_rows % 32 != 0 and total_rows > s.ix_rows)) return false;
    const IX = c.index_heads * c.index_dim;
    const src = x.slot.source(c, w.layer).?;
    const masked = c.usesCandidates(w.layer);
    const q_i8 = cv(ix.Ref, x.at(s.ixqr, o, 2 * IX));
    const qsc_f = cv(ix.Ref, x.at(s.ixq, o, 2 * IX));
    const pad_rows = std.mem.alignForward(usize, total_rows, 32);
    const w_off = std.mem.alignForward(usize, pad_rows * c.index_heads * 4 * 4, 256);
    const w_t = cv(ix.Ref, plus(x.at(s.ixq, o, 2 * IX), w_off));
    ix.encodeUnpackQ(&x.p.index, e, cv(ix.Ref, x.at(s.ixqc, o, IX / 2)), cv(ix.Ref, x.at(s.ixqs, o, IX / 32)), cv(ix.Ref, x.at(s.ixw, o, 2 * c.index_heads)), q_i8, qsc_f, w_t, total_rows, c.index_heads, 0x1p-6);
    e.barrier();
    const cap_elems = @as(usize, s.ix_rows) * s.keys;
    const o_elems = @as(usize, s.rows) * c.heads * c.head_dim / 2;
    const use_big = (x.stop != .ix_score) and (o_elems > cap_elems);
    const sc_buf = if (use_big) s.o else s.scores;
    const bs_buf = if (use_big) s.oq else s.bscore;
    const max_keys = @max(x.b / ratio, 1);
    const big_cap = if (use_big) blk: {
        var r_cap = o_elems / max_keys;
        if (c.isCandidateSource(w.layer)) r_cap = @min(r_cap, o_elems / @max(@as(usize, s.blocks), 1));
        const aligned = (r_cap / 32) * 32;
        break :blk @as(u32, @intCast(@min(@max(aligned, s.ix_rows), ix.max_rows)));
    } else s.ix_rows;
    var t = o;
    var rows: u32 = s.ix_rows;
    while (t < x.b) : (t += rows) {
        const raw_dyn: usize = if (use_big) big_cap else if (c.isCandidateSource(w.layer)) s.ix_rows else @max(@as(usize, s.ix_rows), cap_elems / @as(usize, max_keys));
        const dyn: usize = if (raw_dyn >= 32) (raw_dyn / 32) * 32 else raw_dyn;
        rows = @intCast(@min(dyn, @as(usize, x.b - t)));
        const keys = (t + rows) / ratio;
        if (keys > s.keys) return error.PastLimit;
        const vis = x.byRatio(s.rec.vis, ratio, t);
        const cmask = x.at(s.cmask, t, s.blocks);
        if (keys > 0) {
            if (rows >= 16 and keys >= 16) {
                try ix.encodeDirect(&x.p.index, e, q_i8, qsc_f, w_t, cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, sc_buf), cv(ix.Ref, if (masked) cmask else sc_buf), total_rows, t - o, .{ .rows = rows, .keys = keys, .start = t + 1, .ratio = ratio, .mask_stride = if (masked) s.blocks else 0 });
            } else {
                try ix.encode(&x.p.index, e, cv(ix.Ref, x.at(s.ixqc, t, IX / 2)), cv(ix.Ref, x.at(s.ixqs, t, IX / 32)), cv(ix.Ref, x.at(s.ixw, t, 2 * c.index_heads)), cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, sc_buf), cv(ix.Ref, if (masked) cmask else sc_buf), .{ .rows = rows, .keys = keys, .start = t + 1, .ratio = ratio, .mask_stride = if (masked) s.blocks else 0 });
            }
            e.barrier();
            if (c.isCandidateSource(w.layer)) cand.encode(x.p.cand, e, sc_buf, vis, bs_buf, cmask, rows, keys, s.blocks, c.candidate_blocks);
        }
        if (x.stop != .ix_score) {
            g.topk512(x.p.topk512, e, sc_buf, vis, x.at(s.sel, t, 4 * attn.max_selected), rows, @max(keys, 1));
        }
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

/// Output projection: actq -> wo_a -> actq -> wo_b into s.aout.
pub fn encodeOutput(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    const ol = c.o_lora;
    try actqFast(x, e, x.at(s.o, o, 2 * c.heads * c.head_dim), s.oq, .{ .k = kg, .nb = R, .na = G, .sa = kg, .sb = c.heads * c.head_dim, .ta = R * kg, .tb = kg });
    e.barrier();
    try encodeWoA(x, e, w, R, G, kg, ol);
    if (w.x3 == null) e.barrier();
    try actqFast(x, e, s.oa, s.ob, .{ .k = ol, .nb = R, .na = G, .sa = R * ol, .sb = ol, .ta = ol, .tb = G * ol });
    const aout = x.at(s.aout, o, 2 * c.hidden);
    e.barrier();
    try x.lin(e, s.ob, w, .wo_b, aout, R);
    e.barrier();
}

//! One layer over a prompt chunk's rows: window keys from row k, the rest from row o, as layer.zig and attn.zig do.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const ps = @import("prompt_scratch.zig");
const fast = @import("prompt_layer_fast.zig");
const shared = @import("prompt_shared.zig");

const Ref = ctx_.Ref;
const g = pipelines.glue;
const mv_mma = pipelines.mv_mma;
const cl = @import("calls.zig");
const cp = pipelines.compress;
const attn = pipelines.attn;
const ix = pipelines.index;
const cand = pipelines.cand;
const ex = pipelines.experts;
const xm = pipelines.xmma;
const mma = pipelines.fp8_mma;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;
const back = ps.back;

/// A chunk's shared state: row r of every buffer (scratch and streams) is position a + r, for positions [a, b).
pub const Px = struct {
    c: *const Config,
    p: *const pipelines.Pipelines,
    s: *const ps.Scratch,
    slot: *const kv.Slot,
    tables: *const rope.Tables,
    a: u32,
    b: u32,
    /// routed experts on the decode row kernels, expert_rows a launch (the reference for the grouped kernels)
    expert_loop: bool = false,
    /// a timing harness's cut: encode stops with `error.Stopped` once this stage is encoded
    stop: Stage = .none,

    /// Position `pos`'s row of a buffer of `bytes` a row.
    pub fn at(x: *const Px, r: Ref, pos: u32, bytes: usize) Ref {
        return plus(r, @as(usize, pos - x.a) * bytes);
    }

    /// Position `pos`'s record in the run starting at int `base` (a ratio's run: base + (ratio - 1) * rows).
    pub fn rec(x: *const Px, base: usize, pos: u32) Ref {
        return x.s.metaAt(base + pos - x.a);
    }

    pub fn byRatio(x: *const Px, base: usize, ratio: u32, pos: u32) Ref {
        return x.rec(base + (ratio - 1) * x.s.rows, pos);
    }

    pub fn table(x: *const Px, layer: u32) Ref {
        return .{ .buf = x.tables.of(if (x.c.compressRatio(layer) > 0) .compressed else .window) };
    }

    /// A dense FP8 projection by the prompt MMA tiles (each row's bits equal the decode row kernel's).
    pub fn proj(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, rows: u32) !void {
        if (w.oqh) |mat| return pipelines.oqh.dense(x.p.oqh, e, mat, in, out, rows, false);
        if (w.n == 0) return error.UnwiredExl3Projection;
        try mma.encode(&x.p.mma, e, cv(mma.Ref, in), cv(mma.Ref, w.w), cv(mma.Ref, w.s), cv(mma.Ref, out), .{ .k = w.k, .n = w.n, .rows = rows, .out = .bf16 });
    }

    /// A layer's dense linear `f` of `rows` rows: its EXL3 group on an EXL3 pack, else its FP8 projection.
    pub fn lin(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: ctx_.Lin, out: Ref, rows: u32) !void {
        if (w.x3) |*m| return x.x3Proj(e, ctx_.exl3Of(m, f) orelse return error.MissingProjection, in, out, rows, false);
        return x.proj(e, in, ctx_.fp8Of(w, f) orelse return error.MissingProjection, out, rows);
    }

    /// An EXL3 pack's linear of `rows` rows, 16 a launch (each row's bits those of the decode launch).
    pub fn x3Proj(x: *const Px, e: mtl.ComputeEncoder, m: weights.X3Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool) !void {
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        try pipelines.exl3.proj(p, e, m, in, out, rows, f32_out, x.s.x3);
    }

    /// A bf16-weight prompt matvec: mv_mma tiles at >= 16 rows and K >= 32 (bit-equal to glue.mv), else glue.mv.
    pub fn mv(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: Ref, out: Ref, rows: u32, k: u32, n: u32, f32_out: bool) !void {
        return fast.mvFast(x, e, in, w, out, rows, k, n, f32_out);
    }
};

/// The points a timing harness may cut a layer at; each is the end of the stage it names.
pub const Stage = enum { none, attn_in, kv, q, ix_proj, ix_score, ix_select, core, out, ffn_in, route, xe_plan, xe_up, xe_down, experts, shared };

fn cut(x: *const Px, st: Stage) !void {
    if (x.stop == st) return error.Stopped;
}

/// A layer's streams, row r at position a + r: x [4][hidden] bf16 and pre [4] fp32 in, and the same out.
pub const Io = struct { x: Ref, pre: Ref, x_out: Ref, pre_out: Ref };

/// Window keys of positions [k, b), everything else for [o, b) (k <= o); `wmin`: lowest valid window row.
pub const Rows = struct { k: u32, o: u32, wmin: u32 = 0, compress: bool = true };

fn hc(c: *const Config) cl.Hc {
    return .{ .dim = c.hc_mult * c.hidden, .iters = c.hc_sinkhorn_iters, .eps = c.eps, .hc_eps = c.hc_eps, .alpha = c.hc_post_alpha };
}

/// The attention input of rows [from, b): the layer's mixes, hc pre and the norm into hn.
fn attnInput(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, from: u32) void {
    if (fast.attnInputFast(x, e, w, io, from)) return;
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const n = x.b - from;
    const mix = [3]Ref{ x.at(s.mix_a[0], from, 16), x.at(s.mix_a[1], from, 16), x.at(s.mix_a[2], from, 64) };
    cl.hcmix(x.p, e, x.at(io.x, from, 8 * H), w.hc_attn, mix, n, hc(c));
    cl.hcpre(x.p, e, x.at(io.x, from, 8 * H), x.at(io.pre, from, 16), x.at(s.h, from, 2 * H), n, H);
    e.barrier();
    g.rmsnorm(&x.p.glue, e, x.at(s.h, from, 2 * H), w.attn_norm, x.at(s.hn, from, 2 * H), n, H, c.eps);
    e.barrier();
}

/// hc pre, attention, hc post, hc pre, MoE, hc post for rows [o, b); window keys for [k, b).
pub fn encode(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, rows: Rows) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const H = c.hidden;
    if (rows.k > rows.o or rows.o > x.b or rows.k < x.a or rows.k >= x.b) return error.BadRows;
    if (x.b > x.slot.limit or x.b > x.tables.positions) return error.PastLimit;
    attnInput(x, e, w, io, rows.k);
    try cut(x, .attn_in);
    try attention(x, e, w, rows);
    const o = rows.o;
    const n = x.b - o;
    if (n == 0) return;
    if (fast.hasFusedNorm(x)) return fast.ffnAndPostFast(x, e, w, io, o);
    cl.hcpost(x.p, e, x.at(s.aout, o, 2 * H), x.at(io.x, o, 8 * H), x.at(s.mix_a[1], o, 16), x.at(s.mix_a[2], o, 64), x.at(s.x1, o, 8 * H), n, H);
    e.barrier();
    const mix = [3]Ref{ x.at(io.pre_out, o, 16), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64) };
    cl.hcmix(x.p, e, x.at(s.x1, o, 8 * H), w.hc_ffn, mix, n, hc(c));
    cl.hcpre(x.p, e, x.at(s.x1, o, 8 * H), x.at(s.mix_a[0], o, 16), x.at(s.h2, o, 2 * H), n, H);
    e.barrier();
    g.rmsnorm(gp, e, x.at(s.h2, o, 2 * H), w.ffn_norm, x.at(s.hn2, o, 2 * H), n, H, c.eps);
    e.barrier();
    try cut(x, .ffn_in);
    try moeSeq(x, e, w, o);
    cl.hcpost(x.p, e, x.at(s.mout, o, 2 * H), x.at(s.x1, o, 8 * H), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64), x.at(io.x_out, o, 8 * H), n, H);
    e.barrier();
}

/// The KV source's publish for every chunk row: its attention input and compressor (pool rows and index keys).
pub fn publish(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io) !void {
    const ratio = x.c.compressRatio(w.layer);
    if (!x.c.isKvSource(w.layer)) return error.NotKvSource;
    attnInput(x, e, w, io, x.a);
    try compress(x, e, w, ratio, x.a);
}

/// q for rows [o, b), window keys for [k, b) through the linear window, compressor, indexer, attention, output.
fn attention(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, rows: Rows) !void {
    if (x.stop == .none and w.x3 == null and w.wq_a.oqh == null) return fast.attentionFast(x, e, w, rows);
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
    if (!fast.hasFusedNorm(x)) try cl.actqRows(x.p, e, x.at(s.hn, k, 2 * H), x.at(s.hq, k, 2 * H), nk, H);
    // the window: the ring's positions before k, then the keys of [k, b), all at row back + t - a
    const region = &x.slot.regions[l];
    const nw = kv.windowSlots(c);
    const g0 = @max(k -| back, rows.wmin);
    if (k > g0) g.scatter(gp, e, plus(whole(region.window), @as(usize, g0 % nw) * D * 2), s.lin, s.metaAt(s.rec.iota + back + g0 - x.a), k - g0, D * 2, 1);
    e.barrier();
    try x.lin(e, x.at(if (w.wq_a.oqh != null) s.hn else s.hq, k, 2 * H), w, .wkv, x.at(s.kv, k, 2 * D), nk);
    e.barrier();
    g.rmsnorm(gp, e, x.at(s.kv, k, 2 * D), w.kv_norm, if (fast.hasFusedNorm(x)) x.at(s.kvr, k, 2 * D) else x.at(s.kvn, k, 2 * D), nk, D, c.eps);
    e.barrier();
    try fast.ropeDirectFast(x, e, x.at(s.kvn, k, 2 * D), x.at(s.kvr, k, 2 * D), x.rec(pos, k), table, nk, 1, D);
    e.barrier();
    const lin = plus(s.lin, @as(usize, back) * D * 2);
    try fast.actqFast(x, e, x.at(s.kvr, k, 2 * D), x.at(lin, k, 2 * D), .{ .k = D, .nb = nk, .sb = D, .tb = D });
    e.barrier();
    // the last window slots' worth of keys into both mirror slots of the ring
    const m = @min(nk, nw);
    g.scatter(gp, e, x.at(lin, x.b - m, 2 * D), whole(region.window), x.s.metaAt(s.rec.wdest + 2 * (x.b - m - x.a)), 2 * m, D * 2, 2);
    const ratio = c.compressRatio(l);
    if (ratio > 0 and c.isKvSource(l) and rows.compress) {
        try compress(x, e, w, ratio, k);
    } else e.barrier();
    try cut(x, .kv);
    if (no == 0) return;
    try x.lin(e, x.at(if (w.wq_a.oqh != null) s.hn else s.hq, o, 2 * H), w, .wq_a, x.at(s.qa, o, 2 * c.q_lora), no);
    e.barrier();
    try cl.normq(x.p, e, x.at(s.qa, o, 2 * c.q_lora), w.q_norm, x.at(s.qr, o, 2 * c.q_lora), x.at(s.qrq, o, 2 * c.q_lora), no, c.q_lora, c.eps);
    e.barrier();
    const QH = c.heads * D;
    try x.lin(e, x.at(if (w.wq_b.oqh != null) s.qr else s.qrq, o, 2 * c.q_lora), w, .wq_b, if (fast.hasFusedNorm(x)) x.at(s.qrope, o, 2 * QH) else x.at(s.q, o, 2 * QH), no);
    e.barrier();
    try fast.ropeDirectFast(x, e, x.at(s.q, o, 2 * QH), x.at(s.qrope, o, 2 * QH), x.rec(pos, o), table, no, c.heads, D);
    e.barrier();
    try cut(x, .q);
    if (ratio > 0 and c.isIndexSource(l)) try indexer(x, e, w, ratio, o);
    try attnCoreAndOut(x, e, w, ratio, o);
}

pub fn attnCoreAndOut(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const l = w.layer;
    const D = c.head_dim;
    const no = x.b - o;
    const QH = c.heads * D;
    const src = x.slot.source(c, l);
    const region = &x.slot.regions[l];
    const b: attn.Bind = .{ .q = cv(attn.Ref, x.at(s.qrope, o, 2 * QH)), .w = cv(attn.Ref, s.lin), .c = cv(attn.Ref, if (src) |r| kv.poolRef(r) else whole(region.window)), .i = cv(attn.Ref, x.at(s.sel, o, 4 * attn.max_selected)), .m = cv(attn.Ref, s.metaAt((if (ratio > 0) s.rec.comp else s.rec.swa) + 8 * (o - x.a))), .sk = cv(attn.Ref, w.sink), .cs = cv(attn.Ref, x.table(l)), .o = cv(attn.Ref, x.at(s.o, o, 2 * QH)) };
    const call: attn.Call = .{ .rows = no, .heads = c.heads, .out = .bf16 };
    if (x.p.attn.nax_pipes) |*np| {
        if (attn.nax.eligible(call.heads)) try attn.nax.encodePrompt(np, e, attn.naxBind(b), attn.naxCall(call)) else try attn.encodePrompt(&x.p.attn, e, b, call);
    } else if (x.p.attn.sgmm_pipes) |*sp| {
        try attn.sgmm.encodeSingle(sp, e, attn.sgmmBind(b), attn.sgmmCall(call));
    } else try attn.encodePrompt(&x.p.attn, e, b, call);
    e.barrier();
    try cut(x, .core);
    try fast.encodeOutput(x, e, w, o);
    try cut(x, .out);
}

/// The release's bf16 linear `f` (comp_wkv, comp_wgate, ix_wk) of `rows` rows, or an EXL3 pack's trellis group of it.
fn half(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: []const u8, out: Ref, rows: u32, k: u32, n: u32, f32_out: bool) !void {
    if (comptime std.mem.eql(u8, f, "ix_wk")) if (w.ix_wk_oqh) |mat| return pipelines.oqh.dense(x.p.oqh, e, mat, in, out, rows, f32_out);
    if (w.x3) |*m| if (@field(m.m, f)) |gx| return x.x3Proj(e, gx, in, out, rows, f32_out);
    return x.mv(e, in, @field(w, f) orelse return error.MissingProjection, out, rows, k, n, f32_out);
}

/// The KV source's compressor over rows [from, b): pooled latents, the index keys and the FP4 pool rows.
fn compress(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, from: u32) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const n = x.b - from;
    const D = c.head_dim;
    const H = c.hidden;
    const region = &x.slot.regions[w.layer];
    const hn = x.at(s.hn, from, 2 * H);
    const lat = x.at(s.lat, from, 2 * D);
    if (ratio == 1) {
        try half(x, e, hn, w, "comp_wkv", lat, n, H, D, false);
        e.barrier();
    } else {
        try half(x, e, hn, w, "comp_wkv", x.at(s.cf, from, 4 * D), n, H, D, true);
        if (w.x3 != null) e.barrier();
        try half(x, e, hn, w, "comp_wgate", x.at(s.cg, from, 4 * D), n, H, D, true);
        e.barrier();
        cp.pool2(&x.p.compress, e, x.at(s.cf, from, 4 * D), x.at(s.cg, from, 4 * D), whole(region.carry.?), x.rec(s.rec.pos, from), lat, n, D);
        e.barrier();
    }
    const latn = x.at(s.latn, from, 2 * D);
    g.rmsnorm(gp, e, lat, w.comp_norm.?, latn, n, D, c.eps);
    e.barrier();
    const cpos = x.byRatio(s.rec.cpos, ratio, from);
    const dest = x.byRatio(s.rec.dest, ratio, from);
    const table = x.table(w.layer);
    const IXD = c.index_dim;
    try half(x, e, latn, w, "ix_wk", x.at(s.ik, from, 2 * IXD), n, D, IXD, false);
    try g.rope(gp, e, latn, x.at(s.latr, from, 2 * D), cpos, table, n, 1, D, @intCast(x.tables.positions));
    e.barrier();
    g.rmsnorm(gp, e, x.at(s.ik, from, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, from, 2 * IXD), n, IXD, c.eps);
    const keys = kv.keysRef(region);
    cp.fp4rt(&x.p.compress, e, x.at(s.latr, from, 2 * D), kv.poolRef(region), dest, n, D);
    e.barrier();
    try g.rope(gp, e, x.at(s.ikn, from, 2 * IXD), x.at(s.ikr, from, 2 * IXD), cpos, table, n, 1, IXD, @intCast(x.tables.positions));
    e.barrier();
    cp.fp4pack(&x.p.compress, e, x.at(s.ikr, from, 2 * IXD), keys, keys, n, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
    e.barrier();
}

/// The selection of rows [o, b): FP4 queries and weights, then scores, candidates and the top-512 a few rows at a time.
fn indexer(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const n = x.b - o;
    const IX = c.index_heads * c.index_dim;
    try x.lin(e, x.at(if (w.wq_b.oqh != null) s.qr else s.qrq, o, 2 * c.q_lora), w, .ix_wq_b, if (fast.hasFusedNorm(x)) x.at(s.ixqr, o, 2 * IX) else x.at(s.ixq, o, 2 * IX), n);
    try x.mv(e, x.at(s.hn, o, 2 * c.hidden), w.ix_wp.?, x.at(s.ixw, o, 2 * c.index_heads), n, c.hidden, c.index_heads, false);
    e.barrier();
    try fast.ropeDirectFast(x, e, x.at(s.ixq, o, 2 * IX), x.at(s.ixqr, o, 2 * IX), x.rec(s.rec.pos, o), x.table(w.layer), n, c.index_heads, c.index_dim);
    e.barrier();
    cp.fp4pack(&x.p.compress, e, x.at(s.ixqr, o, 2 * IX), x.at(s.ixqc, o, IX / 2), x.at(s.ixqs, o, IX / 32), n, .{ .blocks = IX / 32, .in_stride = IX, .code_row = IX / 2, .scale_row = IX / 32 });
    e.barrier();
    try cut(x, .ix_proj);
    try indexerSelect(x, e, w, ratio, o);
}

pub fn indexerSelect(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const IX = c.index_heads * c.index_dim;
    const src = x.slot.source(c, w.layer).?;
    const masked = c.usesCandidates(w.layer);
    if (try fast.indexerSelectDirect(x, e, w, ratio, o)) {
        try cut(x, .ix_score);
        try cut(x, .ix_select);
        return;
    }
    const cap_elems = @as(usize, s.ix_rows) * s.keys;
    var t = o;
    var rows: u32 = s.ix_rows;
    while (t < x.b) : (t += rows) {
        const dyn: usize = if (c.isCandidateSource(w.layer)) s.ix_rows else @max(@as(usize, s.ix_rows), cap_elems / @as(usize, @max(x.b / ratio, 1)));
        rows = @intCast(@min(dyn, @as(usize, x.b - t)));
        const keys = (t + rows) / ratio;
        if (keys > s.keys) return error.PastLimit;
        const vis = x.byRatio(s.rec.vis, ratio, t);
        // Layer 20 writes every row's candidate mask; layers 24/28/32/36 read it, so cmask is not a ring.
        const cmask = x.at(s.cmask, t, s.blocks);
        if (keys > 0) {
            try ix.encode(&x.p.index, e, cv(ix.Ref, x.at(s.ixqc, t, IX / 2)), cv(ix.Ref, x.at(s.ixqs, t, IX / 32)), cv(ix.Ref, x.at(s.ixw, t, 2 * c.index_heads)), cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, s.scores), cv(ix.Ref, if (masked) cmask else s.scores), .{ .rows = rows, .keys = keys, .start = t + 1, .ratio = ratio, .mask_stride = if (masked) s.blocks else 0 });
            e.barrier();
            if (c.isCandidateSource(w.layer)) cand.encode(x.p.cand, e, s.scores, vis, s.bscore, cmask, rows, keys, s.blocks, c.candidate_blocks);
        }
        if (x.stop != .ix_score) g.topk512(x.p.topk512, e, s.scores, vis, x.at(s.sel, t, 4 * attn.max_selected), rows, @max(keys, 1));
        e.barrier();
    }
    try cut(x, .ix_score);
    try cut(x, .ix_select);
}

/// The MoE of rows [o, b): the route, the routed experts, the shared expert, the join.
pub fn moeSeq(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    if (x.stop == .none and !x.expert_loop and w.x3 == null and w.tfq6 == null and w.oqh_experts == null) return fast.moeFast(x, e, w, o);
    const hn2 = x.at(s.hn2, o, 2 * H);
    try x.mv(e, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    e.barrier();
    g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
    e.barrier();
    try cut(x, .route);
    ex.use(e, w.backing());
    if (w.x3) |*m| return moeExl3(x, e, m, o);
    if (w.oqh_experts) |mats| {
        try pipelines.oqh.routed(x.p.oqh, e, mats, hn2, x.at(s.picks, o, 4 * K), x.at(s.wts, o, 4 * K), s.act, s.eout, x.at(s.yr, o, 4 * H), R, K, H, W, c.swiglu_limit, c.experts);
    } else if (w.tfq6) |*m| {
        try cl.actqRows(x.p, e, hn2, x.at(s.hq2, o, 2 * H), R, H);
        e.barrier();
        try expertsTfq6(x, e, o, m);
    } else {
        const table: ex.Ref = .{ .buf = w.table };
        if (!x.expert_loop and x.p.xnax != null and pipelines.xnax.eligible(.{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K })) {
            try fast.expertsXnax(x, e, o, table);
        } else {
            if (x.expert_loop) try expertsLoop(x, e, o, table) else try expertsMma(x, e, o, table);
            try cl.actqRows(x.p, e, hn2, x.at(s.hq2, o, 2 * H), R, H);
            e.barrier();
        }
    }
    try cut(x, .experts);
    try x.proj(e, if (w.oqh_experts != null) hn2 else x.at(s.hq2, o, 2 * H), w.shared[0], x.at(s.sg, o, 2 * W), R);
    try x.proj(e, if (w.oqh_experts != null) hn2 else x.at(s.hq2, o, 2 * H), w.shared[2], x.at(s.su, o, 2 * W), R);
    e.barrier();
    cl.swiglu(x.p, e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
    e.barrier();
    try x.proj(e, x.at(if (w.oqh_experts != null) s.sact else s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
    e.barrier();
    cl.join(x.p, e, x.at(s.yr, o, 4 * H), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), R * H);
    e.barrier();
    try cut(x, .shared);
}

/// The routed and shared experts of rows [o, b) on an EXL3 pack, 16 rows a launch: each reads act_quant(hn2).
fn moeExl3(x: *const Px, e: mtl.ComputeEncoder, m: *const weights.X3, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    try cl.actqRows(x.p, e, x.at(s.hn2, o, 2 * H), x.at(s.hq2, o, 2 * H), R, H);
    e.barrier();
    const sh = m.m.shared;
    if (p.tensorops_moe != null) {
        if (R >= 16 and pipelines.exl3.canTensorOpsMoE(p, m.experts, H, W, K, R)) {
            try shared.gateUp(x.p, e, sh, x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
            e.barrier();
            try x.x3Proj(e, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
            e.barrier();
            // one call: encodeMoE chunks rows by itself, so a short tail never re-enters the exact path
            if (try pipelines.exl3.expertsTensorOps(p, e, x.at(s.hq2, o, 2 * H), m.experts, x.at(s.picks, o, 4 * K), x.at(s.wts, o, 4 * K), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), s.act, s.eout, s.moe_scratch, R, H, W, K, c.swiglu_limit, true)) {
                e.barrier();
                try cut(x, .shared);
                return;
            }
        }
        pipelines.exl3.noteMoeFallback();
    }
    if (!x.expert_loop) if (p.ozaki_moe) |*om| {
        if (try pipelines.exl3.ozaki_moe_lane.promptEncode(om, e, x.at(s.hq2, o, 2 * H), m.experts, x.at(s.picks, o, 4 * K), x.at(s.wts, o, 4 * K), s.ones, x.at(s.yr, o, 4 * H), s.x3, R, H, W, K, c.swiglu_limit)) {
            try cut(x, .experts);
            try shared.gateUp(x.p, e, sh, x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
            e.barrier();
            try x.x3Proj(e, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
            e.barrier();
            cl.join(x.p, e, x.at(s.yr, o, 4 * H), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), R * H);
            e.barrier();
            try cut(x, .shared);
            return;
        }
    };
    if (!x.expert_loop) if (p.fast) |*fp| {
        const chunk_cap = pipelines.exl3.fastMaxRows(K);
        if (pipelines.exl3.canFastExperts(m.experts, H, W, K, @min(chunk_cap, R))) {
            try shared.gateUp(x.p, e, sh, x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
            e.barrier();
            try x.x3Proj(e, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
            e.barrier();
            var t = o;
            while (t < x.b) : (t += chunk_cap) {
                const rows = @min(chunk_cap, x.b - t);
                try pipelines.exl3.expertsFast(fp, e, x.at(s.hq2, t, 2 * H), m.experts, x.at(s.picks, t, 4 * K), x.at(s.wts, t, 4 * K), x.at(s.sout, t, 2 * H), x.at(s.mout, t, 2 * H), s.x3, rows, H, W, K, c.swiglu_limit, true);
                e.barrier();
            }
            try cut(x, .shared);
            return;
        }
    };
    try exactExpertCalls(ExactExpert{ .x = x, .e = e, .m = m }, o, x.b, .{ .rows = 0, .k = H, .n = W, .experts = c.experts, .topk = K });
    try cut(x, .experts);
    try shared.gateUp(x.p, e, sh, x.at(s.hq2, o, 2 * H), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R, c.swiglu_limit, s.x3);
    e.barrier();
    try x.x3Proj(e, sh[1], x.at(s.sactq, o, 2 * W), x.at(s.sout, o, 2 * H), R, false);
    e.barrier();
    cl.join(x.p, e, x.at(s.yr, o, 4 * H), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), R * H);
    e.barrier();
    try cut(x, .shared);
}

/// The production fallback's expert Calls; a recorder can consume the same calls without a device.
pub fn exactExpertCalls(consumer: anytype, start: u32, end: u32, shape: ex.Call) !void {
    var t = start;
    while (t < end) : (t += pipelines.exl3.xe_max_rows) {
        var call = shape;
        call.rows = @min(pipelines.exl3.xe_max_rows, end - t);
        try consumer.emit(t, call);
    }
}

const ExactExpert = struct {
    x: *const Px,
    e: mtl.ComputeEncoder,
    m: *const weights.X3,

    pub fn emit(z: @This(), t: u32, call: ex.Call) !void {
        const x = z.x;
        const e = z.e;
        const s = x.s;
        const H = call.k;
        const K = call.topk;
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        try pipelines.exl3.experts(p, e, x.at(s.hq2, t, 2 * H), z.m.experts, route, s.act, s.eout, s.x3, call, x.c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
};

test "EXL3 exact prompt caller: fast-disabled and rejected-layout segments use expert-sized Calls" {
    const Recorder = struct {
        next: u32,
        calls: usize = 0,
        pub fn emit(r: *@This(), at: u32, call: ex.Call) !void {
            try std.testing.expectEqual(r.next, at);
            try ex.check(call);
            try std.testing.expect(call.rows >= 1 and call.rows <= 16);
            r.next += call.rows;
            r.calls += 1;
        }
    };
    for ([_]u32{ 17, 33, 256, 257 }) |rows| for ([_]u32{ 0, 19 }) |offset| {
        var r: Recorder = .{ .next = offset };
        try exactExpertCalls(&r, offset, offset + rows, .{ .rows = 0 });
        try std.testing.expectEqual(offset + rows, r.next);
        try std.testing.expectEqual(@as(usize, (rows + 15) / 16), r.calls);
    };
}

/// Routed experts of rows [o, b) on Metal 4 NAX grouped TFQ kernels (R > 64) or decode kernels.
fn expertsTfq6(x: *const Px, e: mtl.ComputeEncoder, o: u32, m: *const @import("weights_tfq6.zig").Layer) !void {
    const tp = if (x.p.tfq6) |*q| q else return error.TfqPipelinesMissing;
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const R = x.b - o;
    if (pipelines.tfq6.canUsePrefillNax(m, R, tp)) {
        const call: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        pipelines.tfq6.encodePrefillTiles(tp, e, route, s.xtiles);
        e.barrier();
        try cut(x, .xe_plan);
        pipelines.tfq6.encodePrefillGuNax(tp, e, m, x.at(s.hq2, o, 2 * H), route, s.xtiles, s.act, call, c.swiglu_limit);
        e.barrier();
        try cut(x, .xe_up);
        pipelines.tfq6.encodePrefillDownNax(tp, e, m, s.xtiles, s.act, s.eout, call, c.swiglu_limit);
        e.barrier();
        try cut(x, .xe_down);
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, call);
        e.barrier();
        return;
    }
    const step: u32 = 512;
    var t = o;
    while (t < x.b) : (t += step) {
        const call: ex.Call = .{ .rows = @min(step, x.b - t), .k = H, .n = W, .experts = c.experts };
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        pipelines.tfq6.encodeRouted(tp, e, m, x.at(s.hq2, t, 2 * H), route, s.tfq6, s.eout, call, c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
}

/// Routed experts of rows [o, b) on the decode row kernels, ps.expert_rows a launch.
fn expertsLoop(x: *const Px, e: mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    var t = o;
    while (t < x.b) : (t += ps.expert_rows) {
        const call: ex.Call = .{ .rows = @min(ps.expert_rows, x.b - t), .k = H, .n = W, .experts = c.experts };
        try ex.check(call);
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        ex.up(&x.p.experts, e, cv(ex.Ref, x.at(s.hn2, t, 2 * H)), table, route, cv(ex.Ref, s.act), call);
        e.barrier();
        ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
}

/// Routed experts of rows [o, b) in one grouped MXFP4 pass: plan, tiles, act_quant, gate and up, down, combine.
fn expertsMma(x: *const Px, e: mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const K = c.topk;
    const R = x.b - o;
    const call: xm.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    ex.plan(&x.p.experts, e, route, dcall);
    const xp = &x.p.xmma;
    xm.quant(xp, e, cv(xm.Ref, x.at(s.hn2, o, 2 * H)), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
    e.barrier();
    xm.tiles(xp, e, route, cv(xm.Ref, s.xtiles));
    e.barrier();
    try cut(x, .xe_plan);
    xm.up(xp, e, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
    e.barrier();
    try cut(x, .xe_up);
    xm.down(xp, e, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
    e.barrier();
    try cut(x, .xe_down);
    ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
    e.barrier();
}

test "dsv41 mvFast: prompt matvecs pick exact mv_mma or glue.mv by shape and never a NAX kernel (A4)" {
    try std.testing.expectEqual(@as(usize, 2), @typeInfo(fast.MvKernel).@"enum".field_names.len);
    try std.testing.expect(!@hasDecl(pipelines, "mv_nax"));
    try std.testing.expect(!@hasField(pipelines.Pipelines, "mv_nax"));
    for ([_]u32{ 1, 15, 16, 31, 32, 33, 64, 4096, 16384 }) |rows| {
        for ([_]u32{ 1, 16, 31, 32, 33, 4096, 7168 }) |k| {
            const want: fast.MvKernel = if (rows >= 16 and k >= 32) .mv_mma else .glue;
            try std.testing.expectEqual(want, fast.mvKernel(rows, k));
        }
    }
}

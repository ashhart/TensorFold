//! Float32 MLA keys, indexer pooling, absorb/unabsorb, block selection and dense/sparse attention.
const mtl = @import("metal");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const st = @import("state.zig");
const pipes32 = @import("pipes32.zig");
const lin32 = @import("linear32.zig");
const Ref = wts.Ref;
const Pipes = pipes32.Pipes;

pub const MlaNormArgs = extern struct {
    rows: u32,
    x_stride: u32,
    kv_at: u32,
    ik_at: u32,
    iw_at: u32,
    kv_width: u32,
    ik_width: u32,
    iw_width: u32,
    q_width: u32,
    kv_eps: f32,
    ik_eps: f32,
    iw_scale: f32,
    q_eps: f32,
};
pub const ScaleArgs = extern struct { rows: u32, width: u32, x_stride: u32, y_stride: u32, factor: f32 };
pub const PoolArgs = extern struct { first: u32, count: u32, i_dim: u32, kpool: u32 };
pub const KvbArgs = extern struct { rows: u32, heads: u32, nope: u32, v_dim: u32, kv_lora: u32, q_stride: u32, bits: u32, group: u32 };
pub const HeadAffineArgs = extern struct { rows: u32, heads: u32, in_dim: u32, out_dim: u32, ldx: u32, ldo: u32, bits: u32, group: u32 };
pub const IndexArgs = extern struct { rows: u32, p0: u32, q_stride: u32, w_stride: u32, s_stride: u32, i_heads: u32, i_dim: u32, kpool: u32 };
pub const AttnArgs = extern struct { rows: u32, heads: u32, kv_lora: u32, p0: u32, score_stride: u32, max_keys: u32, key_width: u32, key_length: u32, sparse: u32, scale: f32 };
const SelectArgs = extern struct { p0: u32, top: u32, width: u32, s_stride: u32, i_stride: u32 };

const index_weight_scale: f32 = 1.0 / 64.0;
const attn_scale: f32 = 1.0 / 16.0;
const select_cap: u32 = 3072;
const select_marks: u32 = 8192;
const select_span: u32 = 4096;
const select_threads: u32 = 512;

fn bind(e: mtl.ComputeEncoder, first: usize, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, first + i);
}

fn groups(n: u32, per: u32) usize {
    return (n + per - 1) / per;
}

pub fn mla(x: anytype, e: mtl.ComputeEncoder, mi: usize, w: *const wts.Mla, x_in: Ref, rows: u32, pos: u32) void {
    mlaKeys(x, e, mi, w, x_in, rows, pos);
    mlaAttend(x, e, mi, w, rows, pos);
}

pub fn mlaKeys(x: anytype, e: mtl.ComputeEncoder, mi: usize, w: *const wts.Mla, x_in: Ref, rows: u32, pos: u32) void {
    const c = x.c;
    const sc = x.sc;
    const p = &x.k.f32.?;
    lin32.affine(p, e, w.x_proj, x_in, c.hidden, sc.xp, c.xProj(), rows);
    x.q_normed = true;
    if (x.segs.len > 0) {
        for (x.segs) |g| {
            const r: usize = g.row0;
            mlaCache(p, c, e, g.s, mi, w, x_in.at(r * c.hidden * 4), sc.xp.at(r * c.xProj() * 4), c.xProj(), sc.iw.at(r * c.i_heads * 4), sc.qr.at(r * c.q_lora * 4), g.rows, g.pos);
        }
    } else {
        mlaCache(p, c, e, x.s, mi, w, x_in, sc.xp, c.xProj(), sc.iw, sc.qr, rows, pos);
    }
}

pub fn mlaCache(p: *const Pipes, c: *const cfg.Config, e: mtl.ComputeEncoder, s: *st.State, mi: usize, w: *const wts.Mla, x_in: Ref, xp: Ref, xp_stride: u32, iw: Ref, qr: ?Ref, rows: u32, pos: u32) void {
    const C = &s.mla[mi];
    const R = c.kv_lora;
    e.setPipeline(p.mla_norms);
    bind(e, 0, .{ xp, w.kv_norm, C.keys.at(@as(usize, pos) * R * 4), w.k_norm_w, w.k_norm_b, C.ik.at(@as(usize, pos) * c.i_dim * 4), iw });
    e.setValue(MlaNormArgs{
        .rows = rows,
        .x_stride = xp_stride,
        .kv_at = c.q_lora,
        .ik_at = c.q_lora + R,
        .iw_at = c.q_lora + R + c.i_dim,
        .kv_width = R,
        .ik_width = c.i_dim,
        .iw_width = c.i_heads,
        .q_width = c.q_lora,
        .kv_eps = c.eps,
        .ik_eps = 1e-6,
        .iw_scale = index_weight_scale,
        .q_eps = c.eps,
    }, 7);
    if (qr) |q| bind(e, 8, .{ w.q_norm, q }) else bind(e, 8, .{ w.kv_norm, C.keys });
    e.dispatchGroups(mtl.Size.of(rows, if (qr != null) 4 else 3, 1), mtl.Size.of(256, 1, 1));
    lin32.routerLogits(p, e, x_in, w.igate, C.ig.at(@as(usize, pos) * c.i_dim * 4), rows, c.i_dim, c.hidden);
    const first = pos / c.kpool;
    const last = (pos + rows) / c.kpool;
    if (last > first) {
        e.setPipeline(p.pool);
        bind(e, 0, .{ C.ik, C.ig, w.ape, C.pool });
        e.setValue(PoolArgs{ .first = first, .count = last - first, .i_dim = c.i_dim, .kpool = c.kpool }, 4);
        e.dispatchGroups(mtl.Size.of(groups(c.i_dim, 128), last - first, 1), mtl.Size.of(128, 1, 1));
    }
}

pub fn indexWeights(p: *const Pipes, c: *const cfg.Config, e: mtl.ComputeEncoder, xp: Ref, xp_stride: u32, iw: Ref, rows: u32) void {
    e.setPipeline(p.scale);
    bind(e, 0, .{ xp.at(@as(usize, c.q_lora + c.kv_lora + c.i_dim) * 4), iw });
    e.setValue(ScaleArgs{ .rows = rows, .width = c.i_heads, .x_stride = xp_stride, .y_stride = c.i_heads, .factor = index_weight_scale }, 2);
    e.dispatchGroups(mtl.Size.of(groups(c.i_heads, 256), rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn mlaAttend(x: anytype, e: mtl.ComputeEncoder, mi: usize, w: *const wts.Mla, rows: u32, pos: u32) void {
    const c = x.c;
    const sc = x.sc;
    const p = &x.k.f32.?;
    if (!x.q_normed) lin32.rms(p, e, sc.xp, w.q_norm, sc.qr, rows, c.q_lora, c.xProj(), c.q_lora, c.eps);
    x.q_normed = false;
    lin32.affine(p, e, w.qr_proj, sc.qr, c.q_lora, sc.qp, c.qrProj(), rows);
    absorb(p, c, e, w, sc.qp, sc.ql, rows);
    if (x.segs.len > 0) {
        for (x.segs) |g| attendSegment(x, e, g.s, mi, g.row0, g.rows, g.pos);
    } else {
        attendSegment(x, e, x.s, mi, 0, rows, pos);
    }
    unabsorb(p, c, e, w, sc.att, sc.vals, rows);
    lin32.affine(p, e, w.o_proj, sc.vals, c.mla_heads * c.v_dim, sc.branch, c.hidden, rows);
}

pub fn absorb(p: *const Pipes, c: *const cfg.Config, e: mtl.ComputeEncoder, w: *const wts.Mla, qp: Ref, ql: Ref, rows: u32) void {
    if (w.absorbed) |pair| {
        const q = pair[0];
        e.setPipeline(p.per_head_affine);
        bind(e, 0, .{ qp, q.w, q.s, q.b, ql });
        e.setValue(HeadAffineArgs{ .rows = rows, .heads = c.mla_heads, .in_dim = c.nope, .out_dim = c.kv_lora, .ldx = c.qrProj(), .ldo = c.mla_heads * c.kv_lora, .bits = q.bits, .group = q.group }, 5);
        e.dispatchGroups(mtl.Size.of(groups(c.kv_lora, 4), @as(usize, rows) * c.mla_heads, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    e.setPipeline(p.absorb_kvb);
    bind(e, 0, .{ w.kv_b.w, w.kv_b.s, w.kv_b.b, qp, ql });
    e.setValue(KvbArgs{ .rows = rows, .heads = c.mla_heads, .nope = c.nope, .v_dim = c.v_dim, .kv_lora = c.kv_lora, .q_stride = c.qrProj(), .bits = w.kv_b.bits, .group = w.kv_b.group }, 5);
    e.dispatchGroups(mtl.Size.of(groups(c.kv_lora, 4), @as(usize, rows) * c.mla_heads, 1), mtl.Size.of(128, 1, 1));
}

pub fn unabsorb(p: *const Pipes, c: *const cfg.Config, e: mtl.ComputeEncoder, w: *const wts.Mla, att: Ref, vals: Ref, rows: u32) void {
    if (w.absorbed) |pair| {
        const q = pair[1];
        e.setPipeline(p.per_head_affine);
        bind(e, 0, .{ att, q.w, q.s, q.b, vals });
        e.setValue(HeadAffineArgs{ .rows = rows, .heads = c.mla_heads, .in_dim = c.kv_lora, .out_dim = c.v_dim, .ldx = c.mla_heads * c.kv_lora, .ldo = c.mla_heads * c.v_dim, .bits = q.bits, .group = q.group }, 5);
        e.dispatchGroups(mtl.Size.of(groups(c.v_dim, 4), @as(usize, rows) * c.mla_heads, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    e.setPipeline(p.unabsorb_kvb);
    bind(e, 0, .{ w.kv_b.w, w.kv_b.s, w.kv_b.b, att, vals });
    e.setValue(KvbArgs{ .rows = rows, .heads = c.mla_heads, .nope = c.nope, .v_dim = c.v_dim, .kv_lora = c.kv_lora, .q_stride = 0, .bits = w.kv_b.bits, .group = w.kv_b.group }, 5);
    e.dispatchGroups(mtl.Size.of(groups(c.v_dim, 4), @as(usize, rows) * c.mla_heads, 1), mtl.Size.of(128, 1, 1));
}

fn attendSegment(x: anytype, e: mtl.ComputeEncoder, s: *st.State, mi: usize, row0: u32, rows: u32, pos: u32) void {
    const c = x.c;
    const sc = x.sc;
    const p = &x.k.f32.?;
    const H = c.mla_heads;
    const lat = @as(usize, H) * c.kv_lora * 4;
    const stride = c.keyWidth();
    const plane = @as(usize, H) * stride * 4;
    var dense: u32 = 0;
    while (dense < rows and pos + dense + 1 <= c.i_topk) dense += 1;
    if (dense > 0) {
        const r: usize = row0;
        const args = AttnArgs{
            .rows = dense,
            .heads = H,
            .kv_lora = c.kv_lora,
            .p0 = pos,
            .score_stride = stride,
            .max_keys = pos + dense,
            .key_width = stride,
            .key_length = pos + dense,
            .sparse = 0,
            .scale = attn_scale,
        };
        attendPass(p, e, s.mla[mi].keys, sc.ql.at(r * lat), sc.indices, sc.scores.at(r * plane), sc.probs.at(r * plane), sc.att.at(r * lat), args);
    }
    if (dense < rows) {
        const n = rows - dense;
        const r: usize = row0 + dense;
        const p0 = pos + dense;
        selectKeys(x, e, s, mi, sc.qp.at((r * c.qrProj() + H * c.nope) * 4), c.qrProj(), sc.iw.at(r * c.i_heads * 4), sc.sscore, sc.indices, n, p0);
        const args = AttnArgs{
            .rows = n,
            .heads = H,
            .kv_lora = c.kv_lora,
            .p0 = p0,
            .score_stride = stride,
            .max_keys = stride,
            .key_width = stride,
            .key_length = pos + rows,
            .sparse = 1,
            .scale = attn_scale,
        };
        attendPass(p, e, s.mla[mi].keys, sc.ql.at(r * lat), sc.indices, sc.scores.at(r * plane), sc.probs.at(r * plane), sc.att.at(r * lat), args);
    }
}

fn attendPass(p: *const Pipes, e: mtl.ComputeEncoder, keys: Ref, ql: Ref, indices: Ref, scores: Ref, probs: Ref, att: Ref, args: AttnArgs) void {
    e.setPipeline(p.mla_scores);
    bind(e, 0, .{ ql, keys, indices, scores });
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(groups(args.max_keys, 4), @as(usize, args.rows) * args.heads, 1), mtl.Size.of(128, 1, 1));
    e.setPipeline(p.mla_softmax_values);
    bind(e, 0, .{ scores, keys, indices, probs, att });
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(args.heads, args.rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn selectKeys(x: anytype, e: mtl.ComputeEncoder, s: *st.State, mi: usize, iq: Ref, q_stride: u32, iw: Ref, scores: Ref, indices: Ref, n: u32, p0: u32) void {
    const c = x.c;
    const k = x.k;
    const p = &k.f32.?;
    const s_stride = s.cap / c.kpool + 1;
    const most = (p0 + n) / c.kpool;
    e.setPipeline(p.index_scores);
    bind(e, 0, .{ iq, iw, s.mla[mi].pool, scores });
    e.setValue(IndexArgs{ .rows = n, .p0 = p0, .q_stride = q_stride, .w_stride = c.i_heads, .s_stride = s_stride, .i_heads = c.i_heads, .i_dim = c.i_dim, .kpool = c.kpool }, 4);
    e.dispatchGroups(mtl.Size.of(groups(most, 4), n, 1), mtl.Size.of(128, 1, 1));
    const sel = SelectArgs{ .p0 = p0, .top = c.i_topk / c.kpool, .width = c.keyWidth(), .s_stride = s_stride, .i_stride = c.keyWidth() };
    if (most > select_cap and most <= select_marks) {
        e.setPipeline(k.index_select);
        bind(e, 0, .{ scores, indices });
        e.setValue(sel, 2);
        return e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
    }
    const words = st.selectWords(s.cap, c.kpool);
    if (most > select_cap) {
        e.setPipeline(k.select_mark);
        bind(e, 0, .{ scores, x.sc.bits });
        e.setValue(sel, 2);
        e.setValue(words, 3);
        e.dispatchGroups(mtl.Size.of((most + select_span - 1) / select_span, n, 1), mtl.Size.of(256, 1, 1));
    }
    e.setPipeline(k.select_merge);
    bind(e, 0, .{ scores, indices });
    e.setValue(sel, 2);
    e.setValue(words, 3);
    bind(e, 4, .{x.sc.bits});
    e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(select_threads, 1, 1));
}

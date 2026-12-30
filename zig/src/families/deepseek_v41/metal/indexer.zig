//! An index source's selection for one launch: FP4 queries and weights, scores, candidate blocks, the top-512.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const scratch = @import("scratch.zig");
const pipelines = @import("pipelines.zig");
const segs_ = @import("segs.zig");
const kv = @import("kv.zig");

const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const Meta = scratch.Meta;
const g = pipelines.glue;
const cp = pipelines.compress;
const ix = pipelines.index;
const cand = pipelines.cand;
const tb = pipelines.topk_bounded;
const cv = ctx_.cv;
const attn_max = pipelines.attn.max_selected;

/// FP4 queries and weights to sel [rows][512] (cmask at a candidate source): a slot table makes it a dispatch a stage.
pub fn select(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, tab: ?Ref) !void {
    if (tab) |t| return selectAll(x, e, w, ratio, t);
    const c = x.c;
    const s = x.s;
    const l = w.layer;
    const qdim = c.index_heads * c.index_dim;
    var buf: [pipelines.max_rows]Ctx = undefined;
    for (x.parts(&buf)) |*px| {
        const keys = px.keys(ratio);
        if (keys > s.keys) return error.PastLimit;
        const vis = px.byRatio(Meta.vis, ratio);
        const scores = px.row(s.scores, s.keys * 4);
        const mask = px.row(s.cmask, s.blocks);
        if (keys > 0) {
            const src = px.slot.source(c, l).?;
            const masked = c.usesCandidates(l);
            try ix.encodeDecode(&x.p.index, e, cv(ix.Ref, px.row(s.ixqc, qdim / 2)), cv(ix.Ref, px.row(s.ixqs, qdim / 32)), cv(ix.Ref, px.row(s.ixw, c.index_heads * 2)), cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, scores), cv(ix.Ref, if (masked) mask else scores), .{
                .rows = px.rows,
                .keys = keys,
                .start = px.p0 + 1,
                .ratio = ratio,
                .mask_stride = if (masked) s.blocks else 0,
            });
            e.barrier();
            if (c.isCandidateSource(l)) {
                cand.encode(x.p.cand, e, scores, vis, px.row(s.bscore, s.blocks * 4), mask, px.rows, keys, s.blocks, c.candidate_blocks);
                e.barrier();
            }
        }
        const width = @max(keys, 1);
        top512(x, e, scores, vis, px.row(s.sel, attn_max * 4), px.row(s.bounds, s.chunks * 4), px.rows, width, keys);
    }
    e.barrier();
}

/// Every slot's rows at once, scores a row of s.keys: the scores, the candidate blocks, the top-512, barriers between.
fn selectAll(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, tab: Ref) !void {
    const c = x.c;
    const s = x.s;
    const l = w.layer;
    var most: u32 = 0;
    for (x.segs) |sg| most = @max(most, (sg.p0 + sg.n) / ratio);
    if (most > s.keys) return error.PastLimit;
    const vis = x.byRatio(Meta.vis, ratio);
    const slots = segs_.rowSlots(x);
    if (most > 0) {
        const masked = c.usesCandidates(l);
        const call: ix.Call = .{ .rows = x.rows, .keys = most, .ratio = ratio, .mask_stride = if (masked) s.blocks else 0 };
        try ix.encodeDecodeSegs(&x.p.index, e, cv(ix.Ref, s.ixqc), cv(ix.Ref, s.ixqs), cv(ix.Ref, s.ixw), cv(ix.Ref, s.scores), cv(ix.Ref, if (masked) s.cmask else s.scores), cv(ix.Ref, tab), cv(ix.Ref, slots), s.keys, call);
        e.barrier();
        if (c.isCandidateSource(l)) {
            cand.encodeSegs(x.p.cand_segs, e, s.scores, vis, s.bscore, s.cmask, tab, slots, x.rows, s.keys, s.blocks, c.candidate_blocks);
            e.barrier();
        }
    }
    top512(x, e, s.scores, vis, s.sel, s.bounds, x.rows, s.keys, most);
    e.barrier();
}

/// True when every segment fits inside `tf_topk512`'s `n <= 512` identity branch without reading `scores` or `cmask`.
pub fn canBypassScores(x: *const Ctx, w: *const weights.Layer, ratio: u32, segs: []const Ctx) bool {
    if (ratio == 0 or attn_max != 512 or attn_max > tb.long) return false;
    const check_ratio: u32 = if (x.c.isCandidateSource(w.layer)) 1 else ratio;
    if (segs_.many(x)) {
        for (x.segs) |sg| {
            const keys = (sg.p0 + sg.n) / check_ratio;
            if (keys > attn_max or (sg.p0 + sg.n) / ratio > x.s.keys) return false;
        }
        return true;
    }
    for (segs) |*px| {
        if (px.keys(check_ratio) > attn_max or px.keys(ratio) > x.s.keys) return false;
    }
    return true;
}

/// Emits only `tf_topk512` (`0..vis-1, -1..` into `s.sel`) without a trailing barrier so it rides an earlier wave.
pub fn selectIdentityNoBarrier(x: *const Ctx, e: mtl.ComputeEncoder, ratio: u32, tab: ?Ref) !void {
    const s = x.s;
    if (tab != null) {
        var most: u32 = 0;
        for (x.segs) |sg| most = @max(most, (sg.p0 + sg.n) / ratio);
        if (most > s.keys) return error.PastLimit;
        g.topk512(x.p.topk512, e, s.scores, x.byRatio(Meta.vis, ratio), s.sel, x.rows, s.keys);
        return;
    }
    var buf: [pipelines.max_rows]Ctx = undefined;
    for (x.parts(&buf)) |*px| {
        const keys = px.keys(ratio);
        if (keys > s.keys) return error.PastLimit;
        g.topk512(x.p.topk512, e, px.row(s.scores, s.keys * 4), px.byRatio(Meta.vis, ratio), px.row(s.sel, attn_max * 4), px.rows, @max(keys, 1));
    }
}

/// The top-512 of `rows` score rows `width` apart: past topk_bounded.long keys in the longest, by chunk bounds.
fn top512(x: *const Ctx, e: mtl.ComputeEncoder, scores: Ref, vis: Ref, sel: Ref, bounds: Ref, rows: u32, width: u32, most: u32) void {
    if (most <= tb.long) return g.topk512(x.p.topk512, e, scores, vis, sel, rows, width);
    tb.encode(&x.p.topk_bounded, e, cv(tb.Ref, scores), cv(tb.Ref, vis), cv(tb.Ref, sel), cv(tb.Ref, bounds), rows, width);
}

//! Ling's MLA mixer on CUDA, absorbed: projections in their loaded formats, roped latent cache, head gate, `dense`.
const std = @import("std");
const cuda = @import("cuda");
const graph = @import("graph.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");
const block_kda = @import("block_kda.zig");
const expanded = @import("block_mla_prompt.zig");

const glue = graph.glue;
const latent = graph.latent;
const ops = graph.ops;
const Ops = graph.Ops;
const Config = @import("config.zig").Config;
const kw = state.cache_width;
const lw = 512;

/// Room for a segment's rows: the sequence's cache and the scratch's attention partials (512-key chunks).
pub fn room(b: *const state.Buffers, st: *const state.State, rows: usize) !void {
    if (st.pos + rows > st.capacity or latent.chunksFor(st.pos + rows) > b.nch) return error.CacheFull;
}

/// The block on b.normed into b.y: q (lora pair or q_proj), latent and roped key into the cache, attention, gate.
pub fn block(o: Ops, b: *const state.Buffers, a: weights.Mla, ab: graph.Absorb, g: *const graph.Graph, mi: usize, segs: []const block_kda.Seg, rows: usize) !void {
    const c = &g.w.config;
    const D: usize = c.hidden;
    const H: usize = c.mla_heads;
    const qk: usize = c.qkDim();
    const nope: usize = c.nope;
    const dv: usize = c.v_dim;
    if (c.kv_lora != lw or nope != 128 or dv != 128 or c.rope_dim != ops.rope_width) return error.LatentShape;
    if (a.q_a) |qa| {
        const ql: usize = c.q_lora;
        try o.mm(qa, b.normed, D, rows, b.qa_in);
        try glue.rmsnorm(o.set(), o.s, b.qa_in, ql, a.q_a_norm, b.qr, ql, null, c.eps, rows, ql);
        try o.mm(a.q_b.?, b.qr, ql, rows, b.q);
    } else try o.mm(a.q.?, b.normed, D, rows, b.q);
    const kvs = a.kv_a.outputs(); // kv_a's rows: 576, or an EXL3 pack's 640 (its padding read past)
    try o.mm(a.kv_a, b.normed, D, rows, b.kv);
    try glue.rmsnorm(o.set(), o.s, b.kv, kvs, a.kv_a_norm, b.lat, kw, null, c.eps, rows, lw);
    if (a.gate) |gp| try o.mm(gp, b.normed, D, rows, b.g);
    const split = g.split;
    const wide = expanded.takes(o, b, split != null); // prompt rows in the expanded form: no absorb, no expand_v
    if (!wide) try ops.absorbQ(&o.m.ling, o.s, b.q, qk, ab.wk, b.qa, kw, rows, H, nope, lw);
    const scale = g.smScale();
    for (segs) |sg| try room(b, sg.st, sg.rows); // every segment before the first cache write
    for (segs) |sg| {
        const st = sg.st;
        const r = sg.row0;
        var rp = st.pos_dev; // the rope's first position: the cache's, moved by a check's rope_base or a picture's delta
        if (st.rope_base != 0) {
            try o.addI32(st.pos_dev, st.rope_base, b.at + 4);
            rp = b.at + 4;
        } else if (st.rope_shift != 0) {
            try o.addI32By(st.pos_dev, st.rope_shift, b.at + 4);
            rp = b.at + 4;
        }
        const qr: ops.RopeRows = if (wide) .{ .x = b.q + (r * H * qk + nope) * 2, .x_row = H * qk, .x_head = qk, .out = b.q + (r * H * qk + nope) * 2, .o_row = H * qk, .o_head = qk } else .{ .x = b.q + (r * H * qk + nope) * 2, .x_row = H * qk, .x_head = qk, .out = b.qa + (r * H * kw + lw) * 2, .o_row = H * kw, .o_head = kw };
        try turn(o, st, qr, sg.rows, H, rp, g);
        try turn(o, st, .{ .x = b.kv + (r * kvs + lw) * 2, .x_row = kvs, .x_head = 0, .out = b.lat + (r * kw + lw) * 2, .o_row = kw, .o_head = 0 }, sg.rows, 1, rp, g);
        // a split cache is written by pages: this rank's chunks to theirs, other ranks' rows to the spare page
        const t: latent.Table = if (split != null) .{ .pt = g.table, .ps = latent.chunk * kw * 2 } else .{};
        try latent.latentWrite(o.set(), o.s, b.lat + r * kw * 2, kw, st.cacheAt(mi), t, st.pos_dev, sg.rows, kw);
        if (split != null) continue; // every segment's rows written and queries roped before a split's attention
        if (wide) {
            try expanded.attend(o, b, a, g, mi, sg, scale);
            continue;
        }
        const skip = g.windowBase(st.pos) * latent.chunk; // keys the MTP layer's window leaves out
        const cache = st.cacheAt(mi) + skip * kw * 2;
        var r0: usize = 0;
        while (r0 < sg.rows) : (r0 += b.ar) {
            const m = @min(b.ar, sg.rows - r0);
            const at = try keysAt(o, b, st, r0, skip);
            const nch = @max(latent.chunksFor(st.pos + r0 + m - skip), o.nch_fix);
            const row = r + r0;
            try ops.attention(&o.m.ling, o.set(), o.s, b.qa + row * H * kw * 2, cache, at, b.partials, b.ol + row * H * lw * 2, b.dummy, m, H, lw, nch, scale);
        }
    }
    if (wide and split != null) {
        for (segs) |sg| try expanded.attend(o, b, a, g, mi, sg, scale);
    } else if (split) |s| try splitAttention(o, b, g, mi, segs, rows, scale, s);
    if (!wide) try ops.expandV(&o.m.ling, o.s, b.ol, ab.wv, b.vn, rows, H, dv, lw);
    if (a.gate != null) try o.gate(b.vn, b.g, H, rows, H, dv);
    try o.mm(a.o, b.vn, H * dv, rows, b.y);
}

/// The device position row r0's attention reads keys below: the sequence's, less the window's skipped keys.
fn keysAt(o: Ops, b: *const state.Buffers, st: *const state.State, r0: usize, skip: usize) !u64 {
    if (r0 == 0 and skip == 0) return st.pos_dev;
    try o.addI32By(st.pos_dev, @as(i64, @intCast(r0)) - @as(i64, @intCast(skip)), b.at);
    return b.at;
}

/// Split-cache attention: every head over this rank's chunks, merged, swapped, then merged across the two ranks.
fn splitAttention(o: Ops, b: *const state.Buffers, g: *const graph.Graph, mi: usize, segs: []const block_kda.Seg, rows: usize, scale: f32, s: state.Split) !void {
    const tp = g.tp orelse return error.BadWorld;
    const att = b.att orelse return error.AttScratch;
    if (s.world != 2 or tp.world != 2 or att.split == null) return error.BadWorld;
    const H: usize = g.w.config.mla_heads;
    const q_rows = rows * H * kw * 2; // one rank's absorbed queries for the forward's rows
    try tp.allGather(o.s, b.qa, att.qa_all, q_rows);
    const peer = 1 - s.rank;
    const k = &o.m.ling.mla;
    const part: cuda.mla.Partials = .{ .po = b.partials.po, .pm = b.partials.pm, .pl = b.partials.pl };
    for (segs) |sg| {
        const st = sg.st;
        const base = g.windowBase(st.pos); // a whole step of chunks, even: each rank keeps its chunks
        const skip = base * latent.chunk;
        const cache = st.cacheAt(mi) + base / s.world * latent.chunk * kw * 2;
        var r0: usize = 0;
        while (r0 < sg.rows) : (r0 += b.ar) {
            const m = @min(b.ar, sg.rows - r0);
            const at = try keysAt(o, b, st, r0, skip);
            const nloc = s.owned(@max(latent.chunksFor(st.pos + r0 + m - skip), o.nch_fix));
            const row = sg.row0 + r0;
            const po = m * H * lw * 4; // a rank's merged o for these rows; then its m and l, m * H * 4 each
            const ml = m * H * 4;
            const sent: cuda.mla.Partials = .{ .po = att.sent.po, .pm = att.sent.pm, .pl = att.sent.pl };
            try k.chunksSplit(o.s, att.qa_all + peer * q_rows + row * H * kw * 2, cache, at, part, m, H, nloc, scale, s.world, s.rank);
            try k.mergePart(o.s, part, sent, m, H, nloc);
            try tp.allGather(o.s, att.sent.po, att.got.po, po);
            try tp.allGather(o.s, att.sent.pm, att.got.pm, ml);
            try tp.allGather(o.s, att.sent.pl, att.got.pl, ml);
            try k.chunksSplit(o.s, att.qa_all + s.rank * q_rows + row * H * kw * 2, cache, at, part, m, H, nloc, scale, s.world, s.rank);
            const own: cuda.mla.Partials = .{ .po = att.got.po + s.rank * po, .pm = att.got.pm + s.rank * ml, .pl = att.got.pl + s.rank * ml };
            try k.mergePart(o.s, part, own, m, H, nloc); // over the copy of `sent` the gather left here
            const got: latent.Partials = .{ .po = att.got.po, .pm = att.got.pm, .pl = att.got.pl };
            try latent.merge(o.set(), o.s, got, b.ol + row * H * lw * 2, b.dummy, m, H, lw, s.world, false);
        }
    }
}

/// The rope on a segment's rows: at their own time, height and width while a picture prompt runs, else from `rp`.
fn turn(o: Ops, st: *const state.State, v: ops.RopeRows, rows: usize, heads: usize, rp: u64, g: *const graph.Graph) !void {
    if (st.rope3 != 0) return ops.rope3(&o.m.ling, o.s, v, rows, heads, st.rope3 + st.pos * 4, st.rope3_n, g.freq, g.rope_scale);
    try ops.rope(&o.m.ling, o.s, v, rows, heads, rp, g.freq, g.rope_scale);
}

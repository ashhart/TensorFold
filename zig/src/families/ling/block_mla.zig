//! Ling MLA mixer on CUDA (absorbed): projections in loaded formats, roped latent cache, head gate, `dense`.
const std = @import("std");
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
    if (st.pos + rows > st.capacity) return error.CacheFull;
    if (st.has_csa) {
        if (st.csa_max_blocks > b.csa_max_blocks or b.csa_rows == 0) return error.CacheFull;
    } else if (latent.chunksFor(st.pos + rows) > b.nch) return error.CacheFull;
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
    const wide = !c.hasCsaIndexer() and a.kv_b != null and expanded.takes(o, b);
    if (!wide) try ops.absorbQ(&o.m.ling, o.s, b.q, qk, ab.wk, b.qa, kw, rows, H, nope, lw);
    if (a.indexer) |idx| {
        try o.mm(idx.wk, b.normed, D, rows, b.csa_wk);
        if (idx.wk_gate) |wg| try o.mm(wg, b.normed, D, rows, b.csa_wkg);
        const q_in = if (a.q_a != null) b.qr else b.normed;
        const q_ld: usize = if (a.q_a != null) c.q_lora else D;
        try o.mm(idx.wq_b, q_in, q_ld, rows, b.csa_q);
        try o.mm(idx.weights_proj, b.normed, D, rows, b.csa_w);
    }
    const scale = c.smScale();
    for (segs) |sg| try room(b, sg.st, sg.rows); // every segment before the first cache write
    const hw_n: u32 = c.mrope_section[1] + c.mrope_section[2];
    for (segs) |sg| {
        const st = sg.st;
        const r = sg.row0;
        const use_mrope = st.mrope_pos3 != 0 and st.pos < st.mrope_frame_end;
        const shift: i32 = @as(i32, @intCast(st.rope_base)) + st.mrope_delta;
        var rp = st.pos_dev;
        if (!use_mrope and shift != 0) {
            try o.addI32Signed(st.pos_dev, shift, b.at + 4);
            rp = b.at + 4;
        }
        const qr: ops.RopeRows = if (wide) .{ .x = b.q + (r * H * qk + nope) * 2, .x_row = H * qk, .x_head = qk, .out = b.q + (r * H * qk + nope) * 2, .o_row = H * qk, .o_head = qk } else .{ .x = b.q + (r * H * qk + nope) * 2, .x_row = H * qk, .x_head = qk, .out = b.qa + (r * H * kw + lw) * 2, .o_row = H * kw, .o_head = kw };
        const kr: ops.RopeRows = .{ .x = b.kv + (r * kvs + lw) * 2, .x_row = kvs, .x_head = 0, .out = b.lat + (r * kw + lw) * 2, .o_row = kw, .o_head = 0 };
        if (use_mrope) {
            try o.mrope(qr, sg.rows, H, st.pos_dev, st.mrope_pos3, st.mrope_frame_end, st.mrope_delta, hw_n, g.freq);
            try o.mrope(kr, sg.rows, 1, st.pos_dev, st.mrope_pos3, st.mrope_frame_end, st.mrope_delta, hw_n, g.freq);
        } else {
            try ops.rope(&o.m.ling, o.s, qr, sg.rows, H, rp, g.freq, 1);
            try ops.rope(&o.m.ling, o.s, kr, sg.rows, 1, rp, g.freq, 1);
        }
        try latent.latentWrite(o.set(), o.s, b.lat + r * kw * 2, kw, st.cacheAt(mi), .{}, st.pos_dev, sg.rows, kw);
        if (wide) {
            try expanded.attend(o, b, a, g, mi, sg, scale);
            continue;
        }
        if (a.indexer) |idx| {
            if (c.index_head_dim != 128 or c.index_compress_ratio != 4 or c.indexBudget() == 0 or c.indexBudget() > 512) return error.LatentShape;
            const idx_h: usize = c.index_n_heads;
            const idx_d: usize = c.index_head_dim;
            const q_seg = b.csa_q + r * idx_h * idx_d * 2;
            const qi: ops.RopeRows = .{ .x = q_seg, .x_row = idx_h * idx_d, .x_head = idx_d, .out = q_seg, .o_row = idx_h * idx_d, .o_head = idx_d };
            if (use_mrope) {
                try o.mrope(qi, sg.rows, idx_h, st.pos_dev, st.mrope_pos3, st.mrope_frame_end, st.mrope_delta, hw_n, g.freq);
            } else {
                try ops.rope(&o.m.ling, o.s, qi, sg.rows, idx_h, rp, g.freq, 1);
            }
            try o.csaUpdateKeys(b.csa_wk + r * idx_d * 2, if (idx.wk_gate != null) b.csa_wkg + r * idx_d * 2 else 0, idx.wk_gate_ape, idx.k_norm_w, idx.k_norm_b, g.freq, st.pos_dev, st.idxRawKAt(mi), st.idxRawGAt(mi), st.idxCacheAt(mi), sg.rows, st.csa_max_blocks, c.index_compress_ratio, st.rope_base, c.index_k_norm_layernorm, c.index_weighted_pooling, c.index_k_norm_eps, st.mrope_pos3, st.mrope_frame_end, st.mrope_delta, hw_n);
            var r0: usize = 0;
            while (r0 < sg.rows) : (r0 += b.csa_rows) {
                const m = @min(b.csa_rows, sg.rows - r0);
                var at = st.pos_dev;
                if (r0 > 0) {
                    try o.addI32(st.pos_dev, r0, b.at);
                    at = b.at;
                }
                const row = r + r0;
                const scored = @min(st.csa_max_blocks, @max((st.pos + r0 + m) / c.index_compress_ratio, o.csa_blks_fix));
                if (scored > c.indexBudget()) {
                    try o.csaScore(b.csa_q + row * idx_h * idx_d * 2, b.csa_w + row * idx_h * 2, st.idxCacheAt(mi), at, b.csa_scores, m, scored, c.index_n_heads, c.index_compress_ratio, c.indexBudget(), b.csa_max_blocks, st.csa_max_blocks);
                }
                try o.csaTopkExpand(b.csa_scores, at, b.csa_tokens, b.csa_counts, m, c.index_compress_ratio, c.indexBudget(), b.csa_max_blocks, b.csa_tok_w, st.csa_max_blocks);
                const sparse_nch = if (o.csa_blks_fix == 0) @min(b.nch, latent.chunksFor(st.pos + r0 + m)) else b.nch;
                try ops.attentionSparse(&o.m.ling, o.set(), o.s, b.qa + row * H * kw * 2, st.cacheAt(mi), at, b.csa_tokens, b.csa_counts, b.csa_tok_w, b.partials, b.ol + row * H * lw * 2, b.dummy, m, H, lw, sparse_nch, scale);
            }
            continue;
        }
        var r0: usize = 0;
        while (r0 < sg.rows) : (r0 += b.ar) {
            const m = @min(b.ar, sg.rows - r0);
            var at = st.pos_dev;
            if (r0 > 0) {
                try o.addI32(st.pos_dev, r0, b.at);
                at = b.at;
            }
            const nch = @max(latent.chunksFor(st.pos + r0 + m), o.nch_fix);
            const row = r + r0;
            try ops.attention(&o.m.ling, o.set(), o.s, b.qa + row * H * kw * 2, st.cacheAt(mi), at, b.partials, b.ol + row * H * lw * 2, b.dummy, m, H, lw, nch, scale);
        }
    }
    if (!wide) try ops.expandV(&o.m.ling, o.s, b.ol, ab.wv, b.vn, rows, H, dv, lw);
    if (a.gate != null) try o.gate(b.vn, b.g, H, rows, H, dv);
    try o.mm(a.o, b.vn, H * dv, rows, b.y);
}

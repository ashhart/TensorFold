//! Official GLM-5.4 built-in MTP Layer 78 (num_nextn_predict_layers = 1) absorb and speculative drafting.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const wt = @import("weights.zig");
const kn = @import("kernels.zig");
const st = @import("state.zig");
const rd = @import("round.zig");
const fwd = @import("forward.zig");

pub const window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 131.4 },
    .{ .width = 2, .ms = 152.0 },
    .{ .width = 3, .ms = 172.0 },
    .{ .width = 4, .ms = 192.4 },
    .{ .width = 5, .ms = 214.0 },
    .{ .width = 6, .ms = 235.0 },
};
pub const prior = [_]f64{ 0.92, 0.88, 0.72, 0.55, 0.40 };

fn ceilDiv(a: u32, b: u32) usize {
    return @intCast((@as(u64, a) + b - 1) / b);
}

fn buildIndexArgs(model: *const wt.Model, state: *const st.State, sc: *const rd.Scratch, rows: u32) kn.IndexArgs {
    const c = &model.c;
    return .{
        .rows = rows,
        .ih = c.i_heads,
        .id = c.i_dim,
        .rope = c.rope,
        .topk = c.i_topk,
        .max_ctx = state.limits.max_ctx,
        .score_stride = @max(sc.max_ctx, 256),
        .eps = 1e-6,
        .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))),
        .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))),
    };
}

fn buildMlaArgs(model: *const wt.Model, state: *const st.State, rows: u32) kn.MlaArgs {
    const c = &model.c;
    return .{
        .rows = rows,
        .heads = c.heads,
        .nope = c.nope,
        .rope = c.rope,
        .v_dim = c.v_dim,
        .kv_lora = c.kv_lora,
        .kv_width = c.kv_lora + c.rope,
        .kvb_scale_cols = if (c.quant == .mxfp8) c.kv_lora / 32 else 0,
        .max_ctx = state.limits.max_ctx,
        .swa_window = c.loop_swa_window,
        .topk = c.i_topk,
        .is_dual = 0,
        .is_swa_store = 0,
        .eps = c.eps,
        .scale = c.attnScale(),
        .swa_cap = st.State.swaCap(c.*, state.limits),
    };
}

fn encodeAbsorbBody(
    model: *const wt.Model,
    k: *const kn.Kernels,
    state: *const st.State,
    sc: *const rd.Scratch,
    cb: mtl.CommandBuffer,
    enc_ptr: *mtl.ComputeEncoder,
    m: wt.MtpW,
    h_src: mtl.Buffer,
    h_src_off: usize,
    res_out: mtl.Buffer,
    xn_out: mtl.Buffer,
    rows: u32,
    vis: ?fwd.VisOverride,
) !void {
    const c = &model.c;
    const kv_buf = state.mtp_kv orelse return error.MissingMtpState;
    const idx_kv = state.mtp_index_kv orelse return error.MissingMtpState;
    const ix = m.layer.indexer orelse return error.MissingFullIndexer;

    try k.encodeEmbed(enc_ptr.*, sc.ids, model.embed, sc.mtp_emb, rows, c.hidden, c.vocab);
    enc_ptr.barrier();

    if (vis) |vo| {
        enc_ptr.end();
        const blit = cb.blit();
        const row_bytes: usize = @as(usize, c.hidden) * 2;
        for (vo.spans) |sp| {
            const sp_end = sp.pos + sp.count;
            const ch_end = vo.chunk_pos + rows;
            const lo = @max(sp.pos, vo.chunk_pos);
            const hi = @min(sp_end, ch_end);
            if (lo >= hi) continue;
            const n_copy = hi - lo;
            const src_off = (@as(usize, sp.src_row) + (lo - sp.pos)) * row_bytes;
            const dst_off = @as(usize, lo - vo.chunk_pos) * row_bytes;
            blit.copy(vo.rows_buf, src_off, sc.mtp_emb, dst_off, @as(usize, n_copy) * row_bytes);
        }
        blit.end();
        enc_ptr.* = cb.compute(.serial);
    }

    try k.encodeRmsStrided(enc_ptr.*, sc.mtp_emb, 0, m.enorm, sc.mtp_eh, 0, rows, c.hidden, c.hidden, c.hidden * 2, c.eps);
    try k.encodeRmsStrided(enc_ptr.*, h_src, h_src_off, m.hnorm, sc.mtp_eh, @as(usize, c.hidden) * 2, rows, c.hidden, c.hidden, c.hidden * 2, c.eps);
    enc_ptr.barrier();

    try k.encodeLinear(enc_ptr.*, sc.mtp_eh, m.eh_proj, res_out, rows, false);
    enc_ptr.barrier();
    try k.encodeRms(enc_ptr.*, res_out, m.layer.in_norm, xn_out, rows, c.hidden, c.eps);
    enc_ptr.barrier();

    try k.encodeLinear(enc_ptr.*, xn_out, m.layer.kv_a, sc.kv_a, rows, false);
    try k.encodeLinear(enc_ptr.*, xn_out, ix.wk, sc.idx_wk, rows, false);
    enc_ptr.barrier();

    const margs = buildMlaArgs(model, state, rows);
    const iargs = buildIndexArgs(model, state, sc, rows);
    enc_ptr.setPipeline(k.mla_kv_store);
    enc_ptr.setBuffer(sc.kv_a, 0, 0);
    enc_ptr.setBuffer(m.layer.kv_a_norm.buf, m.layer.kv_a_norm.off, 1);
    enc_ptr.setBuffer(model.inv_freq_buf, 0, 2);
    enc_ptr.setBuffer(model.axis_map_buf, 0, 3);
    enc_ptr.setBuffer(sc.row_meta, 0, 4);
    enc_ptr.setBuffer(kv_buf, 0, 5);
    enc_ptr.setValue(margs, 6);
    enc_ptr.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc_ptr.setPipeline(k.index_key);
    enc_ptr.setBuffer(sc.idx_wk, 0, 0);
    enc_ptr.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
    enc_ptr.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
    enc_ptr.setBuffer(model.inv_freq_buf, 0, 3);
    enc_ptr.setBuffer(model.axis_map_buf, 0, 4);
    enc_ptr.setBuffer(sc.row_meta, 0, 5);
    enc_ptr.setBuffer(idx_kv, 0, 6);
    enc_ptr.setValue(iargs, 7);
    enc_ptr.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc_ptr.barrier();
}

/// Absorb `rows` pairs into Layer 78 KV and indexer caches, keeping eh_proj and in_norm rows.
pub fn absorb(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *st.State,
    sc: *rd.Scratch,
    h_src: mtl.Buffer,
    h_src_off: usize,
    metas: []const kn.RowMeta,
    next_ids: []const u32,
    vis: ?fwd.VisOverride,
) !void {
    const m = model.mtp orelse return error.MissingMtp;
    const rows: u32 = @intCast(next_ids.len);
    if (rows == 0 or rows > sc.max_rows or metas.len != rows) return error.InvalidForwardRows;
    for (metas) |mt| {
        if (mt.slot >= state.limits.slots or mt.seq_pos >= state.limits.max_ctx) return error.ContextFull;
    }
    @memcpy(sc.ids.slice(u32, rows), next_ids);
    @memcpy(sc.row_meta.slice(kn.RowMeta, rows), metas);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBufferUnretained();
    var enc = cb.compute(.serial);
    var enc_open = true;
    errdefer if (enc_open) enc.end();
    try encodeAbsorbBody(model, k, state, sc, cb, &enc, m, h_src, h_src_off, sc.mtp_res, sc.mtp_xn, rows, vis);
    enc.end();
    enc_open = false;
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GlmLoopGpuFailed;
}

fn encodeFinishAndDraft(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *const st.State,
    sc: *const rd.Scratch,
    cb_ptr: *mtl.CommandBuffer,
    enc_ptr: *mtl.ComputeEncoder,
    enc_open: *bool,
    m: wt.MtpW,
    seq_pos: u32,
) !void {
    const c = &model.c;
    const lw = m.layer;
    const ix = lw.indexer orelse return error.MissingFullIndexer;
    const kv_buf = state.mtp_kv orelse return error.MissingMtpState;
    const idx_kv = state.mtp_index_kv orelse return error.MissingMtpState;
    const topk_bank = sc.topk_banks[0];
    const margs = buildMlaArgs(model, state, 1);
    const iargs = buildIndexArgs(model, state, sc, 1);

    try k.encodeLinear(enc_ptr.*, sc.x_norm, lw.q_a, sc.q_a, 1, false);
    try k.encodeLinearBf16F32(enc_ptr.*, sc.x_norm, 0, ix.weights_proj, sc.idx_wts, 1, c.hidden, c.i_heads, false);
    enc_ptr.barrier();

    try k.encodeRms(enc_ptr.*, sc.q_a, lw.q_a_norm, sc.q_a_norm, 1, c.q_lora, c.eps);
    enc_ptr.barrier();

    try k.encodeLinear(enc_ptr.*, sc.q_a_norm, ix.wq_b, sc.idx_wqb, 1, false);
    try k.encodeLinear(enc_ptr.*, sc.q_a_norm, lw.q_b, sc.q_b, 1, false);
    enc_ptr.barrier();

    enc_ptr.setPipeline(k.index_q_prep);
    enc_ptr.setBuffer(sc.idx_wqb, 0, 0);
    enc_ptr.setBuffer(model.inv_freq_buf, 0, 1);
    enc_ptr.setBuffer(model.axis_map_buf, 0, 2);
    enc_ptr.setBuffer(sc.row_meta, 0, 3);
    enc_ptr.setBuffer(sc.idx_q, 0, 4);
    enc_ptr.setValue(iargs, 5);
    enc_ptr.dispatchGroups(.{ .width = c.i_heads, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    if (lw.kv_b.s) |sref| {
        enc_ptr.setPipeline(k.mla_q_abs_mx);
        enc_ptr.setBuffer(sc.q_b, 0, 0);
        enc_ptr.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc_ptr.setBuffer(sref.buf, sref.off, 2);
        enc_ptr.setBuffer(model.inv_freq_buf, 0, 3);
        enc_ptr.setBuffer(model.axis_map_buf, 0, 4);
        enc_ptr.setBuffer(sc.row_meta, 0, 5);
        enc_ptr.setBuffer(sc.q_lat, 0, 6);
        enc_ptr.setBuffer(sc.q_rope, 0, 7);
        enc_ptr.setValue(margs, 8);
    } else {
        enc_ptr.setPipeline(k.mla_q_abs_bf);
        enc_ptr.setBuffer(sc.q_b, 0, 0);
        enc_ptr.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc_ptr.setBuffer(model.inv_freq_buf, 0, 2);
        enc_ptr.setBuffer(model.axis_map_buf, 0, 3);
        enc_ptr.setBuffer(sc.row_meta, 0, 4);
        enc_ptr.setBuffer(sc.q_lat, 0, 5);
        enc_ptr.setBuffer(sc.q_rope, 0, 6);
        enc_ptr.setValue(margs, 7);
    }
    enc_ptr.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 256), .height = c.heads, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc_ptr.barrier();

    const total_keys = seq_pos + 1;
    if (total_keys > c.i_topk) {
        enc_ptr.setPipeline(k.index_scores);
        enc_ptr.setBuffer(sc.idx_q, 0, 0);
        enc_ptr.setBuffer(sc.idx_wts, 0, 1);
        enc_ptr.setBuffer(idx_kv, 0, 2);
        enc_ptr.setBuffer(sc.row_meta, 0, 3);
        enc_ptr.setBuffer(sc.idx_scores, 0, 4);
        enc_ptr.setValue(iargs, 5);
        enc_ptr.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc_ptr.barrier();
    }

    enc_ptr.setPipeline(k.index_topk);
    enc_ptr.setBuffer(sc.idx_scores, 0, 0);
    enc_ptr.setBuffer(sc.row_meta, 0, 1);
    enc_ptr.setBuffer(topk_bank.indices, 0, 2);
    enc_ptr.setBuffer(topk_bank.nkeys, 0, 3);
    enc_ptr.setValue(iargs, 4);
    enc_ptr.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc_ptr.barrier();

    enc_ptr.setPipeline(k.mla_attend);
    enc_ptr.setBuffer(sc.q_lat, 0, 0);
    enc_ptr.setBuffer(sc.q_rope, 0, 1);
    enc_ptr.setBuffer(sc.row_meta, 0, 2);
    enc_ptr.setBuffer(topk_bank.indices, 0, 3);
    enc_ptr.setBuffer(topk_bank.nkeys, 0, 4);
    enc_ptr.setBuffer(kv_buf, 0, 5);
    enc_ptr.setBuffer(kv_buf, 0, 6);
    enc_ptr.setBuffer(sc.mla_partial, 0, 7);
    enc_ptr.setValue(margs, 8);
    enc_ptr.dispatchGroups(.{ .width = ceilDiv(c.heads, 4), .height = 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc_ptr.barrier();

    enc_ptr.setPipeline(k.mla_merge);
    enc_ptr.setBuffer(sc.mla_partial, 0, 0);
    enc_ptr.setBuffer(sc.o_lat, 0, 1);
    enc_ptr.setValue(margs, 2);
    enc_ptr.dispatchGroups(.{ .width = c.heads, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc_ptr.barrier();

    if (lw.kv_b.s) |sref| {
        enc_ptr.setPipeline(k.mla_v_up_mx);
        enc_ptr.setBuffer(sc.o_lat, 0, 0);
        enc_ptr.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc_ptr.setBuffer(sref.buf, sref.off, 2);
        enc_ptr.setBuffer(sc.o_v, 0, 3);
        enc_ptr.setValue(margs, 4);
    } else {
        enc_ptr.setPipeline(k.mla_v_up_bf);
        enc_ptr.setBuffer(sc.o_lat, 0, 0);
        enc_ptr.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc_ptr.setBuffer(sc.o_v, 0, 2);
        enc_ptr.setValue(margs, 3);
    }
    enc_ptr.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 8), .height = c.heads, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc_ptr.barrier();

    try k.encodeLinear(enc_ptr.*, sc.o_v, lw.o_proj, sc.h, 1, false);
    enc_ptr.barrier();

    try k.encodeAddRms(enc_ptr.*, sc.h, sc.residual, lw.post_norm, sc.x_norm, 1, c.hidden, c.eps, true);
    enc_ptr.barrier();

    switch (lw.mlp) {
        .moe => |mm| try fwd.runMoe(model, k, queue, sc, cb_ptr, enc_ptr, enc_open, mm, c.layers, 1, false),
        .dense => return error.MissingMtpMoe,
    }

    try k.encodeAddRms(enc_ptr.*, sc.h, sc.residual, m.shared_head_norm, sc.x_norm, 1, c.hidden, c.eps, true);
    enc_ptr.barrier();
    try k.encodeLinearBf16F32(enc_ptr.*, sc.x_norm, 0, model.lm_head, sc.logits, 1, c.hidden, c.vocab, false);
    enc_ptr.barrier();
    try k.encodeArgmax(enc_ptr.*, sc.logits, sc.tokens, c.vocab, 1);
}

/// Finish absorbed row `src_row` from sc.mtp_res/sc.mtp_xn, return drafted token, save next h into out_h.
pub fn finishOne(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *st.State,
    sc: *rd.Scratch,
    meta: kn.RowMeta,
    src_row: u32,
    out_h: mtl.Buffer,
    out_h_off: usize,
    chain_post_norm: bool,
) !u32 {
    const m = model.mtp orelse return error.MissingMtp;
    if (meta.slot >= state.limits.slots or meta.seq_pos >= state.limits.max_ctx) return error.ContextFull;
    const rb: usize = @as(usize, model.c.hidden) * 2;
    const off: usize = @as(usize, src_row) * rb;
    @memcpy(sc.residual.contents()[0..rb], sc.mtp_res.contents()[off .. off + rb]);
    @memcpy(sc.x_norm.contents()[0..rb], sc.mtp_xn.contents()[off .. off + rb]);
    sc.row_meta.slice(kn.RowMeta, 1)[0] = meta;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var cb = queue.commandBufferUnretained();
    var enc = cb.compute(.serial);
    var enc_open = true;
    errdefer if (enc_open) enc.end();
    try encodeFinishAndDraft(model, k, queue, state, sc, &cb, &enc, &enc_open, m, meta.seq_pos);
    enc.end();
    enc_open = false;
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GlmLoopGpuFailed;

    const next_h = if (chain_post_norm) sc.x_norm else sc.residual;
    @memcpy(out_h.contents()[out_h_off .. out_h_off + rb], next_h.contents()[0..rb]);
    return sc.tokens.slice(u32, 1)[0];
}

/// Fused single-row absorb + finish + draft (used for depth 2+ chained drafts or single-token prompt tail).
pub fn stepOne(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *st.State,
    sc: *rd.Scratch,
    meta: kn.RowMeta,
    h_src: mtl.Buffer,
    h_src_off: usize,
    tok: u32,
    out_h: mtl.Buffer,
    out_h_off: usize,
    chain_post_norm: bool,
) !u32 {
    const m = model.mtp orelse return error.MissingMtp;
    if (meta.slot >= state.limits.slots or meta.seq_pos >= state.limits.max_ctx) return error.ContextFull;
    sc.ids.slice(u32, 1)[0] = tok;
    sc.row_meta.slice(kn.RowMeta, 1)[0] = meta;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var cb = queue.commandBufferUnretained();
    var enc = cb.compute(.serial);
    var enc_open = true;
    errdefer if (enc_open) enc.end();
    try encodeAbsorbBody(model, k, state, sc, cb, &enc, m, h_src, h_src_off, sc.residual, sc.x_norm, 1, null);
    try encodeFinishAndDraft(model, k, queue, state, sc, &cb, &enc, &enc_open, m, meta.seq_pos);
    enc.end();
    enc_open = false;
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GlmLoopGpuFailed;

    const rb: usize = @as(usize, model.c.hidden) * 2;
    const next_h = if (chain_post_norm) sc.x_norm else sc.residual;
    @memcpy(out_h.contents()[out_h_off .. out_h_off + rb], next_h.contents()[0..rb]);
    return sc.tokens.slice(u32, 1)[0];
}

/// Absorb kept verify rows [0..n) and chain `want_d` drafts into `out_drafts[0..got]`.
pub fn draftFromVerify(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *st.State,
    sc: *rd.Scratch,
    slot: u32,
    h_off: usize,
    follow: []const u32,
    want_d: u32,
    out_drafts: []u32,
) !u32 {
    const n: u32 = @intCast(follow.len);
    const delta = state.streams[slot].rope_delta;
    const base_pos = state.streams[slot].mtp_pos;
    const max_ctx = state.limits.max_ctx;
    var a_metas: [512]kn.RowMeta = undefined;
    if (n == 0 or n > a_metas.len) return error.InvalidForwardRows;
    for (0..n) |j| {
        const pj = base_pos + @as(u32, @intCast(j));
        const rpj: u32 = @intCast(@as(i64, pj) + delta);
        a_metas[j] = .{ .slot = slot, .seq_pos = pj, .pos_t = rpj, .pos_h = rpj, .pos_w = rpj };
    }
    try absorb(model, k, queue, state, sc, sc.verify_h, h_off, a_metas[0..n], follow, null);
    state.streams[slot].mtp_pos = base_pos + n;
    if (want_d == 0) return 0;
    out_drafts[0] = try finishOne(model, k, queue, state, sc, a_metas[n - 1], n - 1, sc.mtp_h, 0, true);
    var got: u32 = 1;
    while (got < want_d) : (got += 1) {
        const pl = state.streams[slot].mtp_pos + got - 1;
        if (pl >= max_ctx) break;
        const rpl: u32 = @intCast(@as(i64, pl) + delta);
        const ml: kn.RowMeta = .{ .slot = slot, .seq_pos = pl, .pos_t = rpl, .pos_h = rpl, .pos_w = rpl };
        out_drafts[got] = try stepOne(model, k, queue, state, sc, ml, sc.mtp_h, 0, out_drafts[got - 1], sc.mtp_h, 0, true);
    }
    return got;
}

/// Absorb prompt tail hidden state `(last_h, h_off)` with `tok0` and chain `want_d` drafts.
pub fn draftFromPrompt(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *st.State,
    sc: *rd.Scratch,
    slot: u32,
    last_h: mtl.Buffer,
    h_off: usize,
    tok0: u32,
    want_d: u32,
    out_drafts: []u32,
) !u32 {
    const p0 = state.streams[slot].mtp_pos;
    const max_ctx = state.limits.max_ctx;
    if (p0 >= max_ctx) return 0;
    const delta = state.streams[slot].rope_delta;
    const rp0: u32 = @intCast(@as(i64, p0) + delta);
    const m0: kn.RowMeta = .{ .slot = slot, .seq_pos = p0, .pos_t = rp0, .pos_h = rp0, .pos_w = rp0 };
    if (want_d == 0) {
        try absorb(model, k, queue, state, sc, last_h, h_off, &.{m0}, &.{tok0}, null);
        state.streams[slot].mtp_pos = p0 + 1;
        return 0;
    }
    out_drafts[0] = try stepOne(model, k, queue, state, sc, m0, last_h, h_off, tok0, sc.mtp_h, 0, true);
    state.streams[slot].mtp_pos = p0 + 1;
    var got: u32 = 1;
    while (got < want_d) : (got += 1) {
        const pl = p0 + got;
        if (pl >= max_ctx) break;
        const rpl: u32 = @intCast(@as(i64, pl) + delta);
        const ml: kn.RowMeta = .{ .slot = slot, .seq_pos = pl, .pos_t = rpl, .pos_h = rpl, .pos_w = rpl };
        out_drafts[got] = try stepOne(model, k, queue, state, sc, ml, sc.mtp_h, 0, out_drafts[got - 1], sc.mtp_h, 0, true);
    }
    return got;
}

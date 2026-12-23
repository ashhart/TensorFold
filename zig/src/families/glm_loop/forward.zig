//! Complete GLM-5.4 (glm_loop) 106-effective-slot forward pass with dual-bank Cycle-1 SWA MLA and LRU MoE.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wt = @import("weights.zig");
const kn = @import("kernels.zig");
const st = @import("state.zig");
const rd = @import("round.zig");
const ec = @import("expert_cache.zig");
const ep_split = @import("ep_split.zig");

pub const LogitsMode = enum {
    none,
    last_row,
    all_rows,
};

pub const VisSpan = struct {
    pos: u32,
    count: u32,
    src_row: u32,
};

pub const VisOverride = struct {
    rows_buf: mtl.Buffer,
    spans: []const VisSpan,
    chunk_pos: u32,
};

fn ceilDiv(a: u32, b: u32) usize {
    return @intCast((@as(u64, a) + b - 1) / b);
}

fn encodeIndexFull(
    model: *const wt.Model,
    k: *const kn.Kernels,
    state: *const st.State,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    ix: wt.IndexerW,
    phys: u32,
    topk_bank: rd.TopkBank,
    rows: u32,
    max_seq_pos: u32,
) !void {
    const c = &model.c;
    const idx_kv_idx = c.fullIndexerBank(phys) orelse return error.MissingFullIndexer;
    const idx_kv = state.index_kv[idx_kv_idx];

    // 1) wq_b(q_a_norm) -> idx_wqb, wk(x_norm) -> idx_wk, weights_proj(x_norm) -> idx_wts
    try k.encodeLinear(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows);
    try k.encodeLinear(enc, sc.x_norm, ix.wk, sc.idx_wk, rows);
    try k.encodeLinearBf16F32(enc, sc.x_norm, 0, ix.weights_proj, sc.idx_wts, rows, c.hidden, c.i_heads);
    enc.barrier();

    const score_stride: u32 = @max(sc.max_ctx, 256);
    const iargs: kn.IndexArgs = .{
        .rows = rows,
        .ih = c.i_heads,
        .id = c.i_dim,
        .rope = c.rope,
        .topk = c.i_topk,
        .max_ctx = state.limits.max_ctx,
        .score_stride = score_stride,
        .eps = 1e-6,
        .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))),
        .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))),
    };

    // 2) index_key (LayerNorm + MRoPE + WHT -> index_kv) and index_q_prep (MRoPE + WHT -> idx_q)
    enc.setPipeline(k.index_key);
    enc.setBuffer(sc.idx_wk, 0, 0);
    enc.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
    enc.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
    enc.setBuffer(model.inv_freq_buf, 0, 3);
    enc.setBuffer(model.axis_map_buf, 0, 4);
    enc.setBuffer(sc.row_meta, 0, 5);
    enc.setBuffer(idx_kv, 0, 6);
    enc.setValue(iargs, 7);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setPipeline(k.index_q_prep);
    enc.setBuffer(sc.idx_wqb, 0, 0);
    enc.setBuffer(model.inv_freq_buf, 0, 1);
    enc.setBuffer(model.axis_map_buf, 0, 2);
    enc.setBuffer(sc.row_meta, 0, 3);
    enc.setBuffer(sc.idx_q, 0, 4);
    enc.setValue(iargs, 5);
    enc.dispatchGroups(.{ .width = c.i_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    // 3) If any row exceeds topk keys, compute scores across [0..max_seq_pos]
    const total_keys = max_seq_pos + 1;
    if (total_keys > c.i_topk) {
        enc.setPipeline(k.index_scores);
        enc.setBuffer(sc.idx_q, 0, 0);
        enc.setBuffer(sc.idx_wts, 0, 1);
        enc.setBuffer(idx_kv, 0, 2);
        enc.setBuffer(sc.row_meta, 0, 3);
        enc.setBuffer(sc.idx_scores, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }

    // 4) Top-K selection into topk_bank (fast-paths 0..seq_pos when seq_pos + 1 <= topk)
    enc.setPipeline(k.index_topk);
    enc.setBuffer(sc.idx_scores, 0, 0);
    enc.setBuffer(sc.row_meta, 0, 1);
    enc.setBuffer(topk_bank.indices, 0, 2);
    enc.setBuffer(topk_bank.nkeys, 0, 3);
    enc.setValue(iargs, 4);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
}

fn encodeAttention(
    model: *const wt.Model,
    k: *const kn.Kernels,
    state: *const st.State,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    slot: u32,
    phys: u32,
    rows: u32,
    max_seq_pos: u32,
) !void {
    const c = &model.c;
    const lw = model.layers[phys];
    const is_later = c.isLaterCycle(slot);
    const kv_w = c.kv_lora + c.rope;
    const topk_bank = sc.topk_banks[sc.anchor_bank[slot]];

    // Q_a and KV_a projections in parallel
    try k.encodeLinear(enc, sc.x_norm, lw.q_a, sc.q_a, rows);
    try k.encodeLinear(enc, sc.x_norm, lw.kv_a, sc.kv_a, rows);
    enc.barrier();

    // q_a_layernorm -> q_a_norm; kv_a -> kv_cache (full bank or Cycle-1 SWA ring bank)
    try k.encodeRms(enc, sc.q_a, lw.q_a_norm, sc.q_a_norm, rows, c.q_lora, c.eps);

    const cache_a = state.full_kv[phys];
    const cache_b = if (c.laterCycleIdx(slot)) |lc| state.swa_kv[lc] else cache_a;
    const store_cache = if (is_later) cache_b else cache_a;

    const margs: kn.MlaArgs = .{
        .rows = rows,
        .heads = c.heads,
        .nope = c.nope,
        .rope = c.rope,
        .v_dim = c.v_dim,
        .kv_lora = c.kv_lora,
        .kv_width = kv_w,
        .kvb_scale_cols = if (c.quant == .mxfp8) c.kv_lora / 32 else 0,
        .max_ctx = state.limits.max_ctx,
        .swa_window = c.loop_swa_window,
        .topk = c.i_topk,
        .is_dual = @intFromBool(is_later),
        .is_swa_store = @intFromBool(is_later),
        .eps = c.eps,
        .scale = c.attnScale(),
        .swa_cap = st.State.swaCap(c.*, state.limits),
    };

    enc.setPipeline(k.mla_kv_store);
    enc.setBuffer(sc.kv_a, 0, 0);
    enc.setBuffer(lw.kv_a_norm.buf, lw.kv_a_norm.off, 1);
    enc.setBuffer(model.inv_freq_buf, 0, 2);
    enc.setBuffer(model.axis_map_buf, 0, 3);
    enc.setBuffer(sc.row_meta, 0, 4);
    enc.setBuffer(store_cache, 0, 5);
    enc.setValue(margs, 6);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    // Full indexer (only on non-later-cycle full-indexer layers; Cycle 1 reuses Cycle 0's Top-K bank)
    if (!is_later) {
        if (lw.indexer) |ix| {
            try encodeIndexFull(model, k, state, sc, enc, ix, phys, topk_bank, rows, max_seq_pos);
        }
    }

    // q_b_proj(q_a_norm) -> q_b
    try k.encodeLinear(enc, sc.q_a_norm, lw.q_b, sc.q_b, rows);
    enc.barrier();

    // Q absorb + MRoPE -> q_lat, q_rope
    if (lw.kv_b.s) |sref| {
        const use_nax_q = k.use_nax and rows > 16 and (c.nope % 32) == 0 and (c.kv_lora % 32) == 0 and k.nax_mla_q_abs_mx != null;
        enc.setPipeline(if (use_nax_q) k.nax_mla_q_abs_mx.? else k.mla_q_abs_mx);
        enc.setBuffer(sc.q_b, 0, 0);
        enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc.setBuffer(sref.buf, sref.off, 2);
        enc.setBuffer(model.inv_freq_buf, 0, 3);
        enc.setBuffer(model.axis_map_buf, 0, 4);
        enc.setBuffer(sc.row_meta, 0, 5);
        enc.setBuffer(sc.q_lat, 0, 6);
        enc.setBuffer(sc.q_rope, 0, 7);
        enc.setValue(margs, 8);
        if (use_nax_q) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 64), .height = c.heads, .depth = ceilDiv(rows, 64) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 256), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 256, .height = 1, .depth = 1 });
        }
    } else {
        enc.setPipeline(k.mla_q_abs_bf);
        enc.setBuffer(sc.q_b, 0, 0);
        enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc.setBuffer(model.inv_freq_buf, 0, 2);
        enc.setBuffer(model.axis_map_buf, 0, 3);
        enc.setBuffer(sc.row_meta, 0, 4);
        enc.setBuffer(sc.q_lat, 0, 5);
        enc.setBuffer(sc.q_rope, 0, 6);
        enc.setValue(margs, 7);
        enc.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 256), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 256, .height = 1, .depth = 1 });
    }
    enc.barrier();

    // Split-K sparse MLA attend (Bank A splits 0..15 + Bank B SWA split 16 on Cycle 1)
    const n_splits: usize = if (is_later) 17 else 16;
    enc.setPipeline(k.mla_attend);
    enc.setBuffer(sc.q_lat, 0, 0);
    enc.setBuffer(sc.q_rope, 0, 1);
    enc.setBuffer(sc.row_meta, 0, 2);
    enc.setBuffer(topk_bank.indices, 0, 3);
    enc.setBuffer(topk_bank.nkeys, 0, 4);
    enc.setBuffer(cache_a, 0, 5);
    enc.setBuffer(cache_b, 0, 6);
    enc.setBuffer(sc.mla_partial, 0, 7);
    enc.setValue(margs, 8);
    enc.dispatchGroups(.{ .width = ceilDiv(c.heads, 4), .height = n_splits, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    // Exact LSE split merge -> o_lat
    enc.setPipeline(k.mla_merge);
    enc.setBuffer(sc.mla_partial, 0, 0);
    enc.setBuffer(sc.o_lat, 0, 1);
    enc.setValue(margs, 2);
    enc.dispatchGroups(.{ .width = c.heads, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    // V up-projection -> o_v [rows, heads * v_dim]
    if (lw.kv_b.s) |sref| {
        const use_nax_v = k.use_nax and rows > 16 and (c.kv_lora % 32) == 0 and (c.v_dim % 32) == 0 and k.nax_mla_v_up_mx != null;
        enc.setPipeline(if (use_nax_v) k.nax_mla_v_up_mx.? else k.mla_v_up_mx);
        enc.setBuffer(sc.o_lat, 0, 0);
        enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc.setBuffer(sref.buf, sref.off, 2);
        enc.setBuffer(sc.o_v, 0, 3);
        enc.setValue(margs, 4);
        if (use_nax_v) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 64), .height = c.heads, .depth = ceilDiv(rows, 64) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 8), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 256, .height = 1, .depth = 1 });
        }
    } else {
        enc.setPipeline(k.mla_v_up_bf);
        enc.setBuffer(sc.o_lat, 0, 0);
        enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc.setBuffer(sc.o_v, 0, 2);
        enc.setValue(margs, 3);
        enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 8), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 256, .height = 1, .depth = 1 });
    }
    enc.barrier();

    // Output projection -> sc.h
    try k.encodeLinear(enc, sc.o_v, lw.o_proj, sc.h, rows);
    enc.barrier();
}

fn encodeDenseMlp(
    k: *const kn.Kernels,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    w: wt.DenseMlpW,
    out_buf: mtl.Buffer,
    rows: u32,
) !void {
    try k.encodeLinear(enc, sc.x_norm, w.gate, sc.mlp_g, rows);
    try k.encodeLinear(enc, sc.x_norm, w.up, sc.mlp_u, rows);
    enc.barrier();
    try k.encodeSiluMul(enc, sc.mlp_g, sc.mlp_u, sc.mlp_act, rows, w.gate.out_dim);
    enc.barrier();
    try k.encodeLinear(enc, sc.mlp_act, w.down, out_buf, rows);
    enc.barrier();
}

pub fn runMoe(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    sc: *const rd.Scratch,
    cb_ptr: *mtl.CommandBuffer,
    enc_ptr: *mtl.ComputeEncoder,
    mm: wt.MoeMlpW,
    phys: u32,
    rows: u32,
) !void {
    const c = &model.c;
    if (model.remote_moe != null and model.remote_moe.?.ep_mode) {
        const rm = model.remote_moe.?;
        try k.encodeLinearBf16F32(enc_ptr.*, sc.x_norm, 0, mm.router_w, sc.moe_logits, rows, c.hidden, c.experts);
        enc_ptr.barrier();
        try k.encodeMoeRoute(enc_ptr.*, sc.moe_logits, mm.router_bias, sc.moe_pick, sc.moe_wts, rows, c.experts, c.topk, c.routed_scale);
        enc_ptr.end();
        cb_ptr.commit();
        cb_ptr.wait();
        if (cb_ptr.failure() != null) return error.GlmLoopGpuFailed;

        const pick_n: usize = @as(usize, rows) * c.topk;
        const pick = sc.moe_pick.slice(u32, pick_n);
        const wts = sc.moe_wts.slice(f32, pick_n);
        const x_bytes = sc.x_norm.contents()[0 .. @as(usize, rows) * c.hidden * 2];
        const seq = try rm.sendReq(phys, rows, pick, wts, x_bytes);

        const loc_wts = sc.ep_wts.slice(f32, pick_n);
        const jobs = sc.moe_jobs.slice(ec.MoeJob, c.experts);
        const pairs = sc.moe_pairs.slice(u32, pick_n);
        const n_loc = ep_split.prepareOwnedJobs(&model.experts, phys, pick, wts, loc_wts, rows, jobs, pairs);

        const run_gpu = (n_loc > 0 or mm.shared != null);
        if (run_gpu) {
            cb_ptr.* = queue.commandBufferUnretained();
            enc_ptr.* = cb_ptr.compute(.serial);
            if (mm.shared) |sh_w| try encodeDenseMlp(k, sc, enc_ptr.*, sh_w, sc.mlp_shared, rows);
            if (n_loc > 0) {
                try k.encodeMoeExperts(enc_ptr.*, &model.experts, phys, sc.x_norm, sc.moe_jobs, sc.moe_pairs, sc.moe_act, sc.moe_routed, n_loc, rows);
                enc_ptr.barrier();
                try k.encodeMoeCombine(enc_ptr.*, sc.moe_routed, sc.ep_wts, null, sc.h, rows, c.hidden, c.topk);
            }
            enc_ptr.end();
            cb_ptr.commit();
        }
        const rem_bytes = sc.ep_remote.contents()[0 .. @as(usize, rows) * c.hidden * 2];
        try rm.recvResp(seq, phys, rows, rem_bytes);
        if (run_gpu) {
            cb_ptr.wait();
            if (cb_ptr.failure() != null) return error.GlmLoopGpuFailed;
        }
        if (n_loc == 0) @memcpy(sc.h.contents()[0..rem_bytes.len], rem_bytes);
        cb_ptr.* = queue.commandBufferUnretained();
        enc_ptr.* = cb_ptr.compute(.serial);
        const elems = rows * c.hidden;
        if (n_loc > 0) {
            enc_ptr.setPipeline(k.add_inplace);
            enc_ptr.setBuffer(sc.h, 0, 0);
            enc_ptr.setBuffer(sc.ep_remote, 0, 1);
            enc_ptr.setValue(elems, 2);
            enc_ptr.dispatchGroups(.{ .width = ceilDiv(elems, 256), .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc_ptr.barrier();
        }
        if (mm.shared != null) {
            enc_ptr.setPipeline(k.add_inplace);
            enc_ptr.setBuffer(sc.h, 0, 0);
            enc_ptr.setBuffer(sc.mlp_shared, 0, 1);
            enc_ptr.setValue(elems, 2);
            enc_ptr.dispatchGroups(.{ .width = ceilDiv(elems, 256), .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc_ptr.barrier();
        }
        return;
    }
    const use_remote = if (model.remote_moe) |rm| phys >= rm.split_layer else false;
    const pinned_jb = if (!use_remote and c.experts <= 256) model.experts.pinnedJobsBuf(phys) else null;
    try k.encodeLinearBf16F32(enc_ptr.*, sc.x_norm, 0, mm.router_w, sc.moe_logits, rows, c.hidden, c.experts);
    enc_ptr.barrier();
    try k.encodeMoeRoute(enc_ptr.*, sc.moe_logits, mm.router_bias, sc.moe_pick, sc.moe_wts, rows, c.experts, c.topk, c.routed_scale);
    if (pinned_jb) |pjb| {
        if (mm.shared) |sh_w| try encodeDenseMlp(k, sc, enc_ptr.*, sh_w, sc.mlp_shared, rows);
        enc_ptr.barrier();
        const max_act: u32 = @min(rows * c.topk, c.experts);
        try k.encodeMoePackPinned(enc_ptr.*, sc.moe_pick, pjb, sc.moe_jobs, sc.moe_pairs, rows, c.topk, c.experts, max_act);
        enc_ptr.barrier();
        try k.encodeMoeExperts(enc_ptr.*, &model.experts, phys, sc.x_norm, sc.moe_jobs, sc.moe_pairs, sc.moe_act, sc.moe_routed, max_act, rows);
        enc_ptr.barrier();
        try k.encodeMoeCombine(enc_ptr.*, sc.moe_routed, sc.moe_wts, if (mm.shared != null) sc.mlp_shared else null, sc.h, rows, c.hidden, c.topk);
        enc_ptr.barrier();
        return;
    }
    if (!use_remote) if (mm.shared) |sh_w| {
        try encodeDenseMlp(k, sc, enc_ptr.*, sh_w, sc.mlp_shared, rows);
    };
    enc_ptr.end();
    cb_ptr.commit();
    cb_ptr.wait();
    if (cb_ptr.failure() != null) return error.GlmLoopGpuFailed;

    const pick = sc.moe_pick.slice(u32, @as(usize, rows) * c.topk);
    if (use_remote) {
        const rm = model.remote_moe.?;
        const wts = sc.moe_wts.slice(f32, @as(usize, rows) * c.topk);
        const x_bytes = sc.x_norm.contents()[0 .. @as(usize, rows) * c.hidden * 2];
        const seq = try rm.sendReq(phys, rows, pick, wts, x_bytes);

        if (mm.shared) |sh_w| {
            cb_ptr.* = queue.commandBufferUnretained();
            enc_ptr.* = cb_ptr.compute(.serial);
            try encodeDenseMlp(k, sc, enc_ptr.*, sh_w, sc.mlp_shared, rows);
            enc_ptr.end();
            cb_ptr.commit();
        }
        const h_bytes = sc.h.contents()[0 .. @as(usize, rows) * c.hidden * 2];
        try rm.recvResp(seq, phys, rows, h_bytes);
        if (mm.shared != null) {
            cb_ptr.wait();
            if (cb_ptr.failure() != null) return error.GlmLoopGpuFailed;
            cb_ptr.* = queue.commandBufferUnretained();
            enc_ptr.* = cb_ptr.compute(.serial);
            enc_ptr.setPipeline(k.add_inplace);
            enc_ptr.setBuffer(sc.h, 0, 0);
            enc_ptr.setBuffer(sc.mlp_shared, 0, 1);
            enc_ptr.setValue(rows * c.hidden, 2);
            enc_ptr.dispatchGroups(.{ .width = ceilDiv(rows * c.hidden, 256), .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc_ptr.barrier();
        } else {
            cb_ptr.* = queue.commandBufferUnretained();
            enc_ptr.* = cb_ptr.compute(.serial);
        }
    } else {
        const jobs = sc.moe_jobs.slice(ec.MoeJob, c.experts);
        const pairs = sc.moe_pairs.slice(u32, @as(usize, rows) * c.topk);
        const n_jobs = try model.experts.prepareLayerJobs(phys, pick, rows, jobs, pairs);

        cb_ptr.* = queue.commandBufferUnretained();
        enc_ptr.* = cb_ptr.compute(.serial);
        try k.encodeMoeExperts(enc_ptr.*, &model.experts, phys, sc.x_norm, sc.moe_jobs, sc.moe_pairs, sc.moe_act, sc.moe_routed, n_jobs, rows);
        enc_ptr.barrier();
        try k.encodeMoeCombine(enc_ptr.*, sc.moe_routed, sc.moe_wts, if (mm.shared != null) sc.mlp_shared else null, sc.h, rows, c.hidden, c.topk);
        enc_ptr.barrier();
    }
}

/// Execute full GLM-5.4 forward pass on GPU (with LRU expert paging on unpinned MoE layers).
pub fn run(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *st.State,
    sc: *rd.Scratch,
    metas: []const kn.RowMeta,
    ids: []const u32,
    logits_mode: LogitsMode,
    vis: ?VisOverride,
) !void {
    const rows: u32 = @intCast(ids.len);
    if (rows == 0 or rows > sc.max_rows or rows > state.limits.max_rows or metas.len != rows) return error.InvalidForwardRows;
    const c = &model.c;

    var max_seq_pos: u32 = 0;
    for (metas) |m| {
        if (m.slot >= state.limits.slots or m.seq_pos >= state.limits.max_ctx) return error.ContextFull;
        if (m.seq_pos > max_seq_pos) max_seq_pos = m.seq_pos;
    }

    @memcpy(sc.ids.slice(u32, rows), ids);
    @memcpy(sc.row_meta.slice(kn.RowMeta, rows), metas);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    var cb = queue.commandBufferUnretained();
    var enc = cb.compute(.serial);

    // 1) Embedding lookup (+ optional vision embedding splice)
    try k.encodeEmbed(enc, sc.ids, model.embed, sc.h, rows, c.hidden, c.vocab);
    enc.barrier();

    if (vis) |vo| {
        enc.end();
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
            blit.copy(vo.rows_buf, src_off, sc.h, dst_off, @as(usize, n_copy) * row_bytes);
        }
        blit.end();
        enc = cb.compute(.serial);
    }

    // 2) 106 effective layers (prelude -> cycle 0 -> cycle 1 -> coda)
    const eff = c.effectiveLayers();
    var has_res = false;
    for (0..eff) |slot_us| {
        const slot: u32 = @intCast(slot_us);
        const phys = c.slotToPhysical(slot);
        const lw = model.layers[phys];

        if (c.regionBoundaryIndex(slot)) |region| {
            const gate: ?wt.LoopGateW = if (region < c.loop_cycles) model.loop_gates[region] else null;
            try k.encodeEnterRegion(enc, sc.h, sc.residual, sc.cycle_input, sc.beta, gate, rows, c.hidden, has_res, region > 0);
            enc.barrier();
            has_res = false;
        }

        try k.encodeAddRms(enc, sc.h, sc.residual, lw.in_norm, sc.x_norm, rows, c.hidden, c.eps, has_res);
        enc.barrier();

        try encodeAttention(model, k, state, sc, enc, slot, phys, rows, max_seq_pos);

        try k.encodeAddRms(enc, sc.h, sc.residual, lw.post_norm, sc.x_norm, rows, c.hidden, c.eps, true);
        enc.barrier();

        switch (lw.mlp) {
            .dense => |dm| {
                try encodeDenseMlp(k, sc, enc, dm, sc.h, rows);
            },
            .moe => |mm| {
                try runMoe(model, k, queue, sc, &cb, &enc, mm, phys, rows);
            },
        }
        has_res = true;
    }

    // 3) Final boundary (if coda == 0) + final RMSNorm -> sc.x_norm
    if (c.firstCodaSlot() == eff) {
        try k.encodeEnterRegion(enc, sc.h, sc.residual, sc.cycle_input, sc.beta, null, rows, c.hidden, has_res, true);
        enc.barrier();
        has_res = false;
    }
    try k.encodeAddRms(enc, sc.h, sc.residual, model.norm, sc.x_norm, rows, c.hidden, c.eps, has_res);
    enc.barrier();

    // 4) Optional lm_head + GPU argmax
    switch (logits_mode) {
        .none => {},
        .last_row => {
            const last_off: usize = @as(usize, rows - 1) * c.hidden * 2;
            try k.encodeLinearBf16F32(enc, sc.x_norm, last_off, model.lm_head, sc.logits, 1, c.hidden, c.vocab);
            enc.barrier();
            try k.encodeArgmax(enc, sc.logits, sc.tokens, c.vocab, 1);
        },
        .all_rows => {
            try k.encodeLinearBf16F32(enc, sc.x_norm, 0, model.lm_head, sc.logits, rows, c.hidden, c.vocab);
            enc.barrier();
            try k.encodeArgmax(enc, sc.logits, sc.tokens, c.vocab, rows);
        },
    }

    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GlmLoopGpuFailed;
}

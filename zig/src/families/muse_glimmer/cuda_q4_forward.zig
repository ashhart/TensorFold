//! Meta fractional_q4 MMA forward pass for Muse-Glimmer-1.5-30B (fused QKVG, SwiGLU, Split-KV, cvec & taps).
const layout = @import("cuda_layout.zig");
const fwd = @import("cuda_forward.zig");
const Engine = fwd.Engine;
const Chain = fwd.Chain;

pub fn run(
    e: *Engine,
    chains: []const Chain,
    total_rows: usize,
    emit_from: usize,
    emit_count: usize,
    write_taps: bool,
    kv_only_final_layer: bool,
) !void {
    const q4_ops = e.q4_ops orelse return error.BuiltWithoutKernels;
    const qw = &(e.w.q4 orelse return error.UnsupportedDtype);
    const cfg = &e.w.config;
    const dt = cfg.dtype;
    const elem: u64 = dt.byteSize();
    const rows_u32: u32 = @intCast(total_rows);
    const h: u32 = @intCast(cfg.hidden);
    const q_dim: u32 = @intCast(cfg.heads * cfg.head_dim);
    const kv_dim: u32 = @intCast(cfg.kv_heads * cfg.head_dim);
    const inter: u32 = @intCast(cfg.intermediate);
    const vocab: u32 = @intCast(cfg.vocab);
    const rms_eps: f32 = @floatCast(cfg.rms_norm_eps);
    const post_eps: f32 = @floatCast(cfg.post_norm_eps);
    const qk_scale: f32 = @floatCast(cfg.qk_scale_factor);
    const q_row_bytes: u64 = @as(u64, q_dim) * elem;
    const kv_row_bytes: u64 = @as(u64, kv_dim) * elem;

    try q4_ops.launchEmbed(e.s, rows_u32, qw.embed.packed_ptr, qw.embed.scale_ptr, qw.embed.offset_ptr, e.sc.ids, e.sc.residual, h, vocab, rms_eps);
    try e.applyVisionOverrides(chains);
    try e.ops.launchCenteredRmsNorm(e.s, rows_u32, e.sc.residual, true, qw.layers[0].input_layernorm, e.sc.normed, h, rms_eps, dt);

    layer_loop: for (qw.layers, 0..) |ly, li| {
        const is_last = (li + 1 == qw.layers.len);
        try q4_ops.launchQkvgEx(
            e.s,
            e.sc.normed,
            ly.q_proj.mma,
            ly.q_proj.so,
            e.sc.q,
            q_dim,
            ly.k_proj.mma,
            ly.k_proj.so,
            e.sc.k,
            kv_dim,
            ly.v_proj.mma,
            ly.v_proj.so,
            e.sc.v,
            kv_dim,
            ly.gate_proj.mma,
            ly.gate_proj.so,
            e.sc.gate,
            q_dim,
            e.sc.q4_splitk,
            rows_u32,
            h,
            4,
        );

        const kv_slots = e.kv.slotsForLayer(li);
        const ring_win = e.kv.ringWindowForLayer(li);
        const is_full = cfg.isFull(li);
        const theta = if (is_full) 0.0 else cfg.layer_theta[li];
        var row_off: u64 = 0;
        for (chains) |c| {
            const c_rows: u32 = @intCast(c.tokens.len);
            const k_cache = e.kv.kPtr(c.slot, li);
            const v_cache = e.kv.vPtr(c.slot, li);
            const q_ptr = e.sc.q + row_off * q_row_bytes;
            const k_ptr = e.sc.k + row_off * kv_row_bytes;
            const v_ptr = e.sc.v + row_off * kv_row_bytes;
            const g_ptr = e.sc.gate + row_off * q_row_bytes;
            const a_ptr = e.sc.attn_out + row_off * q_row_bytes;
            const p_ptr = e.sc.positions + row_off * @sizeOf(i64);
            if (e.active_tree) {
                const tops = &(e.tree_ops orelse return error.BuiltWithoutKernels);
                try tops.launchRopeKvWriteTree(e.s, c_rows, q_ptr, k_ptr, v_ptr, k_cache, v_cache, p_ptr, e.sc.tree_base_dev, if (theta > 0.0) e.sc.rope_inv_freq else 0, @intCast(cfg.heads), @intCast(cfg.kv_heads), @intCast(cfg.head_dim), kv_slots, ring_win, qk_scale, rms_eps, dt);
            } else {
                try q4_ops.launchRopeKvWriteFast(e.s, c_rows, q_ptr, k_ptr, v_ptr, k_cache, v_cache, p_ptr, if (theta > 0.0) e.sc.rope_inv_freq else 0, @intCast(cfg.heads), @intCast(cfg.kv_heads), @intCast(cfg.head_dim), kv_slots, ring_win, qk_scale, rms_eps, dt);
            }
            if (is_last and kv_only_final_layer) break :layer_loop;
            try e.launchAttention(c_rows, q_ptr, k_cache, v_cache, g_ptr, a_ptr, p_ptr, kv_slots, ring_win, is_full);
            row_off += c_rows;
        }

        const o_sp = try q4_ops.launchGemmRawSplitk(e.s, e.sc.attn_out, ly.o_proj.mma, ly.o_proj.so, e.sc.sublayer, e.sc.q4_splitk, rows_u32, h, q_dim, false, 8);
        try q4_ops.launchPostNormResidualFusedEx(e.s, rows_u32, e.sc.residual, e.sc.sublayer, ly.post_attention_layernorm, 0, 0.0, 0, 0, -1, ly.pre_feedforward_layernorm, e.sc.normed, h, post_eps, rms_eps, true, dt, e.sc.q4_splitk, o_sp);

        try q4_ops.launchGateUpSwiglu(e.s, e.sc.normed, ly.mlp_gate_proj.mma, ly.mlp_gate_proj.so, ly.mlp_up_proj.mma, ly.mlp_up_proj.so, e.sc.mlp_act, rows_u32, inter, h);
        const dn_sp = try q4_ops.launchGemmRawSplitk(e.s, e.sc.mlp_act, ly.mlp_down_proj.mma, ly.mlp_down_proj.so, e.sc.sublayer, e.sc.q4_splitk, rows_u32, h, inter, false, 8);

        const next_w = if (is_last) qw.final_norm else qw.layers[li + 1].input_layernorm;
        const cv_ptr: u64 = if (e.cvec) |cv| cv.dirPtr(li) else 0;
        const cv_scale: f32 = if (e.cvec) |cv| cv.scale else 0.0;
        var tap_ptr: u64 = 0;
        var ntaps: u32 = 0;
        var tap_idx: i32 = -1;
        if (write_taps) if (e.drafter) |dr| if (dr.c.tapIndexOf(li)) |ti| {
            tap_ptr = dr.taps_buf;
            ntaps = dr.c.ntaps;
            tap_idx = ti;
        };
        try q4_ops.launchPostNormResidualFusedEx(
            e.s,
            rows_u32,
            e.sc.residual,
            e.sc.sublayer,
            ly.post_feedforward_layernorm,
            cv_ptr,
            cv_scale,
            tap_ptr,
            ntaps,
            tap_idx,
            next_w,
            e.sc.normed,
            h,
            post_eps,
            rms_eps,
            !is_last,
            dt,
            e.sc.q4_splitk,
            dn_sp,
        );
    }

    try emitLogitsTiled(e, emit_from, emit_count, true);
}

pub fn projectLogitTileOnly(e: *Engine, row_off: usize, tile_rows: usize) !void {
    try emitLogitsTiled(e, row_off, tile_rows, false);
}

pub fn emitLogitsTiled(e: *Engine, emit_from: usize, emit_count: usize, write_picks: bool) !void {
    const qw = &(e.w.q4 orelse return error.UnsupportedDtype);
    const q4_ops = e.q4_ops orelse return error.BuiltWithoutKernels;
    if (emit_count == 0) return;
    const tile_cap = layout.logitBufferRows(&e.w.config, e.max_batch_rows);
    if (tile_cap == 0 or emit_from > e.max_batch_rows or emit_count > e.max_batch_rows - emit_from) return error.BadWindow;
    if (write_picks and emit_count > e.max_logit_rows) return error.BadWindow;
    const cfg = &e.w.config;
    const h: u32 = @intCast(cfg.hidden);
    const vocab: u32 = @intCast(cfg.vocab);
    const h_row_bytes: u64 = @as(u64, h) * cfg.dtype.byteSize();
    const out_mult: f32 = @floatCast(cfg.output_multiplier);
    const softcap: f32 = @floatCast(cfg.final_logit_softcapping);
    var off: usize = 0;
    while (off < emit_count) {
        const tile: usize = @min(tile_cap, emit_count - off);
        const tile_u32: u32 = @intCast(tile);
        const tile_in = e.sc.normed + @as(u64, emit_from + off) * h_row_bytes;
        try q4_ops.launchGemm(e.s, tile_in, qw.lm_head.mma, qw.lm_head.so, e.sc.logits, tile_u32, vocab, h, true);
        try e.ops.launchLogitSoftcap(e.s, e.sc.logits, @as(u64, tile) * vocab, out_mult, softcap);
        if (write_picks) {
            const pick_off: u64 = @as(u64, off) * @sizeOf(u32);
            try e.ops.launchArgmaxF32(e.s, tile_u32, e.sc.logits, e.sc.pick_tokens + pick_off, e.sc.pick_nonfinite + pick_off, vocab);
        }
        off += tile;
    }
}

pub fn finishVerifyDraws(x: anytype, windows: anytype, out: anytype, picks: []const fwd.Pick, total: usize, prelaunched_w0: bool) !void {
    const wrote_taps = x.engine.drafter != null and total <= x.engine.drafter.?.max_ctx_rows;
    const row_bytes: u64 = @as(u64, x.engine.w.config.vocab) * @sizeOf(f32);
    const tile_cap: usize = @max(@as(usize, 1), layout.logitBufferRows(&x.engine.w.config, x.engine.max_batch_rows));
    const mask_words: usize = (x.engine.w.config.vocab + 31) / 32;
    var at: usize = 0;
    for (windows, out, 0..) |w, o, wi| {
        const l = x.lanes_map.getPtr(w.stream).?;
        l.last_wrote_taps = wrote_taps;
        const n = l.rows.items.len;
        const is_sampled = if (w.stream.sampling) |smp| smp.temperature > 0.0 else false;
        if (!is_sampled and w.masks.len == 0) {
            for (0..n) |r| o.sampled[r] = try x.drawToken(w.stream, 0, picks[at + r], w.positions[r], &.{});
        } else if (total <= tile_cap or x.engine.w.q4 == null) {
            const win_logits = x.engine.sc.logits + @as(u64, at) * row_bytes;
            if (w.masks.len == 0) if (x.topk) |*tk| if (tk.canUse(w.stream.sampling.?, n)) {
                const pre = prelaunched_w0 and wi == 0;
                if (!pre) try tk.launch(x.engine.s, win_logits, n, w.stream.sampling.?);
                try tk.finishBatch(x.engine.s, w.stream.sampling.?, n, picks[at..][0..n], w.positions, o.sampled[0..n], !pre);
                @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
                l.len = l.base + @as(u64, n);
                at += n;
                continue;
            };
            for (0..n) |r| {
                const mask = verifyMask(w.masks, r, mask_words);
                o.sampled[r] = try x.drawToken(w.stream, win_logits + @as(u64, r) * row_bytes, picks[at + r], w.positions[r], mask);
            }
        } else {
            var roff: usize = 0;
            while (roff < n) {
                const sub: usize = @min(tile_cap, n - roff);
                try projectLogitTileOnly(x.engine, at + roff, sub);
                if (w.masks.len == 0) if (x.topk) |*tk| if (tk.canUse(w.stream.sampling.?, sub)) {
                    try tk.launch(x.engine.s, x.engine.sc.logits, sub, w.stream.sampling.?);
                    try tk.finishBatch(x.engine.s, w.stream.sampling.?, sub, picks[at + roff ..][0..sub], w.positions[roff..][0..sub], o.sampled[roff..][0..sub], true);
                    roff += sub;
                    continue;
                };
                for (0..sub) |r| {
                    const mask = verifyMask(w.masks, roff + r, mask_words);
                    o.sampled[roff + r] = try x.drawToken(w.stream, x.engine.sc.logits + @as(u64, r) * row_bytes, picks[at + roff + r], w.positions[roff + r], mask);
                }
                roff += sub;
            }
        }
        @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
        l.len = l.base + @as(u64, n);
        at += n;
    }
}

fn verifyMask(masks: []const u32, row: usize, words: usize) []const u32 {
    return if (masks.len >= (row + 1) * words) masks[row * words ..][0..words] else &.{};
}

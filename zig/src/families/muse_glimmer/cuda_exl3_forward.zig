//! EXL3 (mcg/mul1/inst3) forward pass for Muse-Glimmer-1.5-30B CUDA using uniform 0-ULP exl3.Dense blocks.
const std = @import("std");
const cuda = @import("cuda");
const exl3_mod = @import("cuda_exl3.zig");
const fwd = @import("cuda_forward.zig");
const Engine = fwd.Engine;
const Chain = fwd.Chain;

pub const lm_head_tile_rows: usize = 16;
pub const lm_head_pad_rows: usize = lm_head_tile_rows - 1;

pub fn normedCapRows(max_batch_rows: usize) usize {
    return max_batch_rows + lm_head_pad_rows;
}

pub fn logitCapRows(max_logit_rows: usize) usize {
    return std.mem.alignForward(usize, max_logit_rows, lm_head_tile_rows);
}

/// Row count for BF16 `lm_head` tile `at`: stays fixed at 16 when padded `normed` and `logits` allow.
pub fn lmHeadTileRows(
    emit_from: usize,
    emit_count: usize,
    at: usize,
    normed_cap: usize,
    logit_cap: usize,
) u32 {
    const rem = emit_count - at;
    const can_pad = (emit_from + at + lm_head_tile_rows <= normed_cap) and (at + lm_head_tile_rows <= logit_cap);
    return if (can_pad) lm_head_tile_rows else @intCast(@min(rem, lm_head_tile_rows));
}

pub fn init(e: *Engine) !void {
    const ew = &(e.w.exl3 orelse return);
    var de = try cuda.exl3.Dense.load(e.d);
    errdefer de.unload();
    for (ew.layers) |ly| {
        inline for (.{ ly.q_proj, ly.k_proj, ly.v_proj, ly.gate_proj, ly.o_proj, ly.mlp_gate_proj, ly.mlp_up_proj, ly.mlp_down_proj }) |pr| {
            if (pr == .exl3) try de.reserve(e.s, pr.exl3);
        }
    }
    if (ew.lm_head == .exl3) try de.reserve(e.s, ew.lm_head.exl3);
    try e.s.synchronize();
    e.exl3_dense = de;
}

fn project(
    e: *Engine,
    de: *cuda.exl3.Dense,
    rows: u32,
    x: u64,
    w: exl3_mod.Linear,
    out: u64,
    n: u32,
    k: u32,
    out_f32: bool,
) !void {
    switch (w) {
        .bf16 => |ptr| try e.lin.project(e.s, rows, x, ptr, out, n, k, out_f32),
        .exl3 => |mat| {
            // exl3.Dense.prompt runs 128-row blocks of exl3_linear.cu uniformly for all row counts (0-ULP seam parity).
            const y_dt: cuda.exl3.DType = if (out_f32) .f32 else .bf16;
            try de.prompt(e.s, mat, x, .bf16, rows, out, y_dt);
        },
    }
}

pub fn run(
    e: *Engine,
    chains: []const Chain,
    total_rows: usize,
    emit_from: usize,
    emit_count: usize,
    write_taps: bool,
    kv_only_final_layer: bool,
) !void {
    const de = if (e.exl3_dense) |*d| d else return error.BuiltWithoutKernels;
    const ew = &(e.w.exl3 orelse return error.UnsupportedDtype);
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
    const h_row_bytes: u64 = @as(u64, h) * elem;

    try e.ops.launchEmbed(e.s, rows_u32, ew.embed_tokens, e.sc.ids, e.sc.residual, h, vocab, rms_eps, dt);
    try e.applyVisionOverrides(chains);
    try e.ops.launchCenteredRmsNorm(e.s, rows_u32, e.sc.residual, true, ew.layers[0].input_layernorm, e.sc.normed, h, rms_eps, dt);

    layer_loop: for (ew.layers, 0..) |ly, li| {
        const is_last = (li + 1 == ew.layers.len);
        try project(e, de, rows_u32, e.sc.normed, ly.q_proj, e.sc.q, q_dim, h, false);
        try project(e, de, rows_u32, e.sc.normed, ly.k_proj, e.sc.k, kv_dim, h, false);
        try project(e, de, rows_u32, e.sc.normed, ly.v_proj, e.sc.v, kv_dim, h, false);
        try project(e, de, rows_u32, e.sc.normed, ly.gate_proj, e.sc.gate, q_dim, h, false);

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
            } else if (e.q4_ops) |q4_ops| {
                try q4_ops.launchRopeKvWriteFast(e.s, c_rows, q_ptr, k_ptr, v_ptr, k_cache, v_cache, p_ptr, if (theta > 0.0) e.sc.rope_inv_freq else 0, @intCast(cfg.heads), @intCast(cfg.kv_heads), @intCast(cfg.head_dim), kv_slots, ring_win, qk_scale, rms_eps, dt);
            } else {
                try e.ops.launchRopeKvWrite(e.s, c_rows, q_ptr, k_ptr, v_ptr, k_cache, v_cache, p_ptr, @intCast(cfg.heads), @intCast(cfg.kv_heads), @intCast(cfg.head_dim), kv_slots, ring_win, theta, qk_scale, rms_eps, dt);
            }
            if (is_last and kv_only_final_layer) break :layer_loop;
            try e.launchAttention(c_rows, q_ptr, k_cache, v_cache, g_ptr, a_ptr, p_ptr, kv_slots, ring_win, is_full);
            row_off += c_rows;
        }

        try project(e, de, rows_u32, e.sc.attn_out, ly.o_proj, e.sc.sublayer, h, q_dim, false);
        try e.ops.launchPostNormResidual(e.s, rows_u32, e.sc.residual, e.sc.sublayer, ly.post_attention_layernorm, ly.pre_feedforward_layernorm, e.sc.normed, h, post_eps, rms_eps, true, dt);

        try project(e, de, rows_u32, e.sc.normed, ly.mlp_gate_proj, e.sc.mlp_gate, inter, h, false);
        try project(e, de, rows_u32, e.sc.normed, ly.mlp_up_proj, e.sc.mlp_up, inter, h, false);
        try e.ops.launchSwiglu(e.s, e.sc.mlp_gate, e.sc.mlp_up, e.sc.mlp_act, @as(u64, total_rows) * inter, dt);
        try project(e, de, rows_u32, e.sc.mlp_act, ly.mlp_down_proj, e.sc.sublayer, h, inter, false);

        const next_w = if (is_last) ew.final_norm else ew.layers[li + 1].input_layernorm;
        if (e.q4_ops) |q4_ops| {
            const cv_ptr: u64 = if (e.cvec) |cv| cv.dirPtr(li) else 0;
            const cv_scale: f32 = if (e.cvec) |cv| cv.scale else 0.0;
            var tap_ptr: u64 = 0;
            var ntaps: u32 = 0;
            var tap_idx: i32 = -1;
            if (e.drafter) |dr| if (total_rows <= dr.max_ctx_rows) if (dr.c.tapIndexOf(li)) |ti| {
                if (write_taps) tap_ptr = dr.taps_buf;
                ntaps = dr.c.ntaps;
                tap_idx = ti;
            };
            // Suppressing stores must retain the fused update and residual rounding of a tapped layer.
            if (cv_ptr != 0 or tap_idx >= 0) {
                try q4_ops.launchPostNormResidualFused(e.s, rows_u32, e.sc.residual, e.sc.sublayer, ly.post_feedforward_layernorm, cv_ptr, cv_scale, tap_ptr, ntaps, tap_idx, next_w, e.sc.normed, h, post_eps, rms_eps, !is_last, dt);
                continue;
            }
        }
        try e.ops.launchPostNormResidual(e.s, rows_u32, e.sc.residual, e.sc.sublayer, ly.post_feedforward_layernorm, next_w, e.sc.normed, h, post_eps, rms_eps, !is_last, dt);
    }

    if (emit_count == 0) return;
    const emit_u32: u32 = @intCast(emit_count);
    const head_in = e.sc.normed + @as(u64, emit_from) * h_row_bytes;
    switch (ew.lm_head) {
        .bf16 => |ptr| {
            // Fixed 16-row cuBLASLt tiles guarantee 0-ULP M=1 == M=16 == M=verify greedy parity.
            const logit_row_bytes: u64 = @as(u64, vocab) * @sizeOf(f32);
            var at: usize = 0;
            while (at < emit_count) : (at += lm_head_tile_rows) {
                const run_rows = lmHeadTileRows(emit_from, emit_count, at, e.normed_cap_rows, e.logit_cap_rows);
                try e.lin.project(e.s, run_rows, head_in + @as(u64, at) * h_row_bytes, ptr, e.sc.logits + @as(u64, at) * logit_row_bytes, vocab, h, true);
            }
        },
        .exl3 => try project(e, de, emit_u32, head_in, ew.lm_head, e.sc.logits, vocab, h, true),
    }
    try e.ops.launchLogitSoftcap(e.s, e.sc.logits, @as(u64, emit_count) * vocab, @floatCast(cfg.output_multiplier), @floatCast(cfg.final_logit_softcapping));
    try e.ops.launchArgmaxF32(e.s, emit_u32, e.sc.logits, e.sc.pick_tokens, e.sc.pick_nonfinite, vocab);
}

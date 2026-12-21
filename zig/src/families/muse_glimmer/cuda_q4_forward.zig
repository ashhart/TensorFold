//! Meta fractional_q4 MMA forward pass for Muse-Glimmer-1.5-30B (fused QKVG, SwiGLU, Split-KV, cvec & taps).
const fwd = @import("cuda_forward.zig");
const Engine = fwd.Engine;
const Chain = fwd.Chain;
const q4k = @import("cuda_q4_kernels.zig");

pub fn run(
    e: *Engine,
    chains: []const Chain,
    total_rows: usize,
    emit_from: usize,
    emit_count: usize,
    write_taps: bool,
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
    const h_row_bytes: u64 = @as(u64, h) * elem;
    // W4A8 prompt lane scratch (zeroed pointers keep everything on the bf16 lane).
    const a8 = q4k.A8Scratch{
        .enabled = e.sc.q4_a8_xq != 0,
        .xq = e.sc.q4_a8_xq,
        .xa = e.sc.q4_a8_xa,
        .xs = e.sc.q4_a8_xs,
        .gate_tmp = e.sc.mlp_gate,
        .up_tmp = e.sc.mlp_up,
        .exceptional = e.sc.q4_a8_exc,
    };

    try q4_ops.launchEmbed(e.s, rows_u32, qw.embed.packed_ptr, qw.embed.scale_ptr, qw.embed.offset_ptr, e.sc.ids, e.sc.residual, h, vocab, rms_eps);
    try e.ops.launchCenteredRmsNorm(e.s, rows_u32, e.sc.residual, true, qw.layers[0].input_layernorm, e.sc.normed, h, rms_eps, dt);

    for (qw.layers, 0..) |ly, li| {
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
            a8,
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
            try e.launchAttention(c_rows, q_ptr, k_cache, v_cache, g_ptr, a_ptr, p_ptr, kv_slots, ring_win, is_full);
            row_off += c_rows;
        }

        const o_sp = try q4_ops.launchGemmRawSplitk(e.s, e.sc.attn_out, ly.o_proj.mma, ly.o_proj.so, e.sc.sublayer, e.sc.q4_splitk, rows_u32, h, q_dim, false, 8, a8);
        try q4_ops.launchPostNormResidualFusedEx(e.s, rows_u32, e.sc.residual, e.sc.sublayer, ly.post_attention_layernorm, 0, 0.0, 0, 0, -1, ly.pre_feedforward_layernorm, e.sc.normed, h, post_eps, rms_eps, true, dt, e.sc.q4_splitk, o_sp);

        try q4_ops.launchGateUpSwiglu(e.s, e.sc.normed, ly.mlp_gate_proj.mma, ly.mlp_gate_proj.so, ly.mlp_up_proj.mma, ly.mlp_up_proj.so, e.sc.mlp_act, rows_u32, inter, h, a8);
        const dn_sp = try q4_ops.launchGemmRawSplitk(e.s, e.sc.mlp_act, ly.mlp_down_proj.mma, ly.mlp_down_proj.so, e.sc.sublayer, e.sc.q4_splitk, rows_u32, h, inter, false, 8, a8);

        const is_last = (li + 1 == qw.layers.len);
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

    if (emit_count == 0) return;
    const emit_u32: u32 = @intCast(emit_count);
    const head_in = e.sc.normed + @as(u64, emit_from) * h_row_bytes;
    try q4_ops.launchGemm(e.s, head_in, qw.lm_head.mma, qw.lm_head.so, e.sc.logits, emit_u32, vocab, h, true);
    try e.ops.launchLogitSoftcap(e.s, e.sc.logits, @as(u64, emit_count) * vocab, @floatCast(cfg.output_multiplier), @floatCast(cfg.final_logit_softcapping));
    try e.ops.launchArgmaxF32(e.s, emit_u32, e.sc.logits, e.sc.pick_tokens, e.sc.pick_nonfinite, vocab);
}

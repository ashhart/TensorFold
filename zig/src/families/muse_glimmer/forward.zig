//! Full 52-layer forward pass encoding for Muse Glimmer 1.5 on Metal 4.
const std = @import("std");
const mtl = @import("metal");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const dflash2 = @import("dflash2.zig");
const vision = @import("vision.zig");

pub const VisSpan = struct {
    pos: u32,
    count: u32,
    src_row: u32,
};

pub const VisOverride = struct {
    pipes: *const vision.VisionPipelines,
    rows_buf: mtl.Buffer,
    spans: []const VisSpan,
    chunk_pos: u32,
};

pub const Options = struct {
    /// Number of trailing rows to compute final norm + LM head + softcap + argmax for (0 = skip head, 1 = last row, rows = all).
    logits_rows: u32 = 1,
    /// Optional DFlash-2 drafter to capture target layer taps and update context KV cache.
    drafter: ?*const dflash2.Drafter = null,
    /// Optional pre-encoded multimodal (image/video) embeddings to splice into `sc.h` during single-slot prefill.
    vis: ?VisOverride = null,
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

pub fn encode(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const round.Scratch,
    e: mtl.ComputeEncoder,
    opt: Options,
) void {
    const c = m.c;
    const rows = sc.rows;
    const H = c.hidden;
    const I = c.intermediate;
    const Q = c.qDim();
    const KV = c.kvDim();
    const sm_scale = c.smScale();

    // 1. Embedding lookup + weightless RMSNorm -> sc.h
    k.embedRmsNorm(e, sc.ref("ids"), m.embed, sc.ref("h"), .{
        .D = H,
        .rows = rows,
        .x_stride = H,
        .y_stride = H,
        .eps = c.rms_norm_eps,
    });
    sync(e);

    // 1b. Splice pre-encoded vision/video embeddings into sc.h for any overlapping visual spans.
    if (opt.vis) |vis| {
        const chunk_start = vis.chunk_pos;
        const chunk_end = chunk_start + rows;
        var patched = false;
        for (vis.spans) |sp| {
            const ov_start = @max(chunk_start, sp.pos);
            const ov_end = @min(chunk_end, sp.pos + sp.count);
            if (ov_start < ov_end) {
                vis.pipes.embedOverride(e, .{ .buf = vis.rows_buf }, sc.ref("h"), .{
                    .count = ov_end - ov_start,
                    .D = H,
                    .src_row = sp.src_row + (ov_start - sp.pos),
                    .dst_row = ov_start - chunk_start,
                });
                patched = true;
            }
        }
        if (patched) sync(e);
    }

    // 2. Transformer layers (3:1 sliding RoPE / full NoPE + gated attention + sandwich Gemma norms + SwiGLU)
    for (m.layers, 0..) |*lay, li| {
        const is_full = c.is_full[li];
        const kv_idx = c.layer_kv_idx[li];
        const k_cache: kernels.Ref = .{ .buf = if (is_full) st.full_k[kv_idx] else st.slide_k[kv_idx] };
        const v_cache: kernels.Ref = .{ .buf = if (is_full) st.full_v[kv_idx] else st.slide_v[kv_idx] };
        const kv_stride: u32 = if (is_full) st.limits.max_ctx else st.limits.ring_size;
        const ring_mask: u32 = if (is_full) 0 else (st.limits.ring_size - 1);
        const window: u32 = if (is_full) 0 else c.sliding_window;

        // Pre-attention Gemma RMSNorm: sc.h -> sc.x
        k.rmsNormGemma(e, sc.ref("h"), lay.input_norm, sc.ref("x"), .{
            .D = H,
            .rows = rows,
            .x_stride = H,
            .y_stride = H,
            .eps = c.rms_norm_eps,
        });
        sync(e);

        // Q, K, V, Gate projections concurrently from sc.x
        k.dense(e, sc.ref("x"), lay.q_proj, sc.ref("q"), false, .{ .K = H, .N = Q, .rows = rows, .x_stride = H, .y_stride = Q });
        k.dense(e, sc.ref("x"), lay.k_proj, sc.ref("k"), false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
        k.dense(e, sc.ref("x"), lay.v_proj, sc.ref("v"), false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
        k.dense(e, sc.ref("x"), lay.gate_proj, sc.ref("g"), false, .{ .K = H, .N = Q, .rows = rows, .x_stride = H, .y_stride = Q });
        sync(e);

        // QK-norm + qk_scale on Q + RoPE (when theta > 0) + KV cache store
        k.qkNormRopeKv(e, sc.ref("q"), sc.ref("k"), sc.ref("v"), k_cache, v_cache, sc.ref("mrows"), .{
            .rows = rows,
            .n_heads = c.n_heads,
            .n_kv = c.n_kv,
            .head_dim = c.head_dim,
            .kv_stride_slot = kv_stride,
            .ring_mask = ring_mask,
            .eps = c.rms_norm_eps,
            .qk_scale = c.qk_scale_factor,
            .theta = c.rope_theta[li],
        });
        sync(e);

        // Attention: tiled prefill for single-slot large batches, split-K FlashDecoding otherwise.
        const eff_len: u32 = if (is_full) (sc.max_pos + 1) else @min(sc.max_pos + 1, c.sliding_window);
        if (sc.single_slot and rows > 16) {
            k.attnPrefill(e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("attn_out"), .{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .kv_stride_slot = kv_stride,
                .ring_mask = ring_mask,
                .window = window,
                .splits = 1,
                .sm_scale = sm_scale,
            });
        } else {
            const splits: u32 = if (rows >= 8 or eff_len <= 128)
                1
            else if (eff_len <= 512)
                4
            else if (eff_len <= 2048)
                8
            else
                round.max_splits;
            k.attnDecode(
                e,
                sc.ref("q"),
                k_cache,
                v_cache,
                sc.ref("mrows"),
                sc.ref("attn_out"),
                sc.ref("part_o"),
                sc.ref("part_m"),
                sc.ref("part_l"),
                .{
                    .rows = rows,
                    .n_heads = c.n_heads,
                    .n_kv = c.n_kv,
                    .head_dim = c.head_dim,
                    .kv_stride_slot = kv_stride,
                    .ring_mask = ring_mask,
                    .window = window,
                    .splits = splits,
                    .sm_scale = sm_scale,
                },
            );
        }
        sync(e);

        // Sigmoid output gate: attn_out *= sigmoid(g)
        k.sigmoidMul(e, sc.ref("g"), sc.ref("attn_out"), rows * Q);
        sync(e);

        // O projection -> sc.o
        k.dense(e, sc.ref("attn_out"), lay.o_proj, sc.ref("o"), false, .{ .K = Q, .N = H, .rows = rows, .x_stride = Q, .y_stride = H });
        sync(e);

        // Post-attention Gemma RMSNorm (post_norm_eps) + residual add into sc.h
        k.postNormAdd(e, sc.ref("h"), sc.ref("o"), lay.post_attn_norm, .{
            .D = H,
            .rows = rows,
            .x_stride = H,
            .y_stride = H,
            .eps = c.post_norm_eps,
        });
        sync(e);

        // Pre-FFN Gemma RMSNorm: sc.h -> sc.x
        k.rmsNormGemma(e, sc.ref("h"), lay.pre_ffn_norm, sc.ref("x"), .{
            .D = H,
            .rows = rows,
            .x_stride = H,
            .y_stride = H,
            .eps = c.rms_norm_eps,
        });
        sync(e);

        // MLP gate + up projections concurrently from sc.x
        k.dense(e, sc.ref("x"), lay.mlp_gate, sc.ref("mlp_gate"), false, .{ .K = H, .N = I, .rows = rows, .x_stride = H, .y_stride = I });
        k.dense(e, sc.ref("x"), lay.mlp_up, sc.ref("mlp_up"), false, .{ .K = H, .N = I, .rows = rows, .x_stride = H, .y_stride = I });
        sync(e);

        // SwiGLU activation: silu(gate) * up -> mlp_act
        k.swiglu(e, sc.ref("mlp_gate"), sc.ref("mlp_up"), sc.ref("mlp_act"), rows * I);
        sync(e);

        // MLP down projection -> sc.o
        k.dense(e, sc.ref("mlp_act"), lay.mlp_down, sc.ref("o"), false, .{ .K = I, .N = H, .rows = rows, .x_stride = I, .y_stride = H });
        sync(e);

        // Post-FFN Gemma RMSNorm (post_norm_eps) + residual add into sc.h
        k.postNormAdd(e, sc.ref("h"), sc.ref("o"), lay.post_ffn_norm, .{
            .D = H,
            .rows = rows,
            .x_stride = H,
            .y_stride = H,
            .eps = c.post_norm_eps,
        });
        sync(e);

        // Capture residual tap for DFlash-2 drafter if this layer is tapped.
        if (opt.drafter) |dr| {
            if (dr.c.tapIndexOf(li)) |tap_idx| {
                dr.encodeTap(e, sc.ref("h"), rows, tap_idx);
                sync(e);
            }
        }
    }

    // 2b. Update DFlash-2 drafter context KV cache from captured taps.
    if (opt.drafter) |dr| {
        dr.encodeContextUpdate(k, e, sc.ref("mrows"), rows);
    }

    // 3. Final plain RMSNorm (no +1 offset) + LM head + output_multiplier + tanh softcap + argmax
    const lrows = opt.logits_rows;
    if (lrows > 0) {
        const first_row: usize = rows - lrows;
        const h_tail = sc.ref("h").at(first_row * H * 2);
        k.rmsNormPlain(e, h_tail, m.final_norm, sc.ref("x"), .{
            .D = H,
            .rows = lrows,
            .x_stride = H,
            .y_stride = H,
            .eps = c.rms_norm_eps,
        });
        sync(e);

        k.dense(e, sc.ref("x"), m.lm_head, sc.ref("logits"), true, .{
            .K = H,
            .N = c.vocab,
            .rows = lrows,
            .x_stride = H,
            .y_stride = c.vocab,
        });
        sync(e);

        k.softcapArgmax(e, sc.ref("logits"), sc.ref("tokens"), .{
            .vocab = c.vocab,
            .rows = lrows,
            .out_mult = c.output_multiplier,
            .softcap = c.final_logit_softcapping,
        });
    }
}

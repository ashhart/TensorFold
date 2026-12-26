//! Full 52-layer forward pass encoding for Muse Glimmer 1.5 on Metal 4.
const std = @import("std");
const mtl = @import("metal");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const exl3 = @import("exl3.zig");
const exl3_fuse = @import("exl3_fuse.zig");
const exl3_rows = @import("exl3_rows.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const dflash2 = @import("dflash2.zig");
const vision = @import("vision.zig");
const gpu_plan = @import("gpu_plan.zig");

/// The layer-boundary command-buffer seam of one target pass.
pub const Seam = gpu_plan.Seam(mtl.Queue);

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
    /// Trailing rows to compute final norm, LM head, softcap, and argmax (0 = skip).
    logits_rows: u32 = 1,
    /// Optional DFlash-2 drafter to capture target layer taps and update context KV cache.
    drafter: ?*const dflash2.Drafter = null,
    /// Optional pre-encoded multimodal (image/video) embeddings to splice into `sc.h` during single-slot prefill.
    vis: ?VisOverride = null,
    /// Optional EXL3 GPU dispatcher (required whenever `m.has_exl3` is true).
    exl3_gpu: ?*const exl3.Gpu = null,
    /// Optional seam that ends the command buffer between layers once its core-scaled FLOP budget is spent.
    seam: ?*Seam = null,
};

/// True when a non-final untapped single-slot non-tree prefill chunk can stop after final-layer KV writes.
pub inline fn skipFinalLayerPostKv(
    single_slot: bool,
    is_tree: bool,
    is_last_layer: bool,
    tapped: bool,
    rows: u32,
    logits_rows: u32,
) bool {
    return single_slot and !is_tree and is_last_layer and !tapped and rows > 0 and (logits_rows == 0);
}

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

inline fn denseLinear(
    ex: ?*const exl3.Gpu,
    k: *const kernels.Kernels,
    e: mtl.ComputeEncoder,
    x: kernels.Ref,
    lin: weights.Linear,
    y: kernels.Ref,
    f32_out: bool,
    a: kernels.DenseArgs,
    cap: u32,
) void {
    switch (lin) {
        .bf16 => |w| k.dense(e, x, w, y, f32_out, a),
        .exl3 => |em| ex.?.encodeExl3Rows(e, em, x, y, f32_out, a, cap),
    }
}

pub fn encode(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const round.Scratch,
    e_in: mtl.ComputeEncoder,
    opt: Options,
) void {
    var e = e_in;
    const c = m.c;
    const rows = sc.rows;
    const H = c.hidden;
    const I = c.intermediate;
    const Q = c.qDim();
    const KV = c.kvDim();
    const sm_scale = c.smScale();
    // EXL3 launch rows: a verify pass of 5+ streams (65+ rows) runs 64 at a time to keep solo bits (#12100).
    const cap = exl3_rows.piece(rows, exl3_rows.exact(sc.single_slot, opt.logits_rows));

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

    // 1c. Fused EXL3 Metal 4 NAX forward path (0-ULP bit-exact with unfused EXL3 path).
    if (m.has_exl3) {
        if (opt.exl3_gpu) |ex| if (k.exl3_fuse) |*fp| {
            if (exl3_fuse.canUseFused(m, ex, rows)) {
                exl3_fuse.encodeFused(m, k, fp, ex, st, sc, e, opt);
                return;
            }
        };
    }

    // 2. Transformer layers: layer 0 pre-norm (subsequent layers fuse post_norm_add + next pre_norm).
    k.rmsNormGemma(e, sc.ref("h"), m.layers[0].input_norm, sc.ref("x"), .{
        .D = H,
        .rows = rows,
        .x_stride = H,
        .y_stride = H,
        .eps = c.rms_norm_eps,
    });
    sync(e);

    const dummy_tap = sc.ref("h");
    for (m.layers, 0..) |*lay, li| {
        const is_full = c.is_full[li];
        const kv_idx = c.layer_kv_idx[li];
        const k_cache: kernels.Ref = .{ .buf = if (is_full) st.full_k[kv_idx] else st.slide_k[kv_idx] };
        const v_cache: kernels.Ref = .{ .buf = if (is_full) st.full_v[kv_idx] else st.slide_v[kv_idx] };
        const kv_stride: u32 = if (is_full) st.limits.max_ctx else st.limits.ring_size;
        const ring_mask: u32 = if (is_full) 0 else (st.limits.ring_size - 1);
        const window: u32 = if (is_full) 0 else c.sliding_window;
        const tapped = if (opt.drafter) |dr| dr.c.tapIndexOf(li) != null else false;
        const skip_post_kv = skipFinalLayerPostKv(sc.single_slot, sc.is_tree, li + 1 == m.layers.len, tapped, rows, opt.logits_rows);

        // Fused Q, K, V, Gate projections from sc.x (skip unused Q/Gate on non-final untapped last-layer chunks).
        if (!m.has_exl3) {
            if (skip_post_kv and rows > 32) {
                k.dense(e, sc.ref("x"), lay.k_proj.bf16, sc.ref("k"), false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
                k.dense(e, sc.ref("x"), lay.v_proj.bf16, sc.ref("v"), false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
            } else {
                k.qkvg(e, sc.ref("x"), lay.q_proj.bf16, lay.k_proj.bf16, lay.v_proj.bf16, lay.gate_proj.bf16, sc.ref("q"), sc.ref("k"), sc.ref("v"), sc.ref("g"), .{
                    .K = H,
                    .Q = Q,
                    .KV = KV,
                    .rows = rows,
                });
            }
        } else if (skip_post_kv) {
            const ex = opt.exl3_gpu.?;
            const all_nax = ex.nax != null and
                lay.q_proj == .exl3 and lay.q_proj.exl3.nax != null and
                lay.k_proj == .exl3 and lay.k_proj.exl3.nax != null and
                lay.v_proj == .exl3 and lay.v_proj.exl3.nax != null and
                lay.gate_proj == .exl3 and lay.gate_proj.exl3.nax != null;
            const max_r: u32 = if (all_nax) exl3_fuse.prefill_fuse.qkvgBaseRows(c, ex.scratch.length(), lay.shared_qkvg_suh) else rows;
            var done: u32 = 0;
            while (done < rows) {
                const take = @min(rows - done, max_r);
                const kv_only = [_]exl3.GroupItem{
                    .{ .lin = lay.k_proj, .y = sc.ref("k").at(@as(usize, done) * KV * 2), .n = KV, .y_stride = KV },
                    .{ .lin = lay.v_proj, .y = sc.ref("v").at(@as(usize, done) * KV * 2), .n = KV, .y_stride = KV },
                };
                ex.encodeGroup(k, e, sc.ref("x").at(@as(usize, done) * H * 2), &kv_only, take, H, H, lay.shared_qkvg_suh);
                if (done + take < rows) sync(e);
                done += take;
            }
        } else {
            const qkvg = [_]exl3.GroupItem{
                .{ .lin = lay.q_proj, .y = sc.ref("q"), .n = Q, .y_stride = Q },
                .{ .lin = lay.k_proj, .y = sc.ref("k"), .n = KV, .y_stride = KV },
                .{ .lin = lay.v_proj, .y = sc.ref("v"), .n = KV, .y_stride = KV },
                .{ .lin = lay.gate_proj, .y = sc.ref("g"), .n = Q, .y_stride = Q },
            };
            opt.exl3_gpu.?.encodeGroupRows(k, e, sc.ref("x"), &qkvg, rows, H, H, lay.shared_qkvg_suh, cap);
        }
        sync(e);
        // QK-norm + qk_scale on Q + RoPE (when theta > 0) + KV cache store
        const qk_args = kernels.QkRopeArgs{
            .rows = rows,
            .n_heads = c.n_heads,
            .n_kv = c.n_kv,
            .head_dim = c.head_dim,
            .kv_stride_slot = kv_stride,
            .ring_mask = ring_mask,
            .eps = c.rms_norm_eps,
            .qk_scale = c.qk_scale_factor,
            .theta = c.rope_theta[li],
        };
        if (sc.is_tree) {
            k.treeQkNormRopeKv(e, sc.ref("q"), sc.ref("k"), sc.ref("v"), k_cache, v_cache, sc.ref("tree_meta"), qk_args);
        } else {
            k.qkNormRopeKv(e, sc.ref("q"), sc.ref("k"), sc.ref("v"), k_cache, v_cache, sc.ref("mrows"), qk_args);
        }
        sync(e);
        if (skip_post_kv) {
            if (opt.seam) |s| e = s.after(li, e);
            break;
        }

        // Attention + fused sigmoid gate: tree decode, NAX prefill (>16 rows single-slot), or Split-K NAX decode.
        if (sc.is_tree) {
            std.debug.assert(rows <= round.logits_rows_max);
            const splits: u32 = if (is_full) round.max_splits else 4;
            k.treeAttnDecode(e, sc.ref("q"), k_cache, v_cache, sc.ref("tree_meta"), sc.ref("g"), sc.ref("attn_out"), sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), .{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .kv_stride_slot = kv_stride,
                .ring_mask = ring_mask,
                .window = window,
                .splits = splits,
                .sm_scale = sm_scale,
                .base_pos = sc.base_pos,
            });
        } else if (sc.single_slot and rows > 16) {
            k.attnPrefill(e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("g"), sc.ref("attn_out"), .{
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
        } else if (!m.has_exl3 and k.attn_decode_nax_split != null and c.n_heads == c.n_kv * 16 and c.head_dim == 128) {
            std.debug.assert(rows <= round.logits_rows_max);
            const splits: u32 = if (is_full) round.max_splits else 8;
            var row_off: usize = 0;
            for (sc.segs[0..sc.seg_count]) |seg| {
                const seg_part_slots: usize = row_off * @as(usize, c.n_heads) * @as(usize, splits);
                k.attnDecodeNaxSplitOnly(
                    e,
                    sc.ref("q").at(row_off * @as(usize, Q) * 2),
                    k_cache,
                    v_cache,
                    sc.ref("mrows").at(row_off * @sizeOf(kernels.RowMeta)),
                    sc.ref("part_o").at(seg_part_slots * @as(usize, c.head_dim) * 4),
                    sc.ref("part_m").at(seg_part_slots * 4),
                    sc.ref("part_l").at(seg_part_slots * 4),
                    .{
                        .rows = seg.rows,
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
                row_off += seg.rows;
            }
            sync(e);
            k.attnReduceOnly(e, sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), sc.ref("g"), sc.ref("attn_out"), .{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .kv_stride_slot = kv_stride,
                .ring_mask = ring_mask,
                .window = window,
                .splits = splits,
                .sm_scale = sm_scale,
            });
        } else {
            std.debug.assert(rows <= round.logits_rows_max);
            const splits: u32 = if (is_full) round.max_splits else 4;
            k.attnDecode(
                e,
                sc.ref("q"),
                k_cache,
                v_cache,
                sc.ref("mrows"),
                sc.ref("g"),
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

        // O projection -> sc.o
        denseLinear(opt.exl3_gpu, k, e, sc.ref("attn_out"), lay.o_proj, sc.ref("o"), false, .{ .K = Q, .N = H, .rows = rows, .x_stride = Q, .y_stride = H }, cap);
        sync(e);

        // Fused post-attention Gemma RMSNorm + residual add into sc.h + pre-FFN Gemma RMSNorm -> sc.x
        k.postNormAddPreNorm(e, sc.ref("h"), sc.ref("o"), lay.post_attn_norm, lay.pre_ffn_norm, sc.ref("x"), dummy_tap, .{
            .D = H,
            .rows = rows,
            .x_stride = H,
            .y_stride = H,
            .post_eps = c.post_norm_eps,
            .pre_eps = c.rms_norm_eps,
            .ntaps = 0,
            .tap_idx = 0xffffffff,
            .pre_is_gemma = 1,
        });
        sync(e);

        // MLP gate + up + SwiGLU activation -> mlp_act
        if (lay.mlp_gate == .bf16 and lay.mlp_up == .bf16) {
            k.gateUpSwiglu(e, sc.ref("x"), lay.mlp_gate.bf16, lay.mlp_up.bf16, sc.ref("mlp_act"), sc.ref("mlp_gate"), sc.ref("mlp_up"), .{
                .K = H,
                .N = I,
                .rows = rows,
                .x_stride = H,
                .y_stride = I,
            });
        } else {
            const gu = [_]exl3.GroupItem{
                .{ .lin = lay.mlp_gate, .y = sc.ref("mlp_gate"), .n = I, .y_stride = I },
                .{ .lin = lay.mlp_up, .y = sc.ref("mlp_up"), .n = I, .y_stride = I },
            };
            opt.exl3_gpu.?.encodeGroupRows(k, e, sc.ref("x"), &gu, rows, H, H, lay.shared_gu_suh, cap);
            sync(e);
            k.swiglu(e, sc.ref("mlp_gate"), sc.ref("mlp_up"), sc.ref("mlp_act"), rows * I);
        }
        sync(e);

        // MLP down projection -> sc.o
        denseLinear(opt.exl3_gpu, k, e, sc.ref("mlp_act"), lay.mlp_down, sc.ref("o"), false, .{ .K = I, .N = H, .rows = rows, .x_stride = I, .y_stride = H }, cap);
        sync(e);

        // Fused post-FFN Gemma RMSNorm + residual add + optional DFlash-2 tap + next layer input_norm
        const tap_idx: u32 = if (opt.drafter) |dr| (dr.c.tapIndexOf(li) orelse 0xffffffff) else 0xffffffff;
        const tap_ref: kernels.Ref = if (opt.drafter) |dr| .{ .buf = dr.sc.taps_buf } else dummy_tap;
        const ntaps: u32 = if (opt.drafter) |dr| dr.c.ntaps else 0;
        if (li + 1 < m.layers.len) {
            k.postNormAddPreNorm(e, sc.ref("h"), sc.ref("o"), lay.post_ffn_norm, m.layers[li + 1].input_norm, sc.ref("x"), tap_ref, .{
                .D = H,
                .rows = rows,
                .x_stride = H,
                .y_stride = H,
                .post_eps = c.post_norm_eps,
                .pre_eps = c.rms_norm_eps,
                .ntaps = ntaps,
                .tap_idx = tap_idx,
                .pre_is_gemma = 1,
            });
            sync(e);
        } else if (opt.logits_rows == rows) {
            // Fuse final layer post-FFN norm + add + optional DFlash-2 tap + final plain RMSNorm -> sc.x
            k.postNormAddPreNorm(e, sc.ref("h"), sc.ref("o"), lay.post_ffn_norm, m.final_norm, sc.ref("x"), tap_ref, .{
                .D = H,
                .rows = rows,
                .x_stride = H,
                .y_stride = H,
                .post_eps = c.post_norm_eps,
                .pre_eps = c.rms_norm_eps,
                .ntaps = ntaps,
                .tap_idx = tap_idx,
                .pre_is_gemma = 0,
            });
            sync(e);
        } else {
            k.postNormAdd(e, sc.ref("h"), sc.ref("o"), lay.post_ffn_norm, .{
                .D = H,
                .rows = rows,
                .x_stride = H,
                .y_stride = H,
                .eps = c.post_norm_eps,
            });
            sync(e);
            if (opt.drafter) |dr| {
                if (dr.c.tapIndexOf(li)) |ti| {
                    dr.encodeTap(e, sc.ref("h"), rows, ti);
                    sync(e);
                }
            }
        }
        if (opt.seam) |s| e = s.after(li, e);
    }

    // 2b + 3. Final plain RMSNorm (if not fused) + LM head + softcap/argmax overlapped with DFlash-2 update.
    const lrows = opt.logits_rows;
    if (lrows > 0 and lrows != rows) {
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
    }
    const lstride = sc.logits_stride;
    if (lrows > 0) {
        denseLinear(opt.exl3_gpu, k, e, sc.ref("x"), m.lm_head, sc.ref("logits"), true, .{
            .K = H,
            .N = m.lmHeadStride(),
            .rows = lrows,
            .x_stride = H,
            .y_stride = lstride,
        }, cap);
    }
    if (opt.drafter) |dr| {
        dr.encodeContextFc(k, e, rows);
    }
    if (lrows > 0 or opt.drafter != null) sync(e);
    if (lrows > 0) {
        if (lstride == c.vocab or lrows == 1) {
            k.softcapArgmax(e, sc.ref("logits"), sc.ref("tokens"), .{
                .vocab = c.vocab,
                .rows = lrows,
                .out_mult = c.output_multiplier,
                .softcap = c.final_logit_softcapping,
            });
        } else {
            for (0..lrows) |r| {
                k.softcapArgmax(e, sc.ref("logits").at(r * lstride * 4), sc.ref("tokens").at(r * 4), .{
                    .vocab = c.vocab,
                    .rows = 1,
                    .out_mult = c.output_multiplier,
                    .softcap = c.final_logit_softcapping,
                });
            }
        }
    }
    if (opt.drafter) |dr| {
        dr.encodeContextKv(k, e, if (sc.is_tree) sc.ref("tree_meta") else sc.ref("mrows"), rows, sc.is_tree);
    }
}

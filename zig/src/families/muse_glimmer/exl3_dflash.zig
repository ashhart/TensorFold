//! DFlash-2 EXL3 lm_head chunked Q8/Q4_g64 packer and calibrated scheduler costs.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const cb = @import("core_bridge");
const dequant = cb.exl3_dequant;
const cfg = @import("dflash2_config.zig");
const kernels = @import("kernels.zig");
const store = @import("store.zig");
const exl3_w = @import("exl3_weights.zig");
const exl3 = @import("exl3.zig");

/// BF16-calibrated DFlash-2 verify window costs on Apple Silicon (matching #10766 BF16 roofline).
pub const df_window_costs_bf16 = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 64.5 },  .{ .width = 2, .ms = 64.6 },  .{ .width = 3, .ms = 64.7 },  .{ .width = 4, .ms = 64.8 },
    .{ .width = 5, .ms = 64.9 },  .{ .width = 6, .ms = 65.0 },  .{ .width = 7, .ms = 65.0 },  .{ .width = 8, .ms = 65.1 },
    .{ .width = 9, .ms = 65.1 },  .{ .width = 10, .ms = 65.2 }, .{ .width = 11, .ms = 65.2 }, .{ .width = 12, .ms = 65.3 },
    .{ .width = 13, .ms = 65.3 }, .{ .width = 14, .ms = 65.4 }, .{ .width = 15, .ms = 65.4 }, .{ .width = 16, .ms = 65.5 },
};

/// EXL3 4bpw-calibrated DFlash-2 verify window costs on Apple Silicon (~3x faster than BF16, 0-ULP BM=16).
pub const df_window_costs_exl3 = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 23.0 },  .{ .width = 2, .ms = 23.1 },  .{ .width = 3, .ms = 23.3 },  .{ .width = 4, .ms = 23.4 },
    .{ .width = 5, .ms = 23.5 },  .{ .width = 6, .ms = 23.7 },  .{ .width = 7, .ms = 23.8 },  .{ .width = 8, .ms = 23.9 },
    .{ .width = 9, .ms = 24.1 },  .{ .width = 10, .ms = 24.2 }, .{ .width = 11, .ms = 24.3 }, .{ .width = 12, .ms = 24.5 },
    .{ .width = 13, .ms = 24.6 }, .{ .width = 14, .ms = 24.7 }, .{ .width = 15, .ms = 24.9 }, .{ .width = 16, .ms = 25.0 },
};

pub const df_prior = [_]f64{ 0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68, 0.65, 0.62, 0.60, 0.58, 0.55, 0.52, 0.50, 0.48 };

/// Builds `lanes.Model` scheduler facts for BF16 or EXL3 with optional DFlash-2 drafter.
pub fn modelFacts(draft_block: ?u32, has_exl3: bool, max_streams: u32, window: u32, batch_rows: u32) lanes.Model {
    if (draft_block) |B| {
        return .{
            .exact_width = window,
            .hidden_rows = true,
            .batch_rows = batch_rows,
            .max_streams = max_streams,
            .streams_exact = true,
            .copy_drafts = true,
            .mtp = true,
            .speculate = true,
            .speculate_early = false,
            .plain_guard = false,
            .draft_streams = true,
            .fixed_draft_block = has_exl3,
            .draft_probabilities = true,
            .head_trees = false,
            .drafts = B - 1,
            .mtp_step_ms = if (has_exl3) 3.5 / @as(f64, @floatFromInt(@max(B -| 1, 1))) else 4.4,
            .window_costs = (if (has_exl3) &df_window_costs_exl3 else &df_window_costs_bf16)[0..B],
            .draft_prior = df_prior[0..@min(B - 1, df_prior.len)],
        };
    }
    return .{
        .exact_width = window,
        .hidden_rows = true,
        .batch_rows = batch_rows,
        .max_streams = max_streams,
        .streams_exact = true,
        .copy_drafts = true,
    };
}

/// Chunk size (multiple of 128) for transient BF16 dequant buffer (~26 MiB at K=6656).
const dequant_chunk_rows: u32 = 2048;

/// Chunk-dequantizes an EXL3 `lm_head` on GPU once at load and packs `vocab` rows into DFlash-2 Q8/Q4_g64.
pub fn packExl3LmHead(
    device: mtl.Device,
    queue: mtl.Queue,
    quant_pipe: mtl.Pipeline,
    bits: cfg.PackBits,
    em: exl3_w.Exl3Mat,
    vocab: u32,
    hidden: u32,
    wp_buf: mtl.Buffer,
    sp_buf: mtl.Buffer,
) !void {
    if (em.nax != null) return error.DrafterTensorShape;
    if (em.mat.k != hidden or em.mat.n < vocab or (vocab & 15) != 0 or (hidden & 63) != 0) {
        return error.DrafterTensorShape;
    }
    var deq = try dequant.Pipelines.load(device);
    defer deq.deinit();

    // Overlap dequant and quant across two private staging buffers in one command buffer.
    const opts = mtl.ResourceOptions.private | mtl.ResourceOptions.untracked;
    const chunk_cap: u32 = @min(dequant_chunk_rows, vocab);
    const stage_bytes: usize = @as(usize, chunk_cap) * hidden * 2;
    const n_chunks: usize = (vocab + chunk_cap - 1) / chunk_cap;
    const n_bufs: usize = if (n_chunks > 1) 2 else 1;
    var stage: [2]mtl.Buffer = undefined;
    var built: usize = 0;
    errdefer for (0..built) |i| stage[i].deinit();
    while (built < n_bufs) : (built += 1) {
        stage[built] = try device.buffer(stage_bytes, opts);
    }
    defer for (0..n_bufs) |i| stage[i].deinit();

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cmd = queue.commandBufferUnretained();
    const enc = cmd.compute(.concurrent);

    var ci: usize = 0;
    while (ci <= n_chunks) : (ci += 1) {
        if (ci > 0) {
            const prev_row0: u32 = @intCast((ci - 1) * chunk_cap);
            const prev_rows: u32 = @min(chunk_cap, vocab - prev_row0);
            const elems: usize = @as(usize, prev_row0) * hidden;
            enc.setPipeline(quant_pipe);
            enc.setBuffer(stage[(ci - 1) & 1], 0, 0);
            enc.setBuffer(wp_buf, bits.wpBytes(elems), 1);
            enc.setBuffer(sp_buf, bits.spBytes(elems), 2);
            enc.setValue(cfg.Q8SetupArgs{ .N = prev_rows, .K = hidden }, 3);
            enc.dispatchGroups(mtl.Size.of(hidden / 64, prev_rows / 16, 1), mtl.Size.of(128, 1, 1));
        }
        if (ci < n_chunks) {
            const row0: u32 = @intCast(ci * chunk_cap);
            const want_rows: u32 = @min(chunk_cap, vocab - row0);
            try deq.encodeRowsBf16(enc, em.mat, .{ .buffer = stage[ci & 1], .offset = 0 }, row0, want_rows, hidden);
        }
        if (ci < n_chunks) enc.barrier();
    }

    enc.end();
    cmd.commit();
    cmd.wait();
    if (cmd.failure() != null) return error.MuseGlimmerGpuFailed;
}

/// Dispatches DFlash-2 draft logits through packed Q8/Q4_g64 NAX when packed, else BF16 or EXL3 fallback.
pub fn encodeDraftLmHead(
    pipes: *const cfg.DfPipelines,
    k: *const kernels.Kernels,
    exl3_gpu: ?*const exl3.Gpu,
    e: mtl.ComputeEncoder,
    x: store.Ref,
    target_lm_head: exl3_w.Linear,
    lmh_bits: cfg.PackBits,
    lmh_wp: ?mtl.Buffer,
    lmh_sp: ?mtl.Buffer,
    logits: store.Ref,
    logits_stride: u32,
    rows: u32,
    hidden: u32,
    vocab: u32,
) void {
    if (rows <= 16) {
        if (lmh_wp) |wp| if (lmh_sp) |sp| {
            if (pipes.densePipe(lmh_bits, true, (hidden & 511) == 0)) |d| {
                e.setPipeline(d.pipe);
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(wp, 0, 1);
                e.setBuffer(sp, 0, 2);
                e.setBuffer(logits.buf, logits.off, 3);
                e.setValue(kernels.DenseArgs{
                    .K = hidden,
                    .N = vocab,
                    .rows = rows,
                    .x_stride = hidden,
                    .y_stride = vocab,
                }, 4);
                e.dispatchGroups(mtl.Size.of(vocab / lmh_bits.denseBn(), (rows + 15) / 16, 1), mtl.Size.of(d.threads, 1, 1));
                return;
            }
        };
    }
    switch (target_lm_head) {
        .bf16 => |w| k.dense(e, x, w, logits, true, .{
            .K = hidden,
            .N = vocab,
            .rows = rows,
            .x_stride = hidden,
            .y_stride = vocab,
        }),
        .exl3 => |em| exl3_gpu.?.encodeExl3(e, em, x, logits, true, .{
            .K = hidden,
            .N = @intCast(em.mat.n),
            .rows = rows,
            .x_stride = hidden,
            .y_stride = logits_stride,
        }),
    }
}

/// Dispatches DFlash-2 softcap + top-k pass 1, handling padded EXL3 `logits_stride` on non-NAX fallback.
pub fn encodeDraftTopkP1(
    pipes: *const cfg.DfPipelines,
    e: mtl.ComputeEncoder,
    logits: mtl.Buffer,
    p1_v: mtl.Buffer,
    p1_i: mtl.Buffer,
    logits_stride: u32,
    vocab: u32,
    rows: u32,
    out_mult: f32,
    softcap: f32,
) void {
    if (logits_stride == vocab) {
        e.setPipeline(pipes.softcap_topk_p1);
        e.setBuffer(logits, 0, 0);
        e.setBuffer(p1_v, 0, 1);
        e.setBuffer(p1_i, 0, 2);
        e.setValue(cfg.DfTopkP1Args{ .vocab = vocab, .rows = rows, .chunks = cfg.topk_chunks, .out_mult = out_mult, .softcap = softcap }, 3);
        e.dispatchGroups(mtl.Size.of(cfg.topk_chunks, rows, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    for (0..rows) |r| {
        e.setPipeline(pipes.softcap_topk_p1);
        e.setBuffer(logits, r * logits_stride * 4, 0);
        e.setBuffer(p1_v, r * cfg.topk_chunks * cfg.topk_k * 4, 1);
        e.setBuffer(p1_i, r * cfg.topk_chunks * cfg.topk_k * 4, 2);
        e.setValue(cfg.DfTopkP1Args{ .vocab = vocab, .rows = 1, .chunks = cfg.topk_chunks, .out_mult = out_mult, .softcap = softcap }, 3);
        e.dispatchGroups(mtl.Size.of(cfg.topk_chunks, 1, 1), mtl.Size.of(256, 1, 1));
    }
}

/// Dispatches conditional CandidateSelector softmax lattice `edge_probs[slots][top][top]` alongside `mg_df_walk`.
pub fn encodeDraftTreeEdges(
    pipes: *const cfg.DfPipelines,
    e: mtl.ComputeEncoder,
    uv: mtl.Buffer,
    ui: mtl.Buffer,
    sg_h: mtl.Buffer,
    pred_cb: store.Ref,
    succ_cb: store.Ref,
    edge_probs: mtl.Buffer,
    a: cfg.DfTreeEdgesArgs,
) void {
    e.setPipeline(pipes.tree_edges);
    e.setBuffer(uv, 0, 0);
    e.setBuffer(ui, 0, 1);
    e.setBuffer(sg_h, 0, 2);
    e.setBuffer(pred_cb.buf, pred_cb.off, 3);
    e.setBuffer(succ_cb.buf, succ_cb.off, 4);
    e.setBuffer(edge_probs, 0, 5);
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of(a.top, a.slots, 1), mtl.Size.of(256, 1, 1));
}

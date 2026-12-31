//! Full forward round, MTP step, and EP=2 TB5 RDMA dispatch for lossless Ling Metal.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("native_kernels.zig");
const rdma_moe = @import("rdma_moe.zig");
const Graph = @import("native_graph.zig").Graph;
const State = @import("native_state.zig").State;
const scratch_mod = @import("native_scratch.zig");
const layer_mod = @import("native_round_layer.zig");
pub const widestStep = layer_mod.widestStep;
const Ref = kernels.Ref;

pub const Segment = scratch_mod.Segment;
pub const LogitsMode = scratch_mod.LogitsMode;
pub const VisionSpan = scratch_mod.VisionSpan;
pub const SlotVision = scratch_mod.SlotVision;
pub const VisionCopy = scratch_mod.VisionCopy;
pub const TapCapture = scratch_mod.TapCapture;
pub const SampleSpan = scratch_mod.SampleSpan;
pub const Scratch = scratch_mod.Scratch;
pub const slotPos3 = scratch_mod.slotPos3;
pub const writeRowAngles = scratch_mod.writeRowAngles;
pub const linearProjRows = layer_mod.linearProjRows;

const DfTapArgs = extern struct { rows: u32, hidden: u32, streams: u32, taps: u32, at: u32, mode: u32 };

/// Encode one native MTP step (embed + enorm/hnorm + eh_proj + MTP layer + optional head/greedy).
pub fn encodeMtpStep(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, e: mtl.ComputeEncoder, ids_ref: Ref, h_in: Ref, mrows_ref: Ref, angles_ref: Ref, rows_n: u32, nseg: u32, out_rows: []const u32, h_out: Ref, tokens_out: Ref) void {
    const mtp = &g.mtp.?;
    const c = &g.c;
    const H = c.hidden;

    k.embedRows(e, ids_ref, .{ .buf = g.embed }, sc.ref("delta"), rows_n, H);
    e.barrier();
    k.rmsNorm(e, sc.ref("delta"), .{ .buf = mtp.enorm }, sc.ref("proj"), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    k.rmsNorm(e, h_in, .{ .buf = mtp.hnorm }, sc.ref("proj").at(@as(usize, H) * 2), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    e.barrier();
    linearProjRows(k, g, sc, e, sc.ref("proj"), mtp.eh_proj, sc.ref("x"), rows_n, 2 * H, H, 2 * H, H, false);
    e.barrier();
    k.rmsNorm(e, sc.ref("x"), .{ .buf = mtp.layer.in_norm }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    e.barrier();
    layer_mod.encodeLayer(k, g, sc, st, e, c.layers, &mtp.layer, null, st.mtpMlaCache(), rows_n, nseg, mrows_ref, angles_ref);
    if (out_rows.len == 0) return;

    var contiguous = (out_rows.len == rows_n);
    if (contiguous) {
        for (out_rows, 0..) |r, idx| {
            if (r != idx) {
                contiguous = false;
                break;
            }
        }
    }
    if (contiguous) {
        k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = mtp.final_norm }, h_out, rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    } else {
        for (out_rows, 0..) |r, oi| {
            const src_off = @as(usize, r) * H * 2;
            const dst_off = @as(usize, oi) * H * 2;
            k.addRmsNorm(e, sc.ref("x").at(src_off), sc.ref("delta").at(src_off), .{ .buf = mtp.final_norm }, h_out.at(dst_off), 1, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
        }
    }
    e.barrier();
    const out_n: u32 = @intCast(out_rows.len);
    linearProjRows(k, g, sc, e, h_out, g.lm_head, sc.ref("logits"), out_n, H, c.vocab, H, c.vocab, false);
    e.barrier();
    if (c.hasVocabMask()) {
        k.maskVocab(e, sc.ref("logits"), out_n, c.vocab, c.effectiveValidVocab(), c.llada3_mask_token);
        e.barrier();
    }
    k.greedy(e, sc.ref("logits"), tokens_out, out_n, c.vocab);
    e.barrier();
}

/// Encode an MTP prefill absorb pass into `cb`, blitting image embeddings over placeholder tokens if needed.
pub fn encodeMtpPrefillAbsorb(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer, ids_ref: Ref, h_in: Ref, mrows_ref: Ref, angles_ref: Ref, rows_n: u32, vis_copy: ?VisionCopy) void {
    const mtp = &g.mtp.?;
    const c = &g.c;
    const H = c.hidden;
    const do_blit = if (vis_copy) |vc| scratch_mod.hasVisionOverlap(vc, rows_n) else false;
    var e = cb.compute(.concurrent);
    k.embedRows(e, ids_ref, .{ .buf = g.embed }, sc.ref("delta"), rows_n, H);
    if (do_blit) {
        e.end();
        scratch_mod.blitVisionSpans(cb, vis_copy.?, sc.delta, rows_n, H);
        e = cb.compute(.concurrent);
    } else {
        e.barrier();
    }
    k.rmsNorm(e, sc.ref("delta"), .{ .buf = mtp.enorm }, sc.ref("proj"), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    k.rmsNorm(e, h_in, .{ .buf = mtp.hnorm }, sc.ref("proj").at(@as(usize, H) * 2), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    e.barrier();
    linearProjRows(k, g, sc, e, sc.ref("proj"), mtp.eh_proj, sc.ref("x"), rows_n, 2 * H, H, 2 * H, H, false);
    e.barrier();
    k.rmsNorm(e, sc.ref("x"), .{ .buf = mtp.layer.in_norm }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    e.barrier();
    layer_mod.encodeLayer(k, g, sc, st, e, c.layers, &mtp.layer, null, st.mtpMlaCache(), rows_n, 1, mrows_ref, angles_ref);
    e.end();
}

fn captureTapIfNeeded(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, e: mtl.ComputeEncoder, li: u32, has_next: bool, rows_n: u32, tap_cap: ?TapCapture, final_norm_done: *bool) void {
    const tc = tap_cap orelse return;
    const H = g.c.hidden;
    for (tc.layers, 0..) |want, slot_idx| {
        if (want == li) {
            if (!has_next) {
                k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = g.c.eps });
                e.barrier();
                final_norm_done.* = true;
            }
            const ta: DfTapArgs = .{ .rows = rows_n, .hidden = H, .streams = 1, .taps = @intCast(tc.layers.len), .at = @intCast(slot_idx), .mode = 0 };
            e.setPipeline(tc.pipe);
            e.setBuffer(sc.x, 0, 0);
            e.setBuffer(tc.dst, 0, 1);
            e.setBytes(std.mem.asBytes(&ta), 2);
            e.dispatchGroups(mtl.Size.of((@as(usize, H) + 255) / 256, rows_n, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            break;
        }
    }
}

fn encodeFinalHead(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, e: mtl.ComputeEncoder, mode: LogitsMode, sample_spans: []const SampleSpan, final_norm_done: bool) void {
    const c = &g.c;
    const H = c.hidden;
    switch (mode) {
        .none => {},
        .hidden_only => {
            if (!final_norm_done) {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
            }
        },
        .all => {
            if (!final_norm_done) {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
                e.barrier();
            }
            linearProjRows(k, g, sc, e, sc.ref("xin"), g.lm_head, sc.ref("logits"), sc.rows, H, c.vocab, H, c.vocab, false);
            e.barrier();
            if (c.hasVocabMask()) {
                k.maskVocab(e, sc.ref("logits"), sc.rows, c.vocab, c.effectiveValidVocab(), c.llada3_mask_token);
                e.barrier();
            }
            const all_sampled = sample_spans.len == 1 and sample_spans[0].first == 0 and sample_spans[0].count == sc.rows and k.sample_full != null;
            if (all_sampled) {
                k.sampleFull(e, sc.ref("logits"), sc.ref("sample_seeds"), sc.ref("sample_pos"), sc.ref("sample_cfg"), sc.ref("sample_kcap"), sc.ref("tokens"), sc.rows, c.vocab);
            } else {
                k.greedy(e, sc.ref("logits"), sc.ref("tokens"), sc.rows, c.vocab);
                if (sample_spans.len > 0 and k.sample_full != null) {
                    e.barrier();
                    for (sample_spans) |sp| {
                        if (sp.count == 0) continue;
                        k.sampleFull(
                            e,
                            sc.ref("logits").at(@as(usize, sp.first) * c.vocab * 2),
                            sc.ref("sample_seeds").at(@as(usize, sp.first) * 8),
                            sc.ref("sample_pos").at(@as(usize, sp.first) * 4),
                            sc.ref("sample_cfg").at(@as(usize, sp.first) * 16),
                            sc.ref("sample_kcap").at(@as(usize, sp.first) * 4),
                            sc.ref("tokens").at(@as(usize, sp.first) * 4),
                            sp.count,
                            c.vocab,
                        );
                    }
                }
            }
        },
        .last => {
            const last_off = @as(usize, sc.rows - 1) * H * 2;
            const xin_last = if (final_norm_done) sc.ref("xin").at(last_off) else blk: {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x").at(last_off), sc.ref("delta").at(last_off), .{ .buf = g.final_norm }, sc.ref("xin"), 1, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x").at(last_off), .{ .buf = g.final_norm }, sc.ref("xin"), 1, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
                e.barrier();
                break :blk sc.ref("xin");
            };
            linearProjRows(k, g, sc, e, xin_last, g.lm_head, sc.ref("logits"), 1, H, c.vocab, H, c.vocab, false);
            e.barrier();
            if (c.hasVocabMask()) {
                k.maskVocab(e, sc.ref("logits"), 1, c.vocab, c.effectiveValidVocab(), c.llada3_mask_token);
                e.barrier();
            }
            k.greedy(e, sc.ref("logits"), sc.ref("tokens"), 1, c.vocab);
        },
        .last_and_hidden => {
            if (!final_norm_done) {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
                e.barrier();
            }
            const last_off = @as(usize, sc.rows - 1) * H * 2;
            linearProjRows(k, g, sc, e, sc.ref("xin").at(last_off), g.lm_head, sc.ref("logits"), 1, H, c.vocab, H, c.vocab, false);
            e.barrier();
            if (c.hasVocabMask()) {
                k.maskVocab(e, sc.ref("logits"), 1, c.vocab, c.effectiveValidVocab(), c.llada3_mask_token);
                e.barrier();
            }
            k.greedy(e, sc.ref("logits"), sc.ref("tokens"), 1, c.vocab);
        },
    }
}

/// Execute full forward round with EP=2 Thunderbolt 5 RDMA overlapping Rank 0 and Rank 1 MoE layers.
pub fn runWithRemoteMoe(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, queue: mtl.Queue, mode: LogitsMode, vis_copy: ?VisionCopy, tap_cap: ?TapCapture, sample_spans: []const SampleSpan) !void {
    const rc = g.remote_moe.?;
    const c = &g.c;
    const H = c.hidden;
    const rows_n = sc.rows;
    const topk = c.topk;
    const tids_all = sc.tids.slice(u32, @as(usize, rows_n) * topk);
    const tw_all = sc.tw.slice(f32, @as(usize, rows_n) * topk);
    const xin_bytes = sc.xin.contents()[0 .. @as(usize, rows_n) * H * 2];
    const rem_bytes = sc.rdma_remote.contents()[0 .. @as(usize, rows_n) * H * 4];
    const chunk_cap = rdma_moe.rdma_chunk_rows;

    const cb0 = queue.commandBuffer();
    var e = cb0.compute(.concurrent);
    k.embedRows(e, sc.ref("ids"), .{ .buf = g.embed }, sc.ref("x"), rows_n, H);
    if (if (vis_copy) |vc| scratch_mod.hasVisionOverlap(vc, rows_n) else false) {
        e.end();
        scratch_mod.blitVisionSpans(cb0, vis_copy.?, sc.x, rows_n, H);
        e = cb0.compute(.concurrent);
    } else {
        e.barrier();
    }
    if (g.layers.len > 0) {
        k.rmsNorm(e, sc.ref("x"), .{ .buf = g.layers[0].in_norm }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
        e.barrier();
    }

    var cur_cb = cb0;
    var final_norm_done = false;
    for (0..g.layers.len) |i| {
        const li: u32 = @intCast(i);
        const w = &g.layers[i];
        const next_w: ?mtl.Buffer = if (i + 1 < g.layers.len) g.layers[i + 1].in_norm else null;
        const mla_addr: u64 = if (w.attn == .mla) st.mlaCache(li) else 0;
        if (w.mlp == .dense) {
            layer_mod.encodeLayer(k, g, sc, st, e, li, w, next_w, mla_addr, rows_n, sc.nseg, sc.ref("mrows"), sc.ref("angles"));
            captureTapIfNeeded(k, g, sc, e, li, next_w != null, rows_n, tap_cap, &final_norm_done);
            continue;
        }
        layer_mod.encodeLayerPreMoe(k, g, sc, st, e, li, w, mla_addr, rows_n, sc.nseg, sc.ref("mrows"), sc.ref("angles"));
        e.end();
        cur_cb.commit();
        cur_cb.wait();
        if (cur_cb.failure() != null) return error.LingGpuFailed;

        const c0_rows: u32 = @min(rows_n, chunk_cap);
        const seq0 = try rc.sendReq(li, c0_rows, rdma_moe.flag_ep, tids_all[0 .. @as(usize, c0_rows) * topk], tw_all[0 .. @as(usize, c0_rows) * topk], xin_bytes[0 .. @as(usize, c0_rows) * H * 2]);
        const moe_cb = queue.commandBuffer();
        {
            const e_moe = moe_cb.compute(.concurrent);
            layer_mod.encodeLayerLocalMoe(k, g, sc, e_moe, li, w, rows_n, true);
            e_moe.end();
        }
        moe_cb.commit();
        {
            errdefer moe_cb.wait();
            try rc.recvResp(seq0, li, c0_rows, rem_bytes[0 .. @as(usize, c0_rows) * H * 4]);
            var r0: u32 = c0_rows;
            while (r0 < rows_n) {
                const cn: u32 = @min(rows_n - r0, chunk_cap);
                const p0 = @as(usize, r0) * topk;
                const bx0 = @as(usize, r0) * H * 2;
                const br0 = @as(usize, r0) * H * 4;
                const seq = try rc.sendReq(li, cn, rdma_moe.flag_ep, tids_all[p0..][0 .. @as(usize, cn) * topk], tw_all[p0..][0 .. @as(usize, cn) * topk], xin_bytes[bx0..][0 .. @as(usize, cn) * H * 2]);
                try rc.recvResp(seq, li, cn, rem_bytes[br0..][0 .. @as(usize, cn) * H * 4]);
                r0 += cn;
            }
        }
        moe_cb.wait();
        if (moe_cb.failure() != null) return error.LingGpuFailed;

        cur_cb = queue.commandBuffer();
        e = cur_cb.compute(.concurrent);
        k.fp8EpMerge(e, sc.ref("rdma_local"), sc.ref("rdma_remote"), sc.ref("sh"), sc.ref("delta"), rows_n * H, w.mlp.moe.shared != null);
        e.barrier();
        if (next_w) |nw| {
            k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = nw }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
            e.barrier();
        }
        captureTapIfNeeded(k, g, sc, e, li, next_w != null, rows_n, tap_cap, &final_norm_done);
    }

    encodeFinalHead(k, g, sc, e, mode, sample_spans, final_norm_done);
    e.end();
    cur_cb.commit();
    cur_cb.wait();
    if (cur_cb.failure() != null) return error.LingGpuFailed;
}

/// Encode a contiguous layer range `[start_layer, end_layer)` into `cb`, including embed at 0 and logits at end.
pub fn encodeRange(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer, start_layer: usize, end_layer: usize, mode: LogitsMode) void {
    encodeRangeFull(k, g, sc, st, cb, start_layer, end_layer, mode, null, null, &.{});
}

pub fn encodeRangeWithVision(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer, start_layer: usize, end_layer: usize, mode: LogitsMode, vis_copy: ?VisionCopy) void {
    encodeRangeFull(k, g, sc, st, cb, start_layer, end_layer, mode, vis_copy, null, &.{});
}

pub fn encodeRangeFull(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer, start_layer: usize, end_layer: usize, mode: LogitsMode, vis_copy: ?VisionCopy, tap_cap: ?TapCapture, sample_spans: []const SampleSpan) void {
    const c = &g.c;
    const H = c.hidden;
    var e = cb.compute(.concurrent);
    if (start_layer == 0) {
        k.embedRows(e, sc.ref("ids"), .{ .buf = g.embed }, sc.ref("x"), sc.rows, H);
        if (if (vis_copy) |vc| scratch_mod.hasVisionOverlap(vc, sc.rows) else false) {
            e.end();
            scratch_mod.blitVisionSpans(cb, vis_copy.?, sc.x, sc.rows, H);
            e = cb.compute(.concurrent);
        } else {
            e.barrier();
        }
        if (g.layers.len > 0) {
            k.rmsNorm(e, sc.ref("x"), .{ .buf = g.layers[0].in_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
            e.barrier();
        }
    }
    var final_norm_done = false;
    for (start_layer..end_layer) |i| {
        const next_w: ?mtl.Buffer = if (i + 1 < g.layers.len) g.layers[i + 1].in_norm else null;
        const mla_addr: u64 = if (g.layers[i].attn == .mla) st.mlaCache(@intCast(i)) else 0;
        layer_mod.encodeLayer(k, g, sc, st, e, @intCast(i), &g.layers[i], next_w, mla_addr, sc.rows, sc.nseg, sc.ref("mrows"), sc.ref("angles"));
        captureTapIfNeeded(k, g, sc, e, @intCast(i), next_w != null, sc.rows, tap_cap, &final_norm_done);
    }
    if (end_layer == g.layers.len) encodeFinalHead(k, g, sc, e, mode, sample_spans, final_norm_done);
    e.end();
}

pub fn encodeWithMode(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer, mode: LogitsMode) void {
    encodeRange(k, g, sc, st, cb, 0, g.layers.len, mode);
}

pub fn encode(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer) void {
    encodeWithMode(k, g, sc, st, cb, .all);
}

/// Encode LLaDA3 read-only bidirectional preview over `sc.rows` (`[anchor, MASK x (T-1)]`) + top-20 shortlist.
pub fn encodeBidirectionalPreview(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer, out_ids: Ref, out_lp: Ref) !void {
    const c = &g.c;
    if (sc.rows < 2 or c.vocab < 512 or (c.vocab & 255) != 0) return error.BadVocabMask;
    const H = c.hidden;
    const e = cb.compute(.concurrent);
    defer e.end();
    k.embedRows(e, sc.ref("ids"), .{ .buf = g.embed }, sc.ref("x"), sc.rows, H);
    e.barrier();
    if (g.layers.len > 0) {
        k.rmsNorm(e, sc.ref("x"), .{ .buf = g.layers[0].in_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
        e.barrier();
    }
    for (0..g.layers.len) |i| {
        const next_w: ?mtl.Buffer = if (i + 1 < g.layers.len) g.layers[i + 1].in_norm else null;
        const mla_addr: u64 = if (g.layers[i].attn == .mla) st.mlaCache(@intCast(i)) else 0;
        layer_mod.encodeLayerBidir(k, g, sc, st, e, @intCast(i), &g.layers[i], next_w, mla_addr, sc.rows, sc.nseg, sc.ref("mrows"), sc.ref("mrows_attend"), sc.ref("angles"));
    }
    if (g.layers.len > 0) {
        k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    } else {
        k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    }
    e.barrier();
    const n_mask: u32 = sc.rows - 1;
    linearProjRows(k, g, sc, e, sc.ref("xin").at(@as(usize, H) * 2), g.lm_head, sc.ref("logits"), n_mask, H, c.vocab, H, c.vocab, false);
    e.barrier();
    if (c.hasVocabMask()) {
        k.maskVocab(e, sc.ref("logits"), n_mask, c.vocab, c.effectiveValidVocab(), c.llada3_mask_token);
        e.barrier();
    }
    try k.llada3Shortlist(e, sc.ref("logits"), out_ids, out_lp, .{ .rows = n_mask, .vocab = c.vocab, .row_offset = 0 });
}

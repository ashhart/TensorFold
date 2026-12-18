//! One forward round for Ling-3.1/3.2 (KDA + MLA + Dense + EXL3/BF16 MoE + LM head) in a single command buffer.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("native_kernels.zig");
const Graph = @import("native_graph.zig").Graph;
const State = @import("native_state.zig").State;
const scratch = @import("native_round_scratch.zig");
const layer = @import("native_round_layer.zig");

const Ref = kernels.Ref;
const DfTapArgs = scratch.DfTapArgs;
const hasVisionOverlap = scratch.hasVisionOverlap;
const blitVisionSpans = scratch.blitVisionSpans;
const linearProj = layer.linearProj;
const linearProjRows = layer.linearProjRows;
const encodeLayer = layer.encodeLayer;

pub const Segment = scratch.Segment;
pub const LogitsMode = scratch.LogitsMode;
pub const VisionSpan = scratch.VisionSpan;
pub const SlotVision = scratch.SlotVision;
pub const VisionCopy = scratch.VisionCopy;
pub const TapCapture = scratch.TapCapture;
pub const SampleSpan = scratch.SampleSpan;
pub const Scratch = scratch.Scratch;

pub const profileBreakdown = @import("native_round_profile.zig").profileBreakdown;

pub fn encodeMtpStep(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    e: mtl.ComputeEncoder,
    ids_ref: Ref,
    h_in: Ref,
    mrows_ref: Ref,
    angles_ref: Ref,
    rows_n: u32,
    nseg: u32,
    out_rows: []const u32,
    h_out: Ref,
    tokens_out: Ref,
) void {
    const mtp = &g.mtp.?;
    const c = &g.c;
    const H = c.hidden;

    k.embedRows(e, ids_ref, .{ .buf = g.embed }, sc.ref("delta"), rows_n, H);
    e.barrier();

    // Concatenate enorm(embed) and hnorm(h_in) into sc.proj [rows_n, 2*H] concurrently.
    k.rmsNorm(e, sc.ref("delta"), .{ .buf = mtp.enorm }, sc.ref("proj"), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    k.rmsNorm(e, h_in, .{ .buf = mtp.hnorm }, sc.ref("proj").at(@as(usize, H) * 2), rows_n, .{ .D = H, .x_stride = H, .y_stride = 2 * H, .eps = c.eps });
    e.barrier();

    linearProjRows(k, g, sc, e, sc.ref("proj"), mtp.eh_proj, sc.ref("x"), rows_n, 2 * H, H, 2 * H, H, false);
    e.barrier();

    k.rmsNorm(e, sc.ref("x"), .{ .buf = mtp.layer.in_norm }, sc.ref("xin"), rows_n, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
    e.barrier();

    encodeLayer(k, g, sc, st, e, c.layers, &mtp.layer, null, st.mtpMlaCache(), rows_n, nseg, mrows_ref, angles_ref);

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
    k.greedy(e, sc.ref("logits"), tokens_out, out_n, c.vocab);
    e.barrier();
}

/// Encode an MTP prefill absorb pass into `cb`, blitting image embeddings over placeholder tokens if needed.
pub fn encodeMtpPrefillAbsorb(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    cb: mtl.CommandBuffer,
    ids_ref: Ref,
    h_in: Ref,
    mrows_ref: Ref,
    angles_ref: Ref,
    rows_n: u32,
    vis_copy: ?VisionCopy,
) void {
    const mtp = &g.mtp.?;
    const c = &g.c;
    const H = c.hidden;
    const do_blit = if (vis_copy) |vc| hasVisionOverlap(vc, rows_n) else false;
    var e = cb.compute(.concurrent);
    k.embedRows(e, ids_ref, .{ .buf = g.embed }, sc.ref("delta"), rows_n, H);
    if (do_blit) {
        e.end();
        blitVisionSpans(cb, vis_copy.?, sc.delta, rows_n, H);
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
    encodeLayer(k, g, sc, st, e, c.layers, &mtp.layer, null, st.mtpMlaCache(), rows_n, 1, mrows_ref, angles_ref);
    e.end();
}

/// Encode a contiguous layer range `[start_layer, end_layer)` into `cb`, including embed at 0 and logits at end.
pub fn encodeRange(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    cb: mtl.CommandBuffer,
    start_layer: usize,
    end_layer: usize,
    mode: LogitsMode,
) void {
    encodeRangeWithVision(k, g, sc, st, cb, start_layer, end_layer, mode, null);
}

pub fn encodeRangeWithVision(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    cb: mtl.CommandBuffer,
    start_layer: usize,
    end_layer: usize,
    mode: LogitsMode,
    vis_copy: ?VisionCopy,
) void {
    encodeRangeFull(k, g, sc, st, cb, start_layer, end_layer, mode, vis_copy, null, &.{});
}

pub fn encodeRangeFull(
    k: *const kernels.Kernels,
    g: *const Graph,
    sc: *const Scratch,
    st: *const State,
    cb: mtl.CommandBuffer,
    start_layer: usize,
    end_layer: usize,
    mode: LogitsMode,
    vis_copy: ?VisionCopy,
    tap_cap: ?TapCapture,
    sample_spans: []const SampleSpan,
) void {
    const c = &g.c;
    const H = c.hidden;
    var e = cb.compute(.concurrent);
    if (start_layer == 0) {
        k.embedRows(e, sc.ref("ids"), .{ .buf = g.embed }, sc.ref("x"), sc.rows, H);
        const do_blit = if (vis_copy) |vc| hasVisionOverlap(vc, sc.rows) else false;
        if (do_blit) {
            e.end();
            blitVisionSpans(cb, vis_copy.?, sc.x, sc.rows, H);
            e = cb.compute(.concurrent);
        } else {
            e.barrier();
        }
        if (g.layers.len > 0) {
            k.rmsNorm(e, sc.ref("x"), .{ .buf = g.layers[0].in_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
            e.barrier();
        }
    }

    for (start_layer..end_layer) |i| {
        const next_w: ?mtl.Buffer = if (i + 1 < g.layers.len) g.layers[i + 1].in_norm else null;
        const mla_addr: u64 = if (g.layers[i].attn == .mla) st.mlaCache(@intCast(i)) else 0;
        encodeLayer(k, g, sc, st, e, @intCast(i), &g.layers[i], next_w, mla_addr, sc.rows, sc.nseg, sc.ref("mrows"), sc.ref("angles"));
        if (tap_cap) |tc| {
            const li: u32 = @intCast(i);
            for (tc.layers, 0..) |want, slot_idx| {
                if (want == li) {
                    const ta: DfTapArgs = .{
                        .rows = sc.rows,
                        .hidden = H,
                        .streams = 1,
                        .taps = @intCast(tc.layers.len),
                        .at = @intCast(slot_idx),
                        .mode = 0,
                    };
                    e.setPipeline(tc.pipe);
                    e.setBuffer(sc.x, 0, 0);
                    e.setBuffer(tc.dst, 0, 1);
                    e.setBytes(std.mem.asBytes(&ta), 2);
                    e.dispatchGroups(mtl.Size.of((@as(usize, H) + 255) / 256, sc.rows, 1), mtl.Size.of(256, 1, 1));
                    e.barrier();
                    break;
                }
            }
        }
    }

    if (end_layer == g.layers.len) {
        switch (mode) {
            .none => {},
            .hidden_only => {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
            },
            .all => {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
                e.barrier();
                linearProjRows(k, g, sc, e, sc.ref("xin"), g.lm_head, sc.ref("logits"), sc.rows, H, c.vocab, H, c.vocab, false);
                e.barrier();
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
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x").at(last_off), sc.ref("delta").at(last_off), .{ .buf = g.final_norm }, sc.ref("xin"), 1, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x").at(last_off), .{ .buf = g.final_norm }, sc.ref("xin"), 1, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
                e.barrier();
                linearProjRows(k, g, sc, e, sc.ref("xin"), g.lm_head, sc.ref("logits"), 1, H, c.vocab, H, c.vocab, false);
                e.barrier();
                k.greedy(e, sc.ref("logits"), sc.ref("tokens"), 1, c.vocab);
            },
            .last_and_hidden => {
                if (g.layers.len > 0) {
                    k.addRmsNorm(e, sc.ref("x"), sc.ref("delta"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                } else {
                    k.rmsNorm(e, sc.ref("x"), .{ .buf = g.final_norm }, sc.ref("xin"), sc.rows, .{ .D = H, .x_stride = H, .y_stride = H, .eps = c.eps });
                }
                e.barrier();
                const last_off = @as(usize, sc.rows - 1) * H * 2;
                linearProjRows(k, g, sc, e, sc.ref("xin").at(last_off), g.lm_head, sc.ref("logits"), 1, H, c.vocab, H, c.vocab, false);
                e.barrier();
                k.greedy(e, sc.ref("logits"), sc.ref("tokens"), 1, c.vocab);
            },
        }
    }
    e.end();
}

/// Encode the entire Ling forward pass into `cb` with configurable logits mode.
pub fn encodeWithMode(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer, mode: LogitsMode) void {
    encodeRange(k, g, sc, st, cb, 0, g.layers.len, mode);
}

/// Encode the entire Ling forward pass (embed -> L layers -> final norm -> lm_head -> argmax) into `cb`.
pub fn encode(k: *const kernels.Kernels, g: *const Graph, sc: *const Scratch, st: *const State, cb: mtl.CommandBuffer) void {
    encodeWithMode(k, g, sc, st, cb, .all);
}

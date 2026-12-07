//! Mini's whole 48-visit forward, encoded entirely on Metal for prompt chunks and decode.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const metal_reset = @import("reset.zig");
const experts = @import("experts.zig");
const loop = @import("loop.zig");
const dense_mma = @import("dense.zig");
const attention_dense = @import("forward_attention_dense.zig");
const tree = @import("tree.zig");
const conv = @import("forward_conv.zig");
const state = @import("state.zig");
const sample = @import("sample.zig");
const model_file = @import("model.zig");
const explain = @import("explain.zig");
const prof = @import("profile.zig");
const visit_impl = @import("forward_visit.zig");
const ops = @import("forward_ops.zig");
const Model = model_file.Model;
const commit = @import("commit.zig");

pub const Ref = state.Ref;
pub const RowMeta = attention.RowMeta;
pub const Draw = sample.Draw;
pub const DrawMode = sample.DrawMode;
pub const drawMode = sample.drawMode;
pub const Segment = struct { cache: *state.Cache, rows: usize, parents: ?[]const i32 = null };
pub const SegMeta = struct { is_tree: bool = false, max_depth: u32 = 0 };
/// The BF16 rows [off, off + rows * hidden * 2) of `buf` replace the normed embeddings of chunk rows [row, row + rows).
pub const ImageRows = struct { row: u32, rows: u32, buf: mtl.Buffer, off: usize = 0 };
pub const Options = struct {
    all: bool = false,
    decode: bool = false,
    logits: bool = true,
    ids: ?Ref = null,
    meta: ?attention.RowMeta = null,
    draw: ?Draw = null,
    draws: []const ?Draw = &.{},
    flight: ?*commit.Set(mtl) = null,
    taps: ?state.Ref = null,
    images: []const ImageRows = &.{},
    profile: ?*prof.Profiler = null,
};

pub const FinalPlan = @import("forward_final.zig").Plan;
pub const finalPlan = @import("forward_final.zig").plan;

const RArgs = extern struct { count: u32, boundary: u32 = 0 };
const NormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 };
pub const DenseArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };

const ref_helpers = @import("forward_refs.zig");
pub const r = ref_helpers.r;
pub const at = ref_helpers.at;
pub const row = ref_helpers.row;
pub const a = ref_helpers.a;
pub const routedExperts = ops.routedExperts;
pub fn x(x_: Ref) experts.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}
pub fn l(x_: Ref) loop.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}
pub fn arRow(s: *state.Scratch, role: usize, rows: usize, i: usize, gated: bool) Ref {
    return at(if (gated) s.gated else s.ar, (role * rows + i) * state.hidden * 4);
}
pub fn messageRow(s: *state.Scratch, core: usize, role: usize, i: usize) Ref {
    return at(s.messages, ((i * state.message_entries + core * 4 + role) * state.hidden) * 4);
}

/// One controller over every row: m's rows are a token's message entries apart; the bits equal per-row `loop.gates`.
pub fn gates(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, h: Ref, msg: Ref, c: model_file.Controller, out: Ref, rows: usize) !void {
    const stride: u32 = state.message_entries * state.hidden;
    switch (explain.reportGate(rows, m.loop.gates_mma != null)) {
        .mma => return loop.gatesRows(&m.loop, e, l(h), l(msg), stride, l(r(c.down)), l(r(c.forget)), l(r(c.gain)), l(out), @intCast(rows)),
        .scalar => {
            for (0..rows) |_| loop.gates(&m.loop, e, l(h), l(msg), l(r(c.down)), l(r(c.forget)), l(r(c.gain)), l(out), 1);
            return;
        },
        .split => {},
    }
    loop.gatesSplit(&m.loop, e, l(h), l(msg), stride, l(r(c.down)), l(r(c.forget)), l(r(c.gain)), l(out), l(at(s.gate_norm, 0)), l(at(s.gate_zeta, 0)), @intCast(rows));
}

pub fn runtime(m: *const Model, e: mtl.ComputeEncoder, op: model_file.RuntimeOp, refs: []const Ref, count: usize, boundary: usize) void {
    e.setPipeline(m.runtime[@backingInt(op)]);
    for (refs, 0..) |r_, i| e.setBuffer(r_.buf, r_.off, i);
    e.setValue(RArgs{ .count = @intCast(count), .boundary = @intCast(boundary) }, refs.len);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn copyBf16(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .copy_bf16, &.{ from, to }, count, 0);
}
pub fn captureTap(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, rows: usize, channel: usize) void {
    std.debug.assert(channel < state.feature_taps);
    runtime(m, e, .capture_tap, &.{ from, to }, rows * state.hidden, channel);
}
pub fn widen(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .widen, &.{ from, to }, count, 0);
}

pub fn norm(m: *const Model, e: mtl.ComputeEncoder, input: Ref, weight: ck.Tensor, out: Ref, rows: usize) void {
    e.setPipeline(m.norm);
    e.setBuffer(input.buf, input.off, 0);
    e.setBuffer(weight.buffer, weight.offset, 1);
    e.setValue(NormArgs{ .rows = @intCast(rows), .width = state.hidden, .eps = 1e-6 }, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub const DenseStep = struct { variant: usize, rows: usize };

/// Ceiling-power-of-two matvec variant for `left` rows, reading weights once per <=32 rows.
pub fn denseStep(left: usize) DenseStep {
    std.debug.assert(left > 0);
    const take = @min(left, 32);
    const variant: usize = if (take <= 1) 0 else if (take <= 2) 1 else if (take <= 4) 2 else if (take <= 8) 3 else if (take <= 16) 4 else 5;
    return .{ .variant = variant, .rows = take };
}

/// Every projection uses the shared BF16 matvec's FP32 reduction and one BF16 store.
pub fn dense(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    encodeDense(mtl.ComputeEncoder, m, e, weight, input, out, rows);
}

/// Dispatch helper parameterized on encoder so host tests record exact launch counts and arguments.
pub fn encodeDense(comptime Encoder: type, m: anytype, e: Encoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const k = weight.shape[weight.rank - 1];
    const n = weight.shape[weight.rank - 2];
    var base: usize = 0;
    while (base < rows) {
        const step = denseStep(rows - base);
        e.setPipeline(m.dense[step.variant]);
        e.setBuffer(input.buf, input.off + base * k * 2, 0);
        e.setBuffer(weight.buffer, weight.offset, 1);
        e.setValue(DenseArgs{ .rows = @intCast(step.rows), .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(n) }, 2);
        e.setBuffer(out.buf, out.off + base * n * 2, 3);
        e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
        base += step.rows;
    }
}

/// A visit's projection: `dense`, simdgroup matrices without tensor units, or register-tiled bf16 on tensor-unit GPUs.
pub fn project(m: *const Model, e: mtl.ComputeEncoder, weight: ck.Tensor, input: Ref, out: Ref, rows: usize) void {
    const n: u32 = @intCast(weight.shape[weight.rank - 2]);
    const call = dense_mma.Call{ .rows = @intCast(rows), .n = n, .k = @intCast(weight.shape[weight.rank - 1]), .ldy = n };
    switch (explain.reportProject(@intCast(rows), n, @intCast(weight.shape[weight.rank - 1]), n, m.dense_mma != null, m.dense_tiled != null)) {
        .dense_mma => return m.dense_mma.?.launch(e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, call),
        .dense_tiled => return m.dense_tiled.?.launch(e, .{ .buf = input.buf, .off = input.off }, .{ .buf = weight.buffer, .off = weight.offset }, .{ .buf = out.buf, .off = out.off }, call),
        .dense => dense(m, e, weight, input, out, rows),
    }
}

pub fn canPreFuse(v: *const layer_plan.Visit) bool {
    return v.layer != 0 and !(v.pass > 1 and v.layer == 6);
}

pub fn canPreFuseNorm(plan: *const layer_plan.Plan, v: *const layer_plan.Visit) bool {
    return canPreFuse(v) and !v.hasMessages() and plan.at(v.layer).kind == .local;
}
pub fn bankAndReset(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, rows: usize) void {
    // The second completed block of the previous pass is B12; its final p is P18.
    if (m.batch_reset) metal_reset.copyBF16Rows(m, e, at(s.blocks, 2 * state.hidden * 2), at(s.bank0, 0), rows) else for (0..rows) |i| {
        copyBf16(m, e, at(s.blocks, (i * state.block_slots + 2) * state.hidden * 2), row(s.bank0, i, state.hidden * 2), state.hidden);
    }
    copyBf16(m, e, at(s.p, 0), at(s.bank1, 0), rows * state.hidden);
    e.barrier();
    loop.crossPassMessageAttention(&m.loop, e, l(at(s.bank0, 0)), l(at(s.bank1, 0)), l(r(m.weights.cross_queries)), l(r(m.weights.cross_kv_queries)), l(at(s.messages, 0)), @intCast(rows));
    // The prelude p is restored, but every visit's KV and convolution state remains live.
    copyBf16(m, e, at(s.prelude, 0), at(s.p, 0), rows * state.hidden);
    e.barrier();
}

pub fn prepareAttentionInputs(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, rows: usize, pre_fused: bool, pre_fused_norm: bool) !void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    if (v.layer == 0) {
        glue.normBf16(&m.glue, e, at(s.p, 0), r(w.attn.q_norm), at(s.q_norm, 0), @intCast(rows));
        e.barrier();
        return;
    }
    if (pre_fused_norm) return;
    if (!pre_fused) {
        metal_reset.cachedAttention(m, e, s, v, rows);
        e.barrier();
    }
    const gated = v.hasMessages();
    if (gated) try ops.gateRoles(m, e, s, lp, w, v.layer - 6, rows);
    // An ungated local visit has exactly one AR result and one norm result; Q/K/V alias.
    if (!gated and lp.kind == .local) {
        norm(m, e, arRow(s, 0, rows, 0, false), w.attn.q_norm, at(s.q_norm, 0), rows);
    } else {
        norm(m, e, arRow(s, 0, rows, 0, gated), w.attn.q_norm, at(s.q_norm, 0), rows);
        norm(m, e, arRow(s, 1, rows, 0, gated), w.attn.k_norm, at(s.k_norm, 0), rows);
        norm(m, e, arRow(s, 2, rows, 0, gated), w.attn.v_norm, at(s.v_norm, 0), rows);
    }
    e.barrier();
}

pub fn postConv(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, segments: []const Segment, meta: []const SegMeta, slot: usize, cs: usize, raw: Ref, weight: ck.Tensor, out: Ref) void {
    if (conv.fusedConv(segments, meta)) return conv.postConv(m, e, s, segments, slot, cs, raw, weight, out);
    var base: usize = 0;
    for (segments, meta) |seg, sm| {
        conv.staticPostConv(m, e, s, seg.cache, slot, cs, raw, weight, out, base, seg.rows, sm.is_tree);
        base += seg.rows;
    }
}

fn stageConvInput(m: *const Model, e: mtl.ComputeEncoder, cache: *state.Cache, slot: usize, conv_state: usize, raw: Ref, base: usize, rows: usize, taps: Ref) Ref {
    const channels = state.convWidth(conv_state);
    copyBf16(m, e, cache.history(slot, conv_state), taps, 3 * channels);
    copyBf16(m, e, at(raw.buf, raw.off + base * channels * 2), at(taps.buf, taps.off + 3 * channels * 2), rows * channels);
    return taps;
}

pub fn convInputForAttention(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize, key: bool, is_tree: bool) !void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    const conv_state: usize = if (key) 0 else 1;
    const out = if (key) at(s.k_conv, base * state.kv_width * 2) else at(s.v_conv, base * state.kv_width * 2);
    const projected = if (key) at(s.k_raw, base * state.kv_width * 2) else at(s.v_raw, base * state.kv_width * 2);
    const normalized = if (key) at(s.k_norm, 0) else if (v.hasMessages() or lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    const hist = cache.history(v.cache_slot, conv_state);
    if (is_tree) {
        const src = at(s.conv_src, base * 4 * 4);
        switch (if (key) w.attn.k_conv else w.attn.v_conv) {
            .static => |weight| tree.convStatic(&m.tree, e, hist, projected, r(weight), src, out, @intCast(rows), state.kv_width),
            .dynamic => |d| tree.convDynamic(&m.tree, e, hist, projected, at(normalized.buf, normalized.off + base * state.hidden * 2), r(d.static_w), r(d.projection), src, out, @intCast(rows), state.kv_width),
        }
    } else switch (if (key) w.attn.k_conv else w.attn.v_conv) {
        .static => |weight| glue.convStaticInplace(&m.glue, e, hist, projected, r(weight), out, @intCast(rows), state.kv_width),
        .dynamic => |d| glue.convDynamicInplace(&m.glue, e, hist, projected, at(normalized.buf, normalized.off + base * state.hidden * 2), r(d.static_w), r(d.projection), out, @intCast(rows), state.kv_width),
    }
    ops.stageConvRows(m, e, cache, v.cache_slot, conv_state, projected, 0, rows);
}

pub fn convInputsForAttention(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize, segment: usize, is_tree: bool) void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    const k_raw = at(s.k_raw, base * state.kv_width * 2);
    const v_raw = at(s.v_raw, base * state.kv_width * 2);
    const k_out = at(s.k_conv, base * state.kv_width * 2);
    const v_out = at(s.v_conv, base * state.kv_width * 2);
    const k_in = at(s.k_norm, base * state.hidden * 2);
    const v_norm = if (v.hasMessages() or lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    const v_in = at(v_norm.buf, v_norm.off + base * state.hidden * 2);
    if (is_tree) {
        const src = at(s.conv_src, base * 4 * 4);
        const k_hist = cache.history(v.cache_slot, 0);
        const v_hist = cache.history(v.cache_slot, 1);
        switch (w.attn.k_conv) {
            .static => |kw| tree.convStatic(&m.tree, e, k_hist, k_raw, r(kw), src, k_out, @intCast(rows), state.kv_width),
            .dynamic => |kd| tree.convDynamic(&m.tree, e, k_hist, k_raw, k_in, r(kd.static_w), r(kd.projection), src, k_out, @intCast(rows), state.kv_width),
        }
        switch (w.attn.v_conv) {
            .static => |vw| tree.convStatic(&m.tree, e, v_hist, v_raw, r(vw), src, v_out, @intCast(rows), state.kv_width),
            .dynamic => |vd| tree.convDynamic(&m.tree, e, v_hist, v_raw, v_in, r(vd.static_w), r(vd.projection), src, v_out, @intCast(rows), state.kv_width),
        }
        return;
    }
    const stage_base = state.convStageByteOffset(base, segment);
    const k_taps = stageConvInput(m, e, cache, v.cache_slot, 0, at(s.k_raw, 0), base, rows, at(s.conv_stage, stage_base));
    const v_taps = stageConvInput(m, e, cache, v.cache_slot, 1, at(s.v_raw, 0), base, rows, at(s.conv_stage, stage_base + (3 + rows) * state.kv_width * 2));
    e.barrier();
    switch (w.attn.k_conv) {
        .static => |kw| switch (w.attn.v_conv) {
            .static => |vw| glue.convStaticKv(&m.glue, e, k_taps, r(kw), k_out, v_taps, r(vw), v_out, @intCast(rows), state.kv_width),
            .dynamic => |vd| {
                glue.convStatic(&m.glue, e, k_taps, r(kw), k_out, @intCast(rows), state.kv_width);
                glue.convDynamic(&m.glue, e, v_taps, v_in, r(vd.static_w), r(vd.projection), v_out, @intCast(rows), state.kv_width);
            },
        },
        .dynamic => |kd| switch (w.attn.v_conv) {
            .dynamic => |vd| glue.convDynamicKv(&m.glue, e, k_taps, k_in, r(kd.static_w), r(kd.projection), k_out, v_taps, v_in, r(vd.static_w), r(vd.projection), v_out, @intCast(rows), state.kv_width),
            .static => |vw| {
                glue.convDynamic(&m.glue, e, k_taps, k_in, r(kd.static_w), r(kd.projection), k_out, @intCast(rows), state.kv_width);
                glue.convStatic(&m.glue, e, v_taps, r(vw), v_out, @intCast(rows), state.kv_width);
            },
        },
    }
}

pub fn gatedAttentionNorm(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, w: *const model_file.LayerWeights, lp: *const layer_plan.Layer, rows: usize, boundary: u32) !void {
    glue.attnPartialAr(&m.glue, e, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, 0), @intCast(rows), lp.mlp_sources, boundary);
    e.barrier();
    const c = w.controllers.?[3];
    const core = v.layer - 6;
    try gates(m, e, s, at(s.mlp_ar, 0), messageRow(s, core, 3, 0), c, at(s.mlp_gated, 0), rows);
    e.barrier();
    norm(m, e, at(s.mlp_gated, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
}

pub fn finalMlp(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, final_rows: usize, rows: usize) void {
    if (final_rows == rows) {
        glue.mlpPartialArNorm(&m.glue, e, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.output_query), r(m.weights.norm), at(s.p, 0), at(s.partial, 0), at(s.mlp_normed, 0), @intCast(rows), m.weight_plan.final_sources);
    } else {
        const last = rows - 1;
        runtime(m, e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, last * state.hidden, 0);
        glue.mlpPartialArNorm(&m.glue, e, row(s.partial, last, state.hidden * 4), row(s.mlp_conv, last, state.hidden * 2), at(s.blocks, last * state.block_slots * state.hidden * 2), at(s.block_inv_rms, last * state.block_slots * 4), r(m.weights.output_query), r(m.weights.norm), row(s.p, last, state.hidden * 2), row(s.partial, last, state.hidden * 4), at(s.mlp_normed, 0), 1, m.weight_plan.final_sources);
    }
}

pub fn run(m: *const Model, s: *state.Scratch, cache: *state.Cache, ids: []const u32, options: Options) !void {
    return runShared(m, s, &.{.{ .cache = cache, .rows = ids.len }}, ids, options);
}

/// Image rows ride one segment's chunk, fit their buffer, and replace only placeholder tokens.
fn checkImages(m: *const Model, ids: []const u32, segments: usize, options: Options) !void {
    if (options.images.len == 0) return;
    if (segments != 1 or options.ids != null) return error.Inkling2ImageRows;
    for (options.images) |im| {
        const end = @as(usize, im.row) + im.rows;
        if (im.rows == 0 or end > ids.len or im.off + @as(usize, im.rows) * state.hidden * 2 > im.buf.length()) return error.Inkling2ImageRows;
        for (ids[im.row..end]) |id| if (id != m.config.image_token) return error.Inkling2ImageRows;
    }
}

pub fn encodeFinal(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, segments: []const Segment, final: FinalPlan, options: Options, use_fused_conv: bool) void {
    const logits = encodeHead(m, e, s, segments, final, options, use_fused_conv);
    if (options.logits) sample.encodeForwardDraw(m, e, s, logits, options.draw, options.draws, m.config.text.unpadded_vocab);
}

/// `encodeFinal` up to its draw: prompt histories, the final tap, and the logits a forward asks for, each fenced.
pub fn encodeHead(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, segments: []const Segment, final: FinalPlan, options: Options, use_fused_conv: bool) Ref {
    if (!use_fused_conv) ops.commitPendingNullHistories(m, e, segments);
    e.barrier();
    if (options.taps) |to| captureTap(m, e, at(s.mlp_normed, 0), to, final.capture_rows, 3);
    const logits = if (options.all) at(s.logits_all, 0) else at(segments[0].cache.logits, 0);
    if (options.logits) {
        glue.logits(&m.glue, e, at(s.mlp_normed, final.logits_row * state.hidden * 2), r(m.weights.unembed), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);
        e.barrier();
    }
    return logits;
}

pub fn runShared(m: *const Model, s: *state.Scratch, segments: []const Segment, ids: []const u32, options: Options) !void {
    if (comptime @import("builtin").is_test and @hasDecl(mtl, "recordForward")) return mtl.recordForward(m, s, segments, ids, options, sample.encodeForwardDraw);
    const rows = ids.len;
    if (!options.logits and (options.all or options.draw != null or options.draws.len > 0)) return error.Inkling2SkippedLogits;
    if (rows == 0 or rows > s.rows or segments.len == 0 or segments.len > state.max_segments or (!options.all and segments.len != 1)) return error.Inkling2RowsExceeded;
    const final = try sample.validatedFinalPlan(finalPlan(rows, options.all, options.taps != null), options.meta != null and (segments.len != 1 or rows != 1 or segments[0].parents != null), options.draw, options.draws, options.all, segments.len);
    var seg_meta: [state.max_segments]SegMeta = undefined;
    var total: usize = 0;
    var base: usize = 0;
    for (segments, 0..) |seg, si| {
        try seg.cache.ensureUsable();
        if (seg.rows == 0 or seg.rows > state.max_rows or seg.cache.len + seg.rows > seg.cache.capacity) return error.Inkling2ContextFull;
        if (seg.rows > state.window_rows and seg.cache.pending != null) return error.Inkling2CacheTransaction;
        if (seg.cache.pending) |pending| if (pending != seg.rows) return error.Inkling2CacheTransaction;
        total += seg.rows;
        if (seg.parents) |ps| {
            if (ps.len != seg.rows or seg.rows > state.window_rows) return error.Inkling2RowsExceeded;
            var depths: [state.window_rows]u32 = undefined;
            try state.validateParents(ps, depths[0..seg.rows]);
            const is_tree = !state.isChain(ps);
            var max_depth: u32 = 0;
            for (0..seg.rows) |i| {
                const d = if (is_tree) depths[i] else @as(u32, @intCast(i));
                max_depth = @max(max_depth, d);
                s.pos.slice(i32, rows)[base + i] = @intCast(seg.cache.len + d);
                s.seg_of.slice(i32, rows)[base + i] = @intCast(si);
            }
            seg_meta[si] = .{ .is_tree = is_tree, .max_depth = max_depth };
            if (is_tree) {
                if (rows > state.batch_rows) return error.Inkling2RowsExceeded;
                state.buildConvSrc(ps, s.conv_src.slice(u32, rows * 4)[base * 4 ..][0 .. seg.rows * 4]);
                state.buildTreePaths(ps, depths[0..seg.rows], s.tree_paths.slice(u32, rows * state.window_rows)[base * state.window_rows ..][0 .. seg.rows * state.window_rows]);
            }
            s.segs.slice(ap.Seg, state.max_segments)[si] = .{ .row0 = 0, .n = @intCast(seg.rows), .p0 = @intCast(seg.cache.len), .off = 0 };
        } else {
            seg_meta[si] = .{ .is_tree = false, .max_depth = @intCast(seg.rows - 1) };
            if (options.meta == null) for (0..seg.rows) |i| {
                s.pos.slice(i32, rows)[base + i] = @intCast(seg.cache.len + i);
                s.seg_of.slice(i32, rows)[base + i] = @intCast(si);
            };
            if (options.meta == null) s.segs.slice(ap.Seg, state.max_segments)[si] = .{ .row0 = 0, .n = @intCast(seg.rows), .p0 = @intCast(seg.cache.len), .off = 0 };
        }
        base += seg.rows;
    }
    if (total != rows) return error.Inkling2Segments;
    if (options.ids == null) {
        for (ids) |id| if (id >= m.config.text.vocab) return error.Inkling2Token;
        @memcpy(s.ids.slice(u32, rows), ids);
    }
    try checkImages(m, ids, segments.len, options);
    const use_fused_conv = conv.fusedConv(segments, seg_meta[0..segments.len]);
    if (use_fused_conv) conv.prepareConvTables(m, s, segments);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const trace = if (options.flight == null) options.profile else null;
    const visits = m.weight_plan.visits[0..m.weight_plan.n_visits];
    if (trace) |p| p.visit_count = visits.len;
    var committed: commit.Set(mtl) = .{};
    errdefer committed.abort();
    var cb = m.queue.commandBuffer();
    var e: mtl.ComputeEncoder = if (trace == null) cb.compute(.concurrent) else undefined;
    var scope = prof.begin(trace, e, .embedding, 0);
    errdefer scope.cancel();
    e = scope.encoder;
    if (use_fused_conv) conv.declareConvResources(e, s, segments);
    glue.embedNorm(&m.glue, e, options.ids orelse at(s.ids, 0), r(m.weights.embed), r(m.weights.embed_norm), at(s.p, 0), @intCast(rows));
    e.barrier();
    if (options.images.len > 0) {
        for (options.images) |im| copyBf16(m, e, at(im.buf, im.off), at(s.p, im.row * state.hidden * 2), im.rows * state.hidden);
        e.barrier();
    }
    for (visits, 0..) |*v, vi| {
        const prev_fused = vi > 0 and canPreFuse(v);
        const prev_fused_norm = vi > 0 and canPreFuseNorm(&m.weight_plan, v);
        const next_v: ?*const layer_plan.Visit = if (vi + 1 < visits.len) &visits[vi + 1] else null;
        try visit_impl.transition(m, s, segments, use_fused_conv, trace, &scope, &e, .attention, vi);
        try visit_impl.visit(m, &e, s, v, prev_fused, prev_fused_norm, next_v, final.work_rows, segments, seg_meta[0..segments.len], rows, options.taps, options.meta, options.decode, trace, &scope, vi);
        if (trace == null and commit.pieceBoundary(vi, visits.len, m.commit_visits)) {
            try commit.submit(mtl, &committed, &cb, &e, m.queue, true);
            if (use_fused_conv) conv.declareConvResources(e, s, segments);
        }
    }
    try visit_impl.transition(m, s, segments, use_fused_conv, trace, &scope, &e, .head, 0);
    const logits = encodeHead(m, e, s, segments, final, options, use_fused_conv);
    if (options.logits) {
        try visit_impl.transition(m, s, segments, use_fused_conv, trace, &scope, &e, .sampling, 0);
        sample.encodeForwardDraw(m, e, s, logits, options.draw, options.draws, m.config.text.unpadded_vocab);
    }
    if (trace == null) {
        try commit.submit(mtl, &committed, &cb, &e, m.queue, false);
    } else try scope.end();
    if (options.flight) |flight| {
        committed.moveTo(flight);
        return;
    }
    if (trace != null) return;
    if (committed.wait()) |msg| {
        std.log.err("inkling2_loop forward: {s}", .{msg});
        return error.GpuFailed;
    }
}

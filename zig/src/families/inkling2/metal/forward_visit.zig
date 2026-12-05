//! One Inkling 2 Mini visit, with optional command-buffer scopes around its GPU stages.
const std = @import("std");
const mtl = @import("metal");
const layer_plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const conv = @import("forward_conv.zig");
const state = @import("state.zig");
const f = @import("forward.zig");
const attention_dense = @import("forward_attention_dense.zig");
const projection = @import("forward_projection.zig");
const prof = @import("profile.zig");
const Model = @import("model.zig").Model;
const Segment = f.Segment;
const SegMeta = f.SegMeta;
const Ref = f.Ref;
const r = f.r;
const at = f.at;
const row = f.row;
const a = f.a;
const arRow = f.arRow;
const messageRow = f.messageRow;
const gates = f.gates;
const runtime = f.runtime;
const copyBf16 = f.copyBf16;
const captureTap = f.captureTap;
const widen = f.widen;
const norm = f.norm;
const project = f.project;
const bankAndReset = f.bankAndReset;
const prepareAttentionInputs = f.prepareAttentionInputs;
const postConv = f.postConv;
const convInputsForAttention = f.convInputsForAttention;
const routedExperts = f.routedExperts;
const fusedConv = f.fusedConv;
const canPreFuse = f.canPreFuse;
const canPreFuseNorm = f.canPreFuseNorm;
const loop = @import("loop.zig");
pub fn transition(m: *const Model, s: *state.Scratch, segments: []const Segment, fused: bool, trace: ?*prof.Profiler, scope: *prof.Profiler.Scope, e: *mtl.ComputeEncoder, stage: prof.Stage, visit_index: usize) !void {
    _ = m;
    try prof.transition(trace, scope, e, stage, visit_index);
    if (trace != null and fused) conv.declareConvResources(e.*, s, segments);
}

fn attendSegments(m: *const Model, e: *mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const Segment, seg_meta: []const SegMeta, meta_override: ?attention.RowMeta, decode: bool, trace: ?*prof.Profiler, scope: *prof.Profiler.Scope, visit_index: usize) !void {
    const original = switch (m.weight_plan.at(v.layer).precision) {
        .nvfp4, .mxfp8 => true,
        else => false,
    };
    const fused = fusedConv(segments, seg_meta);
    if (fused) {
        try transition(m, s, segments, fused, trace, scope, e, .conv, visit_index);
        conv.fusedAttention(m, e.*, s, v, segments);
        try transition(m, s, segments, fused, trace, scope, e, .attention, visit_index);
    }
    const prep = ap.Prep{ .qk_clip = m.config.text.qk_clip, .rel_clip = m.config.text.rel_clip, .floor = @floatFromInt(m.config.text.log_floor), .alpha = m.config.text.log_alpha, .eps = m.config.text.eps };
    const proj_ref = a(r(m.weights.layers[v.layer].attn.rel_projection));
    const scale_refs = [2]attention.Ref{ a(r(m.weights.layers[v.layer].attn.q_scale)), a(r(m.weights.layers[v.layer].attn.rel_scale)) };
    var specs: [state.max_segments]ap.BatchedSegSpec = undefined;
    for (segments, seg_meta, 0..) |seg, sm, si| {
        const layer0 = seg.cache.attentionLayer(&m.weight_plan, v.cache_slot, seg.rows);
        const layer = ap.Layer{ .window = layer0.window, .ring = @intCast(seg.cache.ring(v.cache_slot)), .chunk = layer0.chunk, .tau = layer0.tau };
        const last_pos: u32 = @intCast(seg.cache.len + (if (sm.is_tree) sm.max_depth else seg.rows - 1));
        specs[si] = .{ .rows = @intCast(seg.rows), .last_pos = last_pos, .layer = layer, .is_tree = sm.is_tree };
    }
    if (ap.planBatched(specs[0..segments.len], 24, 8, state.max_attention_stride, 0)) |batch| {
        var caches: [state.max_segments]attention.BatchedCache = undefined;
        var base: usize = 0;
        if (!fused) try transition(m, s, segments, fused, trace, scope, e, .conv, visit_index);
        for (segments, seg_meta, 0..) |seg, sm, si| {
            if (!fused) convInputsForAttention(m, e.*, s, seg.cache, v, base, seg.rows, sm.is_tree);
            caches[si] = .{
                .k = a(seg.cache.keys(v.cache_slot)),
                .v = a(seg.cache.values(v.cache_slot)),
                .row0 = @intCast(base),
                .n = @intCast(seg.rows),
                .p0 = @intCast(seg.cache.len),
                .ring = specs[si].layer.ring,
            };
            base += seg.rows;
        }
        try transition(m, s, segments, fused, trace, scope, e, .attention, visit_index);
        const rr = ap.Rows{ .rows = batch.total_rows, .heads = 24, .kv_heads = 8, .last_pos = 0, .streams = @intCast(segments.len) };
        const raw_refs = [4]attention.Ref{ a(at(s.q_raw, 0)), a(at(s.k_conv, 0)), a(at(s.v_conv, 0)), a(at(s.rel_raw, 0)) };
        try attention.prepBatched(&m.attention, e.*, rr, batch.tau, prep, a(at(s.pos, 0)), a(at(s.seg_of, 0)), caches[0..segments.len], raw_refs, scale_refs, a(at(s.q_prep, 0)), a(at(s.rel_prep, 0)));
        e.barrier();
        try attention.attendBatched(&m.attention, e.*, batch, 24, 8, a(at(s.pos, 0)), a(at(s.seg_of, 0)), caches[0..segments.len], a(at(s.q_prep, 0)), a(at(s.rel_prep, 0)), proj_ref, a(at(s.part_o, 0)), a(at(s.part_ml, 0)), a(at(s.sink, 0)), a(at(s.gate, 0)), a(at(s.att, 0)));
        return;
    }
    var base: usize = 0;
    for (segments, seg_meta, 0..) |seg, sm, si| {
        const rows = seg.rows;
        const cache = seg.cache;
        const layer = specs[si].layer;
        const start = cache.len;
        const last_pos = specs[si].last_pos;
        const rr = ap.Rows{ .rows = @intCast(rows), .heads = 24, .kv_heads = 8, .last_pos = last_pos, .streams = 1 };
        const meta = meta_override orelse attention.RowMeta{
            .pos = a(at(s.pos, base * 4)),
            .seg_of = a(at(s.seg_of, base * 4)),
            .segs = a(at(s.segs, 0)),
            .prompt_segs = a(at(s.segs, si * @sizeOf(ap.Seg))),
        };
        const kv = attention.Cache{ .k = a(cache.keys(v.cache_slot)), .v = a(cache.values(v.cache_slot)) };
        if (!fused) {
            try transition(m, s, segments, fused, trace, scope, e, .conv, visit_index);
            convInputsForAttention(m, e.*, s, cache, v, base, rows, sm.is_tree);
        }
        try transition(m, s, segments, fused, trace, scope, e, .attention, visit_index);
        const rel_ref = a(at(s.rel_prep, base * state.rel_width * 2));
        const q_ref = a(at(s.q_prep, base * state.query_width * 2));
        const po_ref = a(at(s.part_o, base * 24 * state.max_attention_stride * ap.head_dim * 4));
        const pml_ref = a(at(s.part_ml, base * 24 * state.max_attention_stride * 8));
        const sink_ref = a(at(s.sink, base * 24 * 2));
        const gate_ref = a(at(s.gate, base * state.query_width * 2));
        const att_ref = a(at(s.att, base * state.query_width * 2));
        const raw_refs = [4]attention.Ref{ a(at(s.q_raw, base * state.query_width * 2)), a(at(s.k_conv, base * state.kv_width * 2)), a(at(s.v_conv, base * state.kv_width * 2)), a(at(s.rel_raw, base * state.rel_width * 2)) };
        if (sm.is_tree) {
            attention.prepTree(&m.attention, e.*, rr, layer, prep, meta, raw_refs, scale_refs, q_ref, rel_ref, kv);
            try attention.attendTree(&m.attention, e.*, rr, layer, state.max_attention_stride, @intCast(start), meta, a(at(s.tree_paths, base * state.window_rows * 4)), a(at(s.tree_tail_o, base * 2 * 24 * ap.head_dim * 4)), a(at(s.tree_tail_ml, base * 24 * 16)), q_ref, kv, rel_ref, proj_ref, po_ref, pml_ref, sink_ref, gate_ref, att_ref);
        } else {
            const stride = ap.slotsFor(layer, @as(usize, last_pos) + 1);
            if (stride > state.max_attention_stride) return error.Inkling2Partials;
            attention.prep(&m.attention, e.*, rr, layer, prep, meta, raw_refs, scale_refs, q_ref, rel_ref, kv);
            const depth = attention.attendDepth(&m.attention, e.*, .{ .decode = decode, .pending_rows = cache.pending, .original = original, .segments = segments.len }, rr, layer, stride, s.depthStride(cache.capacity), meta, q_ref, kv, rel_ref, proj_ref, po_ref, pml_ref, sink_ref, gate_ref, att_ref);
            if (!depth) try attention.attendReusable(&m.attention, e.*, rr, layer, stride, 0, meta, q_ref, kv, rel_ref, proj_ref, po_ref, pml_ref, sink_ref, gate_ref, att_ref, m.relbias_min, segments.len, false, decode, a(at(s.rel_bias, 0)));
        }
        base += rows;
    }
}
pub fn visit(m: *const Model, e: *mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, prev_fused: bool, prev_fused_norm: bool, next_v: ?*const layer_plan.Visit, final_rows: usize, segments: []const Segment, seg_meta: []const SegMeta, rows: usize, taps: ?state.Ref, meta_override: ?attention.RowMeta, decode: bool, trace: ?*prof.Profiler, scope: *prof.Profiler.Scope, visit_index: usize) !void {
    const lp = m.weight_plan.at(v.layer);
    const fused = fusedConv(segments, seg_meta);
    const gated = v.hasMessages();
    if (taps) |to| {
        const channel: ?usize = switch (v.cache_slot) {
            5 => 0,
            23 => 1,
            41 => 2,
            else => null,
        };
        if (channel) |ch| captureTap(m, e.*, at(s.p, 0), to, rows, ch);
    }
    if (v.pass > 1 and v.layer == 6) bankAndReset(m, e.*, s, rows);
    const w = &m.weights.layers[v.layer];
    if (v.layer != 0 and !prev_fused) widen(m, e.*, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
    try prepareAttentionInputs(m, e.*, s, v, rows, prev_fused, prev_fused_norm);
    const knorm = if (gated or lp.kind == .global) at(s.k_norm, 0) else at(s.q_norm, 0);
    const vnorm = if (gated or lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    const q_input = at(s.q_norm, 0);
    if (!projection.encodeMissingVisitProjections(mtl.ComputeEncoder, m, e.*, .{
        .{ .weight = w.attn.wq, .input = q_input, .out = at(s.q_raw, 0) },  .{ .weight = w.attn.wk, .input = knorm, .out = at(s.k_raw, 0) },
        .{ .weight = w.attn.wv, .input = vnorm, .out = at(s.v_raw, 0) },    .{ .weight = w.attn.wr, .input = q_input, .out = at(s.rel_raw, 0) },
        .{ .weight = w.attn.sink, .input = q_input, .out = at(s.sink, 0) }, .{ .weight = w.attn.gate, .input = q_input, .out = at(s.gate, 0) },
    }, rows)) attention_dense.project(m, e.*, w, s, knorm, vnorm, rows, project);
    try attendSegments(m, e, s, v, segments, seg_meta, meta_override, decode, trace, scope, visit_index);
    project(m, e.*, w.attn.wo, at(s.att, 0), at(s.attn_dense, 0), rows);
    try transition(m, s, segments, fused, trace, scope, e, .conv, visit_index);
    postConv(m, e.*, s, segments, seg_meta, v.cache_slot, 2, at(s.attn_dense, 0), w.attn_conv, at(s.attn_conv, 0));
    try transition(m, s, segments, fused, trace, scope, e, .mlp, visit_index);
    const boundary: u32 = if (lp.boundary) lp.blocks_in + 1 else 0;
    if (gated) {
        glue.attnPartialAr(&m.glue, e.*, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, 0), @intCast(rows), lp.mlp_sources, boundary);
        const c = w.controllers.?[3];
        const core = v.layer - 6;
        try gates(m, e.*, s, at(s.mlp_ar, 0), messageRow(s, core, 3, 0), c, at(s.mlp_gated, 0), rows);
        norm(m, e.*, at(s.mlp_gated, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
    } else glue.attnPartialArNorm(&m.glue, e.*, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), r(w.mlp_norm), at(s.mlp_normed, 0), @intCast(rows), lp.mlp_sources, boundary);
    try transition(m, s, segments, fused, trace, scope, e, .router, visit_index);
    if (loop.plan.splitRows(rows))
        glue.routerSplit(&m.glue, e.*, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_scores, 0), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows))
    else
        glue.router(&m.glue, e.*, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
    try transition(m, s, segments, fused, trace, scope, e, .mlp, visit_index);
    try routedExperts(m, e.*, s, v.layer, rows);
    try transition(m, s, segments, fused, trace, scope, e, .conv, visit_index);
    postConv(m, e.*, s, segments, seg_meta, v.cache_slot, 3, at(s.mlp_out, 0), w.mlp_conv, at(s.mlp_conv, 0));
    // steered visits swap only the kernel variant; unsteered paths stay exact
    const d = steerDir(m, v);
    if (next_v) |nv| {
        try transition(m, s, segments, fused, trace, scope, e, .mlp, visit_index);
        if (canPreFuseNorm(&m.weight_plan, nv)) {
            const lp_next = m.weight_plan.at(nv.layer);
            const q_w = r(m.weights.attn_queries[nv.layer - 1]);
            const qn_w = r(m.weights.layers[nv.layer].attn.q_norm);
            if (d) |dv| {
                m.steer.?.partialArNorm(e.*, dv, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), q_w, qn_w, at(s.p, 0), at(s.partial, 0), at(s.q_norm, 0), @intCast(rows), lp_next.attn_sources);
            } else glue.mlpPartialArNorm(&m.glue, e.*, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), q_w, qn_w, at(s.p, 0), at(s.partial, 0), at(s.q_norm, 0), @intCast(rows), lp_next.attn_sources);
        } else if (canPreFuse(nv)) {
            const lp_next = m.weight_plan.at(nv.layer);
            const qs = r(m.weights.attn_queries[nv.layer - 1]);
            if (d) |dv| {
                m.steer.?.partialAr(e.*, dv, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), qs, at(s.p, 0), at(s.partial, 0), at(s.ar, 0), @intCast(rows), lp_next.attn_sources, lp_next.attn_queries);
            } else glue.mlpPartialAr(&m.glue, e.*, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), qs, at(s.p, 0), at(s.partial, 0), at(s.ar, 0), @intCast(rows), lp_next.attn_sources, lp_next.attn_queries);
        } else {
            mlpPartial(m, e.*, s, d, 0, rows);
        }
        if (v.cache_slot == 5) copyBf16(m, e.*, at(s.p, 0), at(s.prelude, 0), rows * state.hidden);
    } else if (final_rows == rows) {
        try transition(m, s, segments, fused, trace, scope, e, .norm, visit_index);
        if (d) |dv| {
            m.steer.?.partialArNorm(e.*, dv, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.output_query), r(m.weights.norm), at(s.p, 0), at(s.partial, 0), at(s.mlp_normed, 0), @intCast(rows), m.weight_plan.final_sources);
        } else glue.mlpPartialArNorm(&m.glue, e.*, at(s.partial, 0), at(s.mlp_conv, 0), at(s.blocks, 0), at(s.block_inv_rms, 0), r(m.weights.output_query), r(m.weights.norm), at(s.p, 0), at(s.partial, 0), at(s.mlp_normed, 0), @intCast(rows), m.weight_plan.final_sources);
    } else {
        const last = rows - 1;
        try transition(m, s, segments, fused, trace, scope, e, .mlp, visit_index);
        mlpPartial(m, e.*, s, d, 0, last);
        try transition(m, s, segments, fused, trace, scope, e, .norm, visit_index);
        const lt = row(s.partial, last, state.hidden * 4);
        const lx = row(s.mlp_conv, last, state.hidden * 2);
        const lb = at(s.blocks, last * state.block_slots * state.hidden * 2);
        const li = at(s.block_inv_rms, last * state.block_slots * 4);
        const lpo = row(s.p, last, state.hidden * 2);
        if (d) |dv| {
            m.steer.?.partialArNorm(e.*, dv, lt, lx, lb, li, r(m.weights.output_query), r(m.weights.norm), lpo, lt, at(s.mlp_normed, 0), 1, m.weight_plan.final_sources);
        } else glue.mlpPartialArNorm(&m.glue, e.*, lt, lx, lb, li, r(m.weights.output_query), r(m.weights.norm), lpo, lt, at(s.mlp_normed, 0), 1, m.weight_plan.final_sources);
    }
}

/// p for rows first..first+n: main's mlp_partial, or the steered one when the visit has a direction.
fn mlpPartial(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, d: ?Ref, first: usize, n: usize) void {
    if (n == 0) return;
    if (d) |dv| {
        m.steer.?.partial(e, dv, row(s.partial, first, state.hidden * 4), row(s.mlp_conv, first, state.hidden * 2), row(s.p, first, state.hidden * 2), n * state.hidden);
    } else runtime(m, e, .mlp_partial, &.{ row(s.partial, first, state.hidden * 4), row(s.mlp_conv, first, state.hidden * 2), row(s.p, first, state.hidden * 2) }, n * state.hidden, 0);
}

/// The direction --glp adds to this visit's output; null when none is in force or the vector skips the visit.
fn steerDir(m: *const Model, v: *const layer_plan.Visit) ?Ref {
    const plan = m.steer orelse return null;
    return plan.dir(v.cache_slot);
}

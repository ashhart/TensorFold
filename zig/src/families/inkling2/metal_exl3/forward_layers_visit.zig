//! Layer visit, tail visit and mixed-pass visit orchestration for Inkling 2 Metal EXL3.
const std = @import("std");
const layer_plan = @import("../plan.zig");
const forward_attend = @import("forward_attend.zig");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const loop = @import("loop.zig");
const dense_fuse = @import("dense_fuse.zig");
const dense_units = @import("dense_units.zig");
const mv = @import("../../../core/metal_mv.zig");
const mv_mma = @import("../../../core/metal_mv_mma.zig");
const state = @import("state.zig");
const conv = @import("forward_conv.zig");
const model_file = @import("model.zig");
const prefill_one_tg = @import("prefill_one_tg.zig");
const prefill_conv_res_fuse = @import("prefill_conv_res_fuse.zig");
const pfc = @import("prefill_conv_fast.zig");
const decode_loop_w8 = @import("decode_loop_w8.zig");
const decode_aux_w9 = @import("decode_aux_w9.zig");
const decode_tree_conv_w10 = @import("decode_tree_conv_w10.zig");
const decode_gnr_w10 = @import("decode_gnr_w10.zig");
const decode_prep_w10 = @import("decode_prep_w10.zig");
const Model = model_file.Model;
pub const Ref = state.Ref;
pub const Segment = conv.Segment;
pub const Meta = conv.Meta;
pub const declareConvResources = conv.declareConvResources;
pub const prepareConvTables = conv.prepareConvTables;
pub const commitHistories = conv.commitHistories;
pub const hasTree = conv.hasTree;
pub const populateTreeSegs = conv.populateTreeSegs;
pub const commitTreeHistories = conv.commitTreeHistories;
pub const commitTreeKv = conv.commitTreeKv;
const RArgs = extern struct { count: u32, boundary: u32 = 0 };
const NormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 };
const base = @import("forward_layers.zig");
const routed_mod = @import("forward_layers_routed.zig");
const df = base.df;
const r = base.r;
const at = base.at;
const row = base.row;
const x = base.x;
const xv = base.xv;
const l = base.l;
const arRow = base.arRow;
const messageRow = base.messageRow;
const runtime = base.runtime;
const copyBf16 = base.copyBf16;
const captureTap = base.captureTap;
const widen = base.widen;
const norm = base.norm;
const dense = base.dense;
const arMix = base.arMix;
const residual = base.residual;
const bankAndReset = base.bankAndReset;
const prepareAttentionInputs = base.prepareAttentionInputs;
const outProjWithDeq = base.outProjWithDeq;
const attnOutAndPartialWithDeq = base.attnOutAndPartialWithDeq;
const projections = base.projections;
const projectionsWithDeq = base.projectionsWithDeq;
const lw8Ref = base.lw8Ref;
const gnrRot = base.gnrRot;
const routedExperts = routed_mod.routedExperts;
const routedExpertsWithPost = routed_mod.routedExpertsWithPost;
const routedHalf = routed_mod.routedHalf;

pub const stage_prof = @import("stage_prof.zig");
pub const Stage = stage_prof.Stage;
const Stages = base.Stages;

/// A visit's launches in dependency order; a barrier follows every step a later launch reads.
pub fn visit(m: *const Model, st: *Stages, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const Segment, rows: usize, taps: ?state.Ref, tap_from: usize, meta: ?Ref) !void {
    var e = st.enc();
    const lp = m.weight_plan.at(v.layer);
    const gated = v.hasMessages();
    if (taps) |to| {
        const channel: ?usize = for (m.tap_cache_slots, 0..) |slot, ch| {
            if (v.cache_slot == slot) break ch;
        } else null;
        if (channel) |ch| captureTap(m, e, at(s.p, tap_from * state.hidden * 2), to, rows - tap_from, ch);
    }
    if (v.pass > 1 and v.layer == 6) try bankAndReset(m, e, s, rows);
    const w = &m.weights.layers[v.layer];
    const deq_proj5_done = prepareAttentionInputs(m, e, s, v, rows);
    e = try st.boundary(.prep);
    const knorm = if (gated or lp.kind == .global) at(s.k_norm, 0) else at(s.q_norm, 0);
    const vnorm = if (gated or lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    try projectionsWithDeq(m, e, s, w, knorm, vnorm, rows, deq_proj5_done);
    e.barrier();
    e = try st.boundary(.proj);
    if (st.split and (segments.len > 1 or rows <= state.window_rows)) conv.declareConvResources(e, s, segments);
    const deq_wo_done = try forward_attend.attendSegments(m, e, s, v, segments, meta);
    e = try st.boundary(.attend);
    const wide_conv_res = m.conv_res_fuse != null and segments.len == 1 and rows > state.window_rows and segments[0].cache.pending == null and (gated or m.fuse_ungated_norm);
    const fused_partial_ar_norm = if (wide_conv_res) blk: {
        outProjWithDeq(m, e, v.layer, at(s.att, 0), at(s.attn_dense, 0), rows, deq_wo_done);
        e.barrier();
        break :blk false;
    } else attnOutAndPartialWithDeq(m, st, e, s, v, segments, meta, rows, !gated and m.fuse_ungated_norm, deq_wo_done);
    e = try st.boundary(.attn_out);
    var gnr_router_done = false;
    var gnr_rot_done = false;
    if (wide_conv_res and !gated) {
        const boundary: u32 = if (lp.boundary) lp.blocks_in + 1 else 0;
        const h2 = segments[0].cache.history(v.cache_slot, 2);
        prefill_conv_res_fuse.attnPartialArNorm(&m.conv_res_fuse.?, e, h2, at(s.attn_dense, 0), r(w.attn_conv), at(s.p, 0), at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), r(w.mlp_norm), at(s.mlp_normed, 0), @intCast(rows), @intCast(lp.mlp_sources), boundary);
        e.barrier();
        pfc.commitConvHist(&m.prefill_conv_fast.?, e, h2, at(s.attn_dense, 0), h2, at(s.attn_dense, 0), @intCast(rows), state.hidden, 1);
        if (st.split) e.barrier();
        e = try st.boundary(.residual);
    } else if (fused_partial_ar_norm) {
        const boundary: u32 = if (lp.boundary) lp.blocks_in + 1 else 0;
        glue.attnPartialArNorm(&m.glue, e, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), r(w.mlp_norm), at(s.mlp_normed, 0), @intCast(rows), @intCast(lp.mlp_sources), boundary);
        e.barrier();
        e = try st.boundary(.residual);
    } else if (!gated and m.decode_aux_w9 != null and rows <= decode_aux_w9.max_rows) {
        const rot = gnrRot(m, v.layer, rows);
        m.decode_aux_w9.?.encodeArNormRouter(
            e,
            at(s.blocks, 0),
            at(s.partial, 0),
            r(m.weights.mlp_queries[v.layer]),
            r(w.mlp_norm),
            r(w.router_weight),
            r(w.router_bias),
            at(s.mlp_normed, 0),
            at(s.route_ids, 0),
            at(s.route_weights, 0),
            rot,
            @intCast(lp.mlp_sources),
            @intCast(rows),
        );
        e.barrier();
        e = try st.boundary(.router);
        gnr_router_done = true;
        gnr_rot_done = rot != null;
    } else if (!gated and m.fuse_ungated_norm) {
        glue.arNormReg(&m.glue, e, at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), .{ r(w.mlp_norm), r(w.mlp_norm), r(w.mlp_norm) }, .{ at(s.mlp_normed, 0), at(s.mlp_normed, 0), at(s.mlp_normed, 0) }, @intCast(lp.mlp_sources), 1, @intCast(rows));
        e.barrier();
        e = try st.boundary(.residual);
    } else if (gated and !wide_conv_res and m.decode_gnr_w10 != null and rows <= decode_gnr_w10.max_rows) {
        const c = w.controllers.?[3];
        const core = v.layer - 6;
        const m_ref = messageRow(s, core, 3, 0);
        const m_stride: u32 = state.message_entries * state.hidden;
        m.decode_gnr_w10.?.encodeGatedMlpArGates(
            &m.loop,
            e,
            at(s.blocks, 0),
            at(s.partial, 0),
            r(m.weights.mlp_queries[v.layer]),
            m_ref,
            at(s.mlp_ar, 0),
            @intCast(lp.mlp_sources),
            @intCast(rows),
            m_stride,
        );
        e.barrier();
        e = try st.boundary(.residual);
        const rot = gnrRot(m, v.layer, rows);
        m.decode_gnr_w10.?.encodeGatedLoopNormRouter(
            &m.loop,
            e,
            at(s.mlp_ar, 0),
            m_ref,
            r(c.down),
            r(c.forget),
            r(c.gain),
            at(s.mlp_gated, 0),
            r(w.mlp_norm),
            r(w.router_weight),
            r(w.router_bias),
            at(s.mlp_normed, 0),
            at(s.route_scores, 0),
            at(s.route_ids, 0),
            at(s.route_weights, 0),
            rot,
            @intCast(rows),
            m_stride,
        );
        e.barrier();
        _ = try st.boundary(.gate_norm);
        gnr_router_done = true;
        gnr_rot_done = rot != null;
    } else {
        if (wide_conv_res) {
            const boundary: u32 = if (lp.boundary) lp.blocks_in + 1 else 0;
            const h2 = segments[0].cache.history(v.cache_slot, 2);
            prefill_conv_res_fuse.attnPartialAr(&m.conv_res_fuse.?, e, h2, at(s.attn_dense, 0), r(w.attn_conv), at(s.p, 0), at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, 0), @intCast(rows), @intCast(lp.mlp_sources), boundary);
            e.barrier();
            pfc.commitConvHist(&m.prefill_conv_fast.?, e, h2, at(s.attn_dense, 0), h2, at(s.attn_dense, 0), @intCast(rows), state.hidden, 1);
            if (st.split) e.barrier();
        } else {
            residual(m, e, s, m.weights.mlp_queries[v.layer], lp.mlp_sources, rows);
            e.barrier();
        }
        e = try st.boundary(.residual);
        if (gated) {
            const c = w.controllers.?[3];
            const core = v.layer - 6;
            const role0: [1]loop.Gate = .{.{ .h = l(at(s.mlp_ar, 0)), .m = l(messageRow(s, core, 3, 0)), .down = l(r(c.down)), .forget = l(r(c.forget)), .gain = l(r(c.gain)), .out = l(at(s.mlp_gated, 0)) }};
            if (m.decode_loop_w8 != null and rows <= decode_loop_w8.max_rows) {
                const g = role0[0];
                const items = [1]decode_loop_w8.RoleItem{.{ .h = .{ .buf = g.h.buf, .off = g.h.off }, .m = .{ .buf = g.m.buf, .off = g.m.off }, .down = .{ .buf = g.down.buf, .off = g.down.off }, .forget = .{ .buf = g.forget.buf, .off = g.forget.off }, .gain = .{ .buf = g.gain.buf, .off = g.gain.off }, .gated = .{ .buf = g.out.buf, .off = g.out.off }, .norm_w = lw8Ref(r(w.mlp_norm)), .out = lw8Ref(at(s.mlp_normed, 0)) }};
                m.decode_loop_w8.?.encodeLoopRoles(&m.loop, e, &items, @intCast(rows), state.message_entries * state.hidden);
            } else {
                if (loop.useOtf(&m.loop, @intCast(rows))) {
                    loop.gatesEachOtf(&m.loop, e, &role0, l(at(s.bank0, 0)), l(at(s.bank1, 0)), l(at(s.messages, 0)), @intCast(core * 4 + 3), @intCast(rows));
                } else {
                    loop.gatesEach(&m.loop, e, &role0, @intCast(rows), state.message_entries * state.hidden);
                }
                e.barrier();
                if (m.one_tg) |*ot| if (rows > state.batch_rows) {
                    const mg = at(s.mlp_gated, 0);
                    const mnw = r(w.mlp_norm);
                    const mo = at(s.mlp_normed, 0);
                    prefill_one_tg.normF32(ot, e, .{ mg, mg, mg }, .{ mnw, mnw, mnw }, .{ mo, mo, mo }, 1, @intCast(rows));
                } else norm(m, e, at(s.mlp_gated, 0), w.mlp_norm, at(s.mlp_normed, 0), rows) else norm(m, e, at(s.mlp_gated, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
            }
        } else if (m.one_tg != null and rows > state.batch_rows) {
            const ma = at(s.mlp_ar, 0);
            const mnw = r(w.mlp_norm);
            const mo = at(s.mlp_normed, 0);
            prefill_one_tg.normF32(&m.one_tg.?, e, .{ ma, ma, ma }, .{ mnw, mnw, mnw }, .{ mo, mo, mo }, 1, @intCast(rows));
        } else norm(m, e, at(s.mlp_ar, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
        e.barrier();
        _ = try st.boundary(.gate_norm);
    }
    try routedHalf(m, st, s, v, segments, meta, rows, gnr_router_done, gnr_rot_done);
    e = st.enc();
    if (v.cache_slot == 5) copyBf16(m, e, at(s.p, 0), at(s.prelude, 0), rows * state.hidden);
    _ = try st.boundary(.mlp_out);
}

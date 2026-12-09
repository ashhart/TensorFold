//! Routed MoE expert and post-attention/MLP dispatch helpers for Inkling 2 Metal EXL3.
const std = @import("std");
const layer_plan = @import("../plan.zig");
const forward_attend = @import("forward_attend.zig");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const exl3x = @import("experts_exl3.zig");
const exl3_enc = @import("experts_exl3_encode.zig");
const prefill_slc_mod = @import("experts_exl3_prefill_slc.zig");
const loop = @import("loop.zig");
const dense_fuse = @import("dense_fuse.zig");
const dense_units = @import("dense_units.zig");
const mv = @import("../../../core/metal_mv.zig");
const mv_mma = @import("../../../core/metal_mv_mma.zig");
const state = @import("state.zig");
const conv = @import("forward_conv.zig");
const model_file = @import("model.zig");
const prefill_one_tg = @import("prefill_one_tg.zig");
const router_prefill = @import("router_prefill.zig");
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
const Stages = base.Stages;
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
const lw8Ref = base.lw8Ref;
const gnrRot = base.gnrRot;

/// The combine's output is written by the last launch: the caller's barrier follows.
pub fn routedExperts(m: *const Model, st: *Stages, s: *state.Scratch, layer: usize, rows: usize, row0: usize, pregrouped: ?exl3x.Groups) !void {
    var e = st.enc();
    const take_units = if (m.exl3) |*xs| xs.wantsUnits(@intCast(rows)) else false;
    if (!take_units) st.nounits += 1;
    if (m.exl3) |*xs| {
        st.pairs += @as(u64, rows) * xs.topk;
        const comb_ov: ?exl3x.CombineOverride = if (m.decode_aux_w9) |*aw9| if (rows <= decode_aux_w9.max_rows) blk: {
            const o = aw9.combineFor(@intCast(rows));
            break :blk .{ .pipeline = o.pipeline, .threads = o.threads };
        } else null else null;
        var groups: ?exl3x.Groups = pregrouped;
        var slc_planned = false;
        if (take_units and groups == null) {
            const g = xs.groups() orelse return error.ExpertDispatch;
            const pairs = std.math.mul(u32, @intCast(rows), xs.topk) catch return error.ExpertDispatch;
            if (groups == null and xs.hasGroupCompactW7(@intCast(rows), pairs)) {
                const r_ids = xv(at(s.route_ids, row0 * xs.topk * 4));
                xs.encodeGroupCompactW7(e, r_ids, g, pairs);
                e.barrier();
                e = try st.boundary(.x_group);
                groups = .{ .counts = g.counts, .members = g.members, .cap = g.cap, .compacted = true };
            }
            if (groups == null and xs.hasGroupPar(@intCast(rows), pairs)) {
                const r_ids = xv(at(s.route_ids, row0 * xs.topk * 4));
                const rows_u32: u32 = @intCast(rows);
                const u = &xs.units.?;
                if (xs.usesPrefill2d(rows_u32) and u.sorted_io != null) {
                    const plan_hook: ?exl3x.prefill_2d_mod.SortedIo.SlcPlan = if (u.prefill_slc) |*slc| blk: {
                        if (!xs.hoists(layer, rows_u32) or !xs.rot_row or comb_ov != null) break :blk null;
                        if (!prefill_slc_mod.canRun(xs.hidden, xs.inter, xs.experts, xs.topk, rows_u32, xs.planes[3] - xs.planes[0])) break :blk null;
                        slc_planned = true;
                        break :blk .{
                            .pipeline = slc.plan,
                            .meta = slc.meta,
                            .args = prefill_slc_mod.planArgsWords(xs.experts, xs.inter, xs.hidden, rows_u32),
                        };
                    } else null;
                    u.sorted_io.?.encodeGroupSortedCompactSlc(
                        e,
                        .{ .buf = r_ids.buffer, .off = r_ids.offset },
                        .{ .buf = g.counts.buffer, .off = g.counts.offset },
                        .{ .buf = g.members.buffer, .off = g.members.offset },
                        u.meta_2d.?,
                        pairs,
                        xs.experts,
                        g.cap,
                        xs.inter / exl3x.prefill_2d_mod.gu_tile_width,
                        xs.hidden / exl3x.prefill_2d_mod.down_tile_width,
                        exl3x.prefill_2d_mod.tile_shift,
                        plan_hook,
                    );
                } else {
                    xs.encodeGroupPar(e, r_ids, g, pairs, rows_u32);
                }
                e.barrier();
                e = try st.boundary(.x_group);
                groups = .{ .counts = g.counts, .members = g.members, .cap = g.cap, .compacted = true, .w3_compacted = true, .sorted_compacted = xs.usesPrefill2d(rows_u32) };
            }
            if (groups == null) {
                try experts.groupPairs(&m.experts, e, x(at(s.route_ids, row0 * xs.topk * 4)), .{ .buf = g.counts.buffer, .off = g.counts.offset }, .{ .buf = g.members.buffer, .off = g.members.offset }, g.cap, pairs, xs.experts);
                e.barrier();
                e = try st.boundary(.x_group);
                groups = g;
            }
        }
        try exl3_enc.encodeWithPlan(
            xs,
            st,
            @intCast(layer),
            xv(at(s.mlp_normed, row0 * state.hidden * 2)),
            xv(at(s.route_ids, row0 * xs.topk * 4)),
            xv(at(s.route_weights, row0 * xs.topk * 4)),
            xv(at(s.mlp_out, row0 * state.hidden * 2)),
            @intCast(rows),
            groups,
            comb_ov,
            slc_planned,
        );
        return;
    }
    std.debug.assert(row0 == 0);
    const w = &m.weights.layers[layer];
    const precision: experts.Format = switch (m.weight_plan.at(@intCast(layer)).precision) {
        .nvfp4 => .nvfp4,
        .mxfp8 => .mxfp8,
        .exl3, .tfq3, .tfq5, .tfq6 => unreachable, // an EXL3 layer always has the store; mixed packs are refused at load
    };
    const gu_call = experts.Call{ .rows = @intCast(rows), .k = state.hidden, .n = state.intermediate, .format = precision };
    const down_call = experts.Call{ .rows = @intCast(rows), .k = state.intermediate, .n = state.hidden, .format = precision };
    if (m.experts.units != null) {
        // On the tensor units a row's sums are the same at every width, so every chunk and window takes this path.
        try experts.group(&m.experts, e, x(at(s.route_ids, 0)), gu_call);
        e.barrier();
        if (precision == .nvfp4) {
            try experts.units(&m.experts, e, false, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), .{ .amax = x(r(w.gu.?.amax.?)), .denominator = x(r(w.gu.?.denominator.?)) }, x(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.units(&m.experts, e, true, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), .{ .amax = x(r(w.down.?.amax.?)), .denominator = x(r(w.down.?.denominator.?)) }, x(at(s.down, 0)), down_call);
        } else {
            try experts.units(&m.experts, e, false, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), null, x(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.units(&m.experts, e, true, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), null, x(at(s.down, 0)), down_call);
        }
        e.barrier();
        try experts.combine(&m.experts, e, x(at(s.down, 0)), x(at(s.route_ids, 0)), x(at(s.route_weights, 0)), x(at(s.mlp_out, 0)), down_call);
        return;
    }
    if (rows >= experts.grouped_rows) {
        try experts.group(&m.experts, e, x(at(s.route_ids, 0)), gu_call);
        e.barrier();
        if (precision == .nvfp4) {
            try experts.guGrouped(&m.experts, e, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), .{ .amax = x(r(w.gu.?.amax.?)), .denominator = x(r(w.gu.?.denominator.?)) }, x(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.downGrouped(&m.experts, e, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), .{ .amax = x(r(w.down.?.amax.?)), .denominator = x(r(w.down.?.denominator.?)) }, x(at(s.down, 0)), down_call);
            e.barrier();
        } else {
            try experts.guGrouped(&m.experts, e, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), null, x(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.downGrouped(&m.experts, e, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), null, x(at(s.down, 0)), down_call);
            e.barrier();
        }
        try experts.combine(&m.experts, e, x(at(s.down, 0)), x(at(s.route_ids, 0)), x(at(s.route_weights, 0)), x(at(s.mlp_out, 0)), down_call);
        return;
    }
    if (precision == .nvfp4) {
        try experts.gu(&m.experts, e, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), .{ .amax = x(r(w.gu.?.amax.?)), .denominator = x(r(w.gu.?.denominator.?)) }, x(at(s.route_ids, 0)), x(at(s.gu, 0)), gu_call);
        e.barrier();
    } else {
        try experts.gu(&m.experts, e, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), null, x(at(s.route_ids, 0)), x(at(s.gu, 0)), gu_call);
        e.barrier();
    }
    switch (precision) {
        .nvfp4 => try experts.nvfp4Down(&m.experts, e, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), x(r(w.down.?.amax.?)), x(r(w.down.?.denominator.?)), x(at(s.route_ids, 0)), x(at(s.down, 0)), down_call),
        .mxfp8 => try experts.mxfp8Down(&m.experts, e, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), x(at(s.route_ids, 0)), x(at(s.down, 0)), down_call),
    }
    e.barrier();
    try experts.combine(&m.experts, e, x(at(s.down, 0)), x(at(s.route_ids, 0)), x(at(s.route_weights, 0)), x(at(s.mlp_out, 0)), down_call);
}

/// A visit from the router on: routed experts, the MLP convolution and the new p. Ends with a barrier.
pub fn routedHalf(
    m: *const Model,
    st: *Stages,
    s: *state.Scratch,
    v: *const layer_plan.Visit,
    segments: []const Segment,
    meta: ?Ref,
    rows: usize,
    router_done: bool,
    rot_done: bool,
) !void {
    var e = st.enc();
    const w = &m.weights.layers[v.layer];
    if (!router_done) {
        if (m.router_prefill != null and rows >= 16) {
            router_prefill.routerFused(&m.router_prefill.?, e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
        } else if (m.one_tg != null and rows >= 16) {
            prefill_one_tg.routerScoresWide16(&m.one_tg.?, e, at(s.mlp_normed, 0), r(w.router_weight), at(s.route_scores, 0), @intCast(rows));
            e.barrier();
            glue.routerPick(&m.glue, e, at(s.route_scores, 0), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
        } else if (m.router_wide) {
            glue.routerWide(&m.glue, e, at(s.mlp_normed, 0), r(w.router_weight), at(s.route_scores, 0), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
        } else {
            glue.router(&m.glue, e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
        }
    }
    if (!rot_done) {
        if (m.exl3) |*xs| {
            if (m.router_prefill != null and rows >= 16) {
                if (xs.sharedRotRow(v.layer, @intCast(rows))) |sr| {
                    router_prefill.rotateInPair(&m.router_prefill.?, e, at(s.mlp_normed, 0), .{ .buf = sr.su_g.buffer, .off = sr.su_g.offset }, .{ .buf = sr.su_u.buffer, .off = sr.su_u.offset }, .{ .buf = sr.rot_g.buffer, .off = sr.rot_g.offset }, .{ .buf = sr.rot_u.buffer, .off = sr.rot_u.offset }, @intCast(rows), state.hidden, sr.signs);
                } else {
                    _ = try xs.encodeRotates(e, v.layer, xv(at(s.mlp_normed, 0)), @intCast(rows));
                }
            } else {
                _ = try xs.encodeRotates(e, v.layer, xv(at(s.mlp_normed, 0)), @intCast(rows));
            }
        }
    }
    if (!router_done or !rot_done) {
        e.barrier();
        e = try st.boundary(.router);
    }
    try routedExperts(m, st, s, v.layer, rows, 0, null);
    e = st.enc();
    if (!(st.split and m.exl3 != null)) {
        e.barrier();
        e = try st.boundary(.experts);
    }
    if (m.fuse_flags.mlp_post or (conv.hasTree(segments) and m.tree_conv_fuse_w10 != null) or (m.prefill_conv_fast_on and segments.len == 1 and rows > state.window_rows and segments[0].cache.pending == null)) {
        conv.postConvMlpPartial(m, e, s, segments, meta, v.cache_slot, at(s.mlp_out, 0), w.mlp_conv, at(s.partial, 0), at(s.p, 0));
    } else {
        conv.postConv(m, e, s, segments, meta, v.cache_slot, 3, at(s.mlp_out, 0), w.mlp_conv, at(s.mlp_conv, 0));
        runtime(m, e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, rows * state.hidden, 0);
        e.barrier();
    }
}

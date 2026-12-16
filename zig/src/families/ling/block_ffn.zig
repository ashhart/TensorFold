//! Ling's MLPs on CUDA: SwiGLU over projections in their loaded formats, and the MoE block (router, groups, experts).
const std = @import("std");
const cuda = @import("cuda");
const graph = @import("graph.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");
const ling = @import("cuda.zig");

const glue = graph.glue;
const Ops = graph.Ops;
const Config = @import("config.zig").Config;

/// Gate and up into [gate | up] rows, SwiGLU with min(silu(g), limit) (0: none), down into `out` [rows][hidden].
pub fn mlp(o: Ops, b: *const state.Buffers, m: weights.Mlp, x: u64, ldx: usize, rows: usize, limit: f32, out: u64) !void {
    const w = m.gate.outputs();
    if (rows == 1) { // one row is its own columns: no copies
        try o.mm(m.gate, x, ldx, 1, b.gu);
        try o.mm(m.up, x, ldx, 1, b.gu + w * 2);
    } else {
        try o.mmCols(m.gate, x, ldx, rows, b.tmp, b.gu, 2 * w, 0);
        try o.mmCols(m.up, x, ldx, rows, b.tmp, b.gu, 2 * w, w);
    }
    try graph.ops.swiglu(&o.m.ling, o.s, b.gu, b.act, b.xs, limit, rows, w);
    try o.mm(m.down, b.act, w, rows, out);
}

/// The MoE block on b.normed into b.y: routed experts' slots summed (weights fp32), plus the shared expert.
pub fn moe(o: Ops, b: *const state.Buffers, e: weights.Moe, g: *const graph.Graph, layer: u32, rows: usize, picks: ?u64) !void {
    const c = &g.w.config;
    const D: usize = c.hidden;
    const E: usize = c.experts;
    if (e.experts != E) return error.PartialExperts; // the router picks among every expert
    const top: usize = c.topk;
    const slots = top + 1;
    const lim = ling.limits(c, layer);
    // The top-k adds the router's K slices in slice order, as glue.sliceSum would, so no sum kernel runs between.
    try glue.routerParts(o.set(), o.s, b.normed, D, e.router, b.rpart, rows, D, E);
    const bias = if (e.bias != 0) e.bias else g.zero_bias;
    const ks = glue.router_ks;
    const sc = c.routed_scale;
    try graph.ops.select(&o.m.ling, o.s, b.rpart, ks, bias, b.pick, b.wts, rows, top, E, sc, c.norm_topk, c.groups());
    if (picks) |p| try o.copy(b.pick, slots * 4, p, slots * 4, rows, slots * 4);
    switch (e.routed) {
        .grouped => |l| try grouped(o, b, l, rows, slots, E),
        .lanes => |ls| for (ls, 0..) |x, j| try mlp(o, b, x, b.normed, D, rows, lim.routed, b.ey + j * rows * D * 2),
        .tfq6 => |l| try tfq(o, b, l, rows, slots, top, lim.routed),
    }
    if (e.shared) |s| try mlp(o, b, s, b.normed, D, rows, e.shared_limit, b.sh);
    var a: cuda.Args = .{};
    inline for (.{ b.ey, b.pick, b.wts, if (e.shared != null) b.sh else @as(u64, 0), b.y, @as(i64, @intCast(rows)), @as(i64, @intCast(D)), @as(c_int, @intCast(slots)), @as(c_int, @intCast(top)), @as(c_int, @intFromBool(e.routed == .lanes)) }) |v| a.add(v);
    try cuda.launch.launch(o.m.combine, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((D + 255) / 256) }, .block = .{ .x = 256 } }, o.s, &a);
}

/// TFQ6 experts into bf16 slot rows, one launch a window or a plan by expert, each row as its one-row step leaves it.
fn tfq(o: Ops, b: *const state.Buffers, a8: cuda.tfq6.MoeLayer, rows: usize, slots: usize, top: usize, lim: f32) !void {
    var l = a8;
    l.prefers_a8 = a8.prefers_a8 and o.prompt;
    l.solo = !o.prompt and rows <= 16;
    l.split_gu = true;
    const mode: cuda.tfq6_format.MoeActMode = if (lim > 0) .swiglu_clamp else .swiglu_plain;
    const s: u32 = @intCast(slots);
    const t: u32 = @intCast(top);
    const grp = cuda.tfq6.moe_group;
    if (l.solo and rows >= 2 and grp.fits(rows, t)) {
        return grp.launch(o.m.tq, o.s, l, b.normed, l.dims, b.pick, s, b.ey, s, rows, t, mode, lim, 0, false, false, null);
    }
    const plan = cuda.tfq6.moe_plan; // several streams' rows by expert, past what one group takes
    if (!o.prompt and rows >= 2 and plan.fits(rows, t)) return plan.launch(o.m.tq, o.s, l, b.normed, l.dims, b.pick, s, b.ey, s, rows, t, mode, lim, 0, null);
    return tfqRows(o, l, b.normed, b.pick, b.ey, rows, slots, top, lim);
}

fn tfqRows(o: Ops, l: cuda.tfq6.MoeLayer, x: u64, pick: u64, ey: u64, rows: usize, slots: usize, top: usize, lim: f32) !void {
    const mode: cuda.tfq6_format.MoeActMode = if (lim > 0) .swiglu_clamp else .swiglu_plain;
    const s: u32 = @intCast(slots);
    return cuda.tfq6.moe_rt.launchMoe(o.m.tq, o.s, l, x, l.dims, pick, s, ey, s, rows, @intCast(top), mode, lim, 0, false, false, null);
}

/// Grouped experts on every row's top-k slots (the shared slot skipped): gate-up SwiGLU, then down to bf16 slot rows.
fn grouped(o: Ops, b: *const state.Buffers, l: cuda.experts.Layer, rows: usize, slots: usize, count: usize) !void {
    const pairs = rows * slots;
    const prompt = o.prompt;
    const tile: usize = if (prompt) cuda.experts.promptTile(l.format) else 16;
    const skip: i32 = @intCast(count);
    try o.m.router.route(o.s, b.pick, pairs, count + 1, tile, b.plan);
    const items = cuda.grouped.maxItems(pairs, count + 1, tile);
    const g = o.m.grouped();
    const up: cuda.experts.Rows = .{ .x = b.normed, .stride = l.dims, .slots = slots };
    const down: cuda.experts.Rows = .{ .x = b.eact, .stride = l.width };
    if (prompt) {
        try g.prompt(o.s, .up, up, l, b.plan, b.eact, items, pairs, tile, skip);
        try g.prompt(o.s, .down_bf16, down, l, b.plan, b.ey, items, pairs, tile, skip);
    } else {
        try g.decode(o.s, .up, up, l, b.plan, b.eact, items, pairs, tile, skip);
        try g.decode(o.s, .down_bf16, down, l, b.plan, b.ey, items, pairs, tile, skip);
    }
}

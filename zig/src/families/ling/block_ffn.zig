//! Ling MLPs on CUDA: SwiGLU over projections in loaded formats, plus the MoE block (router, groups, experts).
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
    const w = if (m.gate_up) |gu| gu.outputs() / 2 else m.gate.outputs();
    if (m.gate_up) |gu| {
        try o.mm(gu, x, ldx, rows, b.gu);
    } else if (rows == 1) { // one row is its own columns: no copies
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
    const local_e: usize = if (e.local_experts > 0) e.local_experts else E;
    const e_lo: usize = e.e_lo;
    const is_ep = e_lo > 0 or local_e < E;
    try glue.router(o.set(), o.s, b.normed, D, e.router, b.mlog, b.rpart, rows, D, E);
    try graph.ops.select(&o.m.ling, o.s, b.mlog, if (e.bias != 0) e.bias else g.zero_bias, b.pick, b.wts, rows, top, E, c.routed_scale, c.norm_topk, c.groups());
    if (picks) |p| try o.copy(b.pick, slots * 4, p, slots * 4, rows, slots * 4);
    switch (e.routed) {
        .grouped => |l| {
            if (is_ep) {
                try o.epFilter(b.pick, b.ep_pick, rows * slots, e_lo, local_e);
                try grouped(o, b, l, b.ep_pick, rows, slots, local_e);
            } else {
                try grouped(o, b, l, b.pick, rows, slots, E);
            }
        },
        .lanes => |ls| for (ls, 0..) |x, j| try mlp(o, b, x, b.normed, D, rows, lim.routed, b.ey + j * rows * D * 2),
        .fitq2 => |fq| {
            if (e.shared) |s| try mlp(o, b, s, b.normed, D, rows, e.shared_limit, b.sh);
            return @import("cuda_fitq2.zig").forward(o, fq, b.fq2, b.normed, b.pick, b.wts, b.ey, if (e.shared != null) b.sh else 0, b.y, rows, top, slots);
        },
    }
    if (e.shared) |s| try mlp(o, b, s, b.normed, D, rows, e.shared_limit, b.sh);
    var a: cuda.Args = .{};
    inline for (.{ b.ey, b.pick, b.wts, if (e.shared != null) b.sh else @as(u64, 0), b.y, @as(i64, @intCast(rows)), @as(i64, @intCast(D)), @as(c_int, @intCast(slots)), @as(c_int, @intCast(top)), @as(c_int, @intFromBool(e.routed == .lanes)), @as(c_int, @intCast(e_lo)), @as(c_int, @intCast(e_lo + local_e)) }) |v| a.add(v);
    try cuda.launch.launch(o.m.combine, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((D + 255) / 256) }, .block = .{ .x = 256 } }, o.s, &a);
}

/// Grouped experts on each row's top-k slots (shared/remote skipped): gate-up SwiGLU, then down to bf16 rows.
fn grouped(o: Ops, b: *const state.Buffers, l: cuda.experts.Layer, pick: u64, rows: usize, slots: usize, count: usize) !void {
    const pairs = rows * slots;
    const prompt = o.prompt;
    const tile: usize = if (prompt) cuda.experts.promptTile(l.format) else 16;
    const skip: i32 = @intCast(count);
    try o.m.router.route(o.s, pick, pairs, count + 1, tile, b.plan);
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

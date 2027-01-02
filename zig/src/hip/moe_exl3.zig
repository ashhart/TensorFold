//! The routed MoE of EXL3 experts: compacted grouped routed experts + batched shared expert (0-ULP bit-exact).
const ops = @import("ops/ops.zig");
const exl3 = @import("ops/exl3.zig");
const Routed = @import("moe.zig").Routed;

const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Kind = ops.Kind;
const Projection = ops.Projection;

/// One expert set's gate, up and down: stacks of the routed experts' trellis matrices, or the shared expert's one.
pub const Set = struct { gate: Projection, up: Projection, down: Projection };

/// A layer's routed stack and its optional shared expert (a stack of one), each matrix with its own suh and svh.
pub const Stacks = struct { routed: Set, shared: ?Set };

/// Maximum compacted work-items for `rows` tokens over `experts` routed experts (tile 16) plus 1 collapsed skip item.
pub fn groupedCapacity(rows: usize, top_k: usize, experts: usize) usize {
    const routed_pairs = rows * top_k;
    return @min(routed_pairs, experts) + routed_pairs / 16 + 1;
}

/// Grouped MoE beats the 70-VGPR per-pair routed kernel once average reuse reaches 4 rows per active expert.
pub fn useGrouped(rows: usize, top_k: usize, experts: usize) bool {
    return rows > 1 and rows * top_k >= experts * 4;
}

/// `x` (rows, D) to (rows, D) in `kind`: top-k experts (grouped when reuse >= 4) plus shared; tp returns fp32 share.
pub fn run(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize) ops.Error!Tensor {
    if (rows == 0) return error.BadShape;
    const d = r.experts.dims;
    const slots = r.top_k + 1;
    const pairs = rows * slots;
    const logits = try o.arena.of(f32, rows * r.rows);
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, pairs);
    try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, d, r.rows);
    const shared: u64 = if (s.shared) |sh| (if (rows >= 64)
        try sharedSet(o, sh, x, rows)
    else
        (try stages(o, sh, x, 0, rows, 1)).down) else 0;
    if (r.remap != 0) {
        try o.moeSelect(logits, pick, wts, null, 0, rows, r.count(), r.top_k);
        if (o.route_tap) |tap| try tap.record(tap.ctx, pick, rows, slots, r.top_k);
        const local = try o.arena.of(i32, pairs);
        try o.moeLocalize(pick, r.remap, local, pairs, r.experts.count);
        const y = if (useGrouped(rows, r.top_k, r.count())) blk: {
            const cap = groupedCapacity(rows, r.top_k, r.experts.count);
            const items = try o.arena.of(i32, cap * 3);
            const members = try o.arena.of(i32, pairs);
            try o.moeRoute(local, pairs, r.experts.count + 1, 16, r.experts.count, pairs, members, items, cap);
            break :blk try groupedSet(o, s.routed, x, items, members, cap, pairs, slots, @min(rows, 16));
        } else (try stages(o, s.routed, x, local, pairs, slots)).down;
        const share: Tensor = .{ .ptr = try o.arena.of(f32, rows * d), .kind = .f32 };
        try o.moeCombineGate(y, wts, shared, share, rows, slots, d, local, r.experts.count);
        return share;
    }
    const y = if (useGrouped(rows, r.top_k, r.count())) blk: {
        const cap = groupedCapacity(rows, r.top_k, r.count());
        const items = try o.arena.of(i32, cap * 3);
        const members = try o.arena.of(i32, pairs);
        if (o.l.fuse and o.route_tap == null and rows <= 64 and r.count() <= 256 and r.top_k <= 8) {
            try o.l.tf_moe_select_route(
                @ptrFromInt(logits),
                @ptrFromInt(pick),
                @ptrFromInt(wts),
                @ptrFromInt(members),
                @ptrFromInt(items),
                @intCast(cap),
                @intCast(rows),
                @intCast(r.count()),
                @intCast(r.top_k),
                16,
                @intCast(r.count()),
                @intCast(rows),
                o.stream,
            );
        } else {
            try o.moeSelect(logits, pick, wts, null, 0, rows, r.count(), r.top_k);
            if (o.route_tap) |tap| try tap.record(tap.ctx, pick, rows, slots, r.top_k);
            try o.moeRoute(pick, pairs, r.rows, 16, r.count(), rows, members, items, cap);
        }
        break :blk try groupedSet(o, s.routed, x, items, members, cap, pairs, slots, @min(rows, 16));
    } else blk: {
        try o.moeSelect(logits, pick, wts, null, 0, rows, r.count(), r.top_k);
        if (o.route_tap) |tap| try tap.record(tap.ctx, pick, rows, slots, r.top_k);
        break :blk (try stages(o, s.routed, x, pick, pairs, slots)).down;
    };
    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    try o.moeCombineGate(y, wts, shared, out, rows, slots, d, 0, 0);
    return out;
}

/// Compacted grouped routed experts: down(silu(gate) * up) for active routed pairs into (pairs, D) fp32.
fn groupedSet(o: Ops, e: Set, x: Tensor, items: u64, members: u64, count: usize, pairs: usize, x_div: usize, max_rows: usize) ops.Error!u64 {
    const w: usize = e.gate.n;
    if (e.up.n != w or e.down.k != w) return error.BadShape;
    const both = try o.arena.of(f32, pairs * 2 * w);
    try exl3.grouped(o, x, x_div, e.gate, items, members, count, pairs, max_rows, both, 2 * w);
    try exl3.grouped(o, x, x_div, e.up, items, members, count, pairs, max_rows, both + w * 4, 2 * w);
    const act: Tensor = .{ .ptr = try o.arena.take(pairs * w * 2), .kind = .f16 };
    try o.moeAct(both, act, pairs, w, 0);
    const y = try o.arena.of(f32, pairs * e.down.n);
    try exl3.grouped(o, act, 1, e.down, items, members, count, pairs, max_rows, y, e.down.n);
    return y;
}

/// Batched single shared expert: down(silu(gate) * up) across all `rows` into (rows, D) fp32 (`WK=4`, 0-ULP exact).
fn sharedSet(o: Ops, e: Set, x: Tensor, rows: usize) ops.Error!u64 {
    const w: usize = e.gate.n;
    if (e.up.n != w or e.down.k != w) return error.BadShape;
    const both = try o.arena.of(f32, rows * 2 * w);
    try exl3.sharedStrided(o, x, e.gate, rows, both, 2 * w);
    try exl3.sharedStrided(o, x, e.up, rows, both + w * 4, 2 * w);
    const act: Tensor = .{ .ptr = try o.arena.take(rows * w * 2), .kind = .f16 };
    try o.moeAct(both, act, rows, w, 0);
    const y = try o.arena.of(f32, rows * e.down.n);
    try exl3.sharedStrided(o, act, e.down, rows, y, e.down.n);
    return y;
}

pub const Stages = struct { gate_up: u64, activation: Tensor, down: u64 };
/// Borrowed boundaries for the exact same-backend serial contract; valid until the arena is reused.
pub fn stages(o: Ops, e: Set, x: Tensor, ids: u64, pairs: usize, x_div: usize) ops.Error!Stages {
    const w: usize = e.gate.n;
    if (e.up.n != w or e.down.k != w) return error.BadShape;
    // gate and up side by side in a pair's row, as tf_moe_act reads them
    const both = try o.arena.of(f32, pairs * 2 * w);
    try exl3.routed(o, x, x_div, e.gate, ids, pairs, both, 2 * w);
    try exl3.routed(o, x, x_div, e.up, ids, pairs, both + w * 4, 2 * w);
    // The candidate uses FP16 here; checkpoint qualification must establish this activation boundary.
    const act: Tensor = .{ .ptr = try o.arena.take(pairs * w * 2), .kind = .f16 };
    try o.moeAct(both, act, pairs, w, 0);
    const y = try o.arena.of(f32, pairs * e.down.n);
    try exl3.routed(o, act, 1, e.down, ids, pairs, y, e.down.n);
    return .{ .gate_up = both, .activation = act, .down = y };
}

test "groupedCapacity and useGrouped match MoE reuse thresholds" {
    const std = @import("std");
    try std.testing.expectEqual(@as(usize, 9), groupedCapacity(1, 8, 256));
    try std.testing.expectEqual(@as(usize, 769), groupedCapacity(1024, 8, 256));
    try std.testing.expectEqual(@as(usize, 18), groupedCapacity(2, 8, 256));
    try std.testing.expect(!useGrouped(1, 8, 256));
    try std.testing.expect(!useGrouped(16, 8, 256));
    try std.testing.expect(!useGrouped(64, 8, 256));
    try std.testing.expect(useGrouped(128, 8, 256));
    try std.testing.expect(useGrouped(512, 8, 256));
}

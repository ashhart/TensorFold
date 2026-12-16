//! The routed MoE of EXL3 experts: the router and pick rule as moe.zig's, each pair through its expert, slots summed.
const ops = @import("ops/ops.zig");
const exl3 = @import("ops/exl3.zig");
const Routed = @import("moe.zig").Routed;

const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Kind = ops.Kind;
const Projection = ops.Projection;

/// One expert set's gate, up and down: stacks of the routed experts' trellis matrices, or the shared expert's one.
pub const Set = struct { gate: Projection, up: Projection, down: Projection };

/// A layer's routed stack and its shared expert (a stack of one), each matrix with its own suh and svh.
pub const Stacks = struct { routed: Set, shared: Set };

/// `x` (rows, D) to (rows, D) in `kind`: the top-k experts by moe.zig's pick, plus the shared one by its gate.
pub fn run(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, rows: usize) ops.Error!Tensor {
    if (r.remap != 0) return error.BadShape; // one rank holds every expert
    const d = r.experts.dims;
    const slots = r.top_k + 1;
    const pairs = rows * slots;
    const logits = try o.arena.of(f32, rows * r.rows);
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, pairs);
    try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, d, r.rows);
    // the shared slot's id is the stack's count: its pairs are past the stack and read zero rows
    try o.moeSelect(logits, pick, wts, null, 0, rows, r.count(), r.top_k);
    if (o.route_tap) |tap| try tap.record(tap.ctx, pick, rows, slots, r.top_k);
    const y = try set(o, s.routed, x, pick, pairs, slots);
    const shared = try set(o, s.shared, x, 0, rows, 1);
    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    try o.moeCombineGate(y, wts, shared, out, rows, slots, d, 0, 0);
    return out;
}

/// down(silu(gate) * up) for each pair (input row p / x_div, expert ids[p]): (pairs, D) fp32.
fn set(o: Ops, e: Set, x: Tensor, ids: u64, pairs: usize, x_div: usize) ops.Error!u64 {
    return (try stages(o, e, x, ids, pairs, x_div)).down;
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

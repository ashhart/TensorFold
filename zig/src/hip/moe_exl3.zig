//! The routed MoE of EXL3 experts: the router and pick rule as moe.zig's, each pair through its expert, slots summed.
const std = @import("std");
const ops = @import("ops/ops.zig");
const exl3 = @import("ops/exl3.zig");
const launch = @import("launches/exl3.zig");
const pre = @import("launches/exl3_prefill.zig");
const w4a8 = @import("launches/exl3_w4a8.zig");
const Routed = @import("moe.zig").Routed;

const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Kind = ops.Kind;
const Projection = ops.Projection;

/// One expert set's gate, up and down: stacks of the routed experts' trellis matrices, or the shared expert's one.
pub const Set = struct { gate: Projection, up: Projection, down: Projection };

/// A layer's routed stack and its shared expert (a stack of one), each matrix with its own suh and svh.
pub const Stacks = struct { routed: Set, shared: Set };

/// Whether opt-in W4A8 INT8 MoE prefill handles this call; defaults, decode, short prompts, and non-BF16 stay default.
pub fn w4a8Eligible(prefill: bool, rows: usize, x_kind: Kind, mode: w4a8.Mode, experts: usize, s: Stacks) bool {
    if (!prefill or rows < 16 or x_kind != .bf16 or mode == .off or experts == 0 or experts > 512) return false;
    const rg = s.routed.gate.exl3 orelse return false;
    const ru = s.routed.up.exl3 orelse return false;
    const rd = s.routed.down.exl3 orelse return false;
    const sg = s.shared.gate.exl3 orelse return false;
    const su = s.shared.up.exl3 orelse return false;
    const sd = s.shared.down.exl3 orelse return false;
    if (rg.mul24 or ru.mul24 or rd.mul24 or sg.mul24 or su.mul24 or sd.mul24) return false;
    if (rg.packed_nb or ru.packed_nb or rd.packed_nb or sg.packed_nb or su.packed_nb or sd.packed_nb) return false;
    return rg.halves == ru.halves and s.routed.gate.n == s.routed.up.n and s.routed.down.k == s.routed.gate.n and
        s.shared.gate.n == s.shared.up.n and s.shared.down.k == s.shared.gate.n;
}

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
    if (w4a8Eligible(o.prefill, rows, x.kind, o.l.exl3_int8, r.count(), s)) {
        return runW4A8(o, kind, r, s, x, pick, wts, rows);
    }
    const y = try set(o, s.routed, x, pick, pairs, slots);
    const shared = try set(o, s.shared, x, 0, rows, 1);
    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    try o.moeCombineGate(y, wts, shared, out, rows, slots, d, 0, 0);
    return out;
}

fn runW4A8(o: Ops, kind: Kind, r: Routed, s: Stacks, x: Tensor, pick: u64, wts: u64, rows: usize) ops.Error!Tensor {
    const d = r.experts.dims;
    const slots = r.top_k + 1;
    const pairs = rows * slots;
    const experts = r.count();
    const rg = s.routed.gate.exl3.?;
    const ru = s.routed.up.exl3.?;
    const rd = s.routed.down.exl3.?;
    const w: usize = s.routed.gate.n;
    const cap = pre.moeCapacity(pairs, experts, w4a8.moe_tile);
    const route_scratch = try o.arena.take(w4a8.routeScratchBytes(experts));
    const members = try o.arena.of(i32, pairs);
    const items = try o.arena.of(i32, cap * 3);
    const icnt = try o.arena.of(i32, 1);
    try w4a8.moeRouteFast(o.l, pick, pairs, experts, w4a8.moe_tile, route_scratch, members, items, icnt, cap, o.stream);

    const xg_q = try o.arena.take(pairs * d);
    const xg_sc = try o.arena.of(f32, pairs);
    const xg_sm = try o.arena.of(f32, pairs);
    const xu_q = try o.arena.take(pairs * d);
    const xu_sc = try o.arena.of(f32, pairs);
    const xu_sm = try o.arena.of(f32, pairs);
    _ = try w4a8.moeRotInSubMs(o.l, .{
        .x = x.ptr,
        .x_kind = @backingInt(x.kind),
        .items = items,
        .item_count = icnt,
        .members = members,
        .suh_g = rg.suh,
        .suh_u = ru.suh,
        .xg_q = xg_q,
        .xg_scale = xg_sc,
        .xg_sum = xg_sm,
        .xu_q = xu_q,
        .xu_scale = xu_sc,
        .xu_sum = xu_sm,
        .k = @intCast(d),
        .x_div = @intCast(slots),
        .item_start = 0,
    }, cap, pairs, o.stream);

    const st_gu = launch.stored(rg.trellis, rg.halves, w);
    const st_dn = launch.stored(rd.trellis, rd.halves, d);
    const se_gu: i64 = @intCast((d / 16) * st_gu.stride_k);
    const se_dn: i64 = @intCast((w / 16) * st_dn.stride_k);
    const xd = try o.arena.take(pairs * w * 2);
    _ = try w4a8.moeGateUpSubMs(o.l, rg.halves, .{
        .xg_q = xg_q,
        .xg_scale = xg_sc,
        .xg_sum = xg_sm,
        .xu_q = xu_q,
        .xu_scale = xu_sc,
        .xu_sum = xu_sm,
        .tg_base = rg.trellis,
        .tu_base = ru.trellis,
        .tg_ptrs = 0,
        .tu_ptrs = 0,
        .stride_e = se_gu,
        .stride_k = @intCast(st_gu.stride_k),
        .stride_nb = @intCast(st_gu.stride_nb),
        .items = items,
        .item_count = icnt,
        .svh_g = rg.svh,
        .svh_u = ru.svh,
        .suh_d = rd.suh,
        .xd = xd,
        .k = @intCast(d),
        .n = @intCast(w),
        .limit = 0,
        .act_mode = 2,
        .item_start = 0,
    }, cap, pairs, o.stream);

    const xd_q = try o.arena.take(pairs * w);
    const xd_sc = try o.arena.of(f32, pairs);
    const xd_sm = try o.arena.of(f32, pairs);
    _ = try w4a8.quantRowsSubMs(o.l, xd, @backingInt(Kind.f16), xd_q, xd_sc, xd_sm, pairs, w, o.stream);

    const y = try o.arena.of(f32, pairs * d);
    _ = try w4a8.moeDownSubMs(o.l, rd.halves, .{
        .xd_q = xd_q,
        .xd_scale = xd_sc,
        .xd_sum = xd_sm,
        .td_base = rd.trellis,
        .td_ptrs = 0,
        .stride_e = se_dn,
        .stride_k = @intCast(st_dn.stride_k),
        .stride_nb = @intCast(st_dn.stride_nb),
        .items = items,
        .item_count = icnt,
        .members = members,
        .svh_d = rd.svh,
        .y = y,
        .y_kind = 0,
        .k = @intCast(w),
        .d = @intCast(d),
        .item_start = 0,
    }, cap, pairs, o.stream);

    const sg = s.shared.gate.exl3.?;
    const su = s.shared.up.exl3.?;
    const sd = s.shared.down.exl3.?;
    const sw: usize = s.shared.gate.n;
    const sxg_q = try o.arena.take(rows * d);
    const sxg_sc = try o.arena.of(f32, rows);
    const sxg_sm = try o.arena.of(f32, rows);
    const sxu_q = try o.arena.take(rows * d);
    const sxu_sc = try o.arena.of(f32, rows);
    const sxu_sm = try o.arena.of(f32, rows);
    _ = try w4a8.rotInGroupSubMs(o.l, .{
        .x = x.ptr,
        .x_kind = @backingInt(x.kind),
        .suh = .{ sg.suh, su.suh, 0, 0 },
        .xq = .{ sxg_q, sxu_q, 0, 0 },
        .x_scale = .{ sxg_sc, sxu_sc, 0, 0 },
        .x_sum = .{ sxg_sm, sxu_sm, 0, 0 },
        .count = 2,
        .m = @intCast(rows),
        .k = @intCast(d),
        .m0 = 0,
    }, o.stream);
    const s_gate = try o.arena.of(f32, rows * sw);
    const s_up = try o.arena.of(f32, rows * sw);
    const sg_st = launch.stored(sg.trellis, sg.halves, sw);
    const su_st = launch.stored(su.trellis, su.halves, sw);
    _ = try w4a8.denseSubMs(o.l, sg.halves, .{
        .mat = .{ .xq = sxg_q, .x_scale = sxg_sc, .x_sum = sxg_sm, .t = sg_st.words, .stride_k = @intCast(sg_st.stride_k), .stride_nb = @intCast(sg_st.stride_nb), .svh = sg.svh, .y = s_gate, .y_kind = 0, .n = @intCast(sw) },
        .m = @intCast(rows),
        .k = @intCast(d),
        .m0 = 0,
        .m_count = @intCast(rows),
        .nb0 = 0,
    }, o.stream);
    _ = try w4a8.denseSubMs(o.l, su.halves, .{
        .mat = .{ .xq = sxu_q, .x_scale = sxu_sc, .x_sum = sxu_sm, .t = su_st.words, .stride_k = @intCast(su_st.stride_k), .stride_nb = @intCast(su_st.stride_nb), .svh = su.svh, .y = s_up, .y_kind = 0, .n = @intCast(sw) },
        .m = @intCast(rows),
        .k = @intCast(d),
        .m0 = 0,
        .m_count = @intCast(rows),
        .nb0 = 0,
    }, o.stream);
    const sxd_q = try o.arena.take(rows * sw);
    const sxd_sc = try o.arena.of(f32, rows);
    const sxd_sm = try o.arena.of(f32, rows);
    _ = try w4a8.siluRotInSubMs(o.l, s_gate, s_up, 0, sd.suh, sxd_q, sxd_sc, sxd_sm, rows, sw, o.stream);
    const shared = try o.arena.of(f32, rows * d);
    const sd_st = launch.stored(sd.trellis, sd.halves, d);
    _ = try w4a8.denseSubMs(o.l, sd.halves, .{
        .mat = .{ .xq = sxd_q, .x_scale = sxd_sc, .x_sum = sxd_sm, .t = sd_st.words, .stride_k = @intCast(sd_st.stride_k), .stride_nb = @intCast(sd_st.stride_nb), .svh = sd.svh, .y = shared, .y_kind = 0, .n = @intCast(d) },
        .m = @intCast(rows),
        .k = @intCast(sw),
        .m0 = 0,
        .m_count = @intCast(rows),
        .nb0 = 0,
    }, o.stream);

    const out: Tensor = .{ .ptr = try o.arena.take(rows * d * kind.size()), .kind = kind };
    try pre.moeCombine(o.l, y, 0, wts, shared, out.ptr, @backingInt(kind), rows, r.top_k, slots, d, o.stream);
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

test "moe_exl3 w4a8 eligibility stays off by default and on decode or short prompts" {
    const m: ops.Projection = .{ .n = 256, .k = 512, .exl3 = .{ .trellis = 1, .suh = 1, .svh = 1, .halves = 8 } };
    const dn: ops.Projection = .{ .n = 512, .k = 256, .exl3 = .{ .trellis = 1, .suh = 1, .svh = 1, .halves = 8 } };
    const stacks: Stacks = .{
        .routed = .{ .gate = m, .up = m, .down = dn },
        .shared = .{ .gate = m, .up = m, .down = dn },
    };
    try std.testing.expect(!w4a8Eligible(true, 64, .bf16, .off, 16, stacks));
    try std.testing.expect(!w4a8Eligible(false, 64, .bf16, .on, 16, stacks));
    try std.testing.expect(!w4a8Eligible(true, 8, .bf16, .on, 16, stacks));
    try std.testing.expect(!w4a8Eligible(true, 64, .f16, .on, 16, stacks));
    try std.testing.expect(w4a8Eligible(true, 64, .bf16, .moe, 16, stacks));
    try std.testing.expect(w4a8Eligible(true, 64, .bf16, .on, 16, stacks));
}

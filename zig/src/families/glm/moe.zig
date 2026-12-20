//! GLM-5.3-Flash's MoE block on a decode window: shared expert, route, routed experts, combine.
const std = @import("std");
const mtl = @import("metal");
const Pass = @import("pass.zig").Pass;
const wts = @import("weights.zig");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const moe_route = @import("../../core/moe_route.zig");
const route_shape = @import("kernels.zig").route_shape;
const wide = @import("wide.zig");
const Ref = wts.Ref;
const Ctx = fwd.Ctx;
const Class = fwd.Class;
const on = fwd.on;
const bind = fwd.bind;
const shape = fwd.shape;
const size = fwd.size;

comptime {
    std.debug.assert(st.max_rows == wide.max_members); // the route's member lists, read by wide.moe's unique launches
}

/// MoE block (shared expert, route, routed experts, combine); expert parallel: our experts, sent, the peer's received.
pub fn moe(x: *const Ctx, pass: *Pass, w: *const wts.Moe, x_in: Ref, rows: u32) void {
    _ = block(x, pass, w, x_in, rows, false);
}

/// The block; `leave`: on the generated kernels' path the next boundary's expand takes the combine (true if it did).
pub fn block(x: *const Ctx, pass: *Pass, w: *const wts.Moe, x_in: Ref, rows: u32, leave: bool) bool {
    std.debug.assert(rows <= st.max_rows);
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const top = c.topk;
    const s = x.skip;
    const exchange = s & Class.exchange == 0 and on(x, "x_locpost");
    if (x.ep) |ep| if (c.byRows()) { // every expert's half on each Mac: both compute every pick, then swap their sums
        if (exchange) ep.begin();
        if (s & Class.route == 0) route(x, pass.enc, w, x_in, rows);
        if (s & Class.routed == 0) halfExperts(x, pass.enc, w, x_in, rows);
        if (exchange) ep.sendRows(pass, sc.yp, sc.wts, rows);
        if (s & Class.shared == 0) experts(x, pass.enc, w, x_in, rows, 1, .{ sc.none, sc.none, sc.none });
        if (exchange) {
            ep.wait(pass);
            if (s & Class.combine == 0) ep.receiveRows(pass.enc, sc.ys, sc.branch, rows);
        }
        return false;
    };
    if (x.ep) |ep| {
        if (exchange) ep.begin();
        if (s & Class.route == 0) route(x, pass.enc, w, x_in, rows);
        if (!x.fused_route and exchange) ep.localize(pass.enc, sc.pick, sc.uids, sc.umem, sc.ucount, rows);
        if (s & Class.routed == 0) experts(x, pass.enc, w, x_in, rows, 2, ep.group());
        if (exchange) ep.send(pass, sc.ye, rows, on(x, "x_pack"));
        if (s & Class.shared == 0) experts(x, pass.enc, w, x_in, rows, 1, .{ sc.none, sc.none, sc.none });
        if (exchange) {
            ep.wait(pass);
            if (on(x, "x_unpack")) ep.receive(pass.enc, sc.ye, rows);
        }
    } else if (w.tfq3) |*tl| {
        const full = (s & (Class.shared | Class.routed | Class.combine) == 0) and on(x, "combine");
        const fuse_pw_sh = wide.tfq3.sharedFusion(w.sh_gate_up, w.sh_down, tl.has_5b, c.hidden, c.moe_inter, on(x, "s_gateup") and on(x, "s_down"), full);
        const fuse_rt = rows == 1 and x.fused_route and (s & Class.route == 0) and (full or s & Class.routed == 0) and on(x, "r_topk");
        if (!fuse_pw_sh and s & Class.shared == 0) experts(x, pass.enc, w, x_in, rows, 1, .{ sc.none, sc.none, sc.none });
        if (s & Class.route == 0) {
            if (fuse_rt) {
                if (on(x, "r_router")) logits(x, pass.enc, w, x_in, rows);
            } else route(x, pass.enc, w, x_in, rows);
        }
        if (full or s & Class.routed == 0) {
            wide.tfq3.dispatch.moeDecode(&x.k.wide.?.tfq3.?, pass.enc, tl, .{
                .x_in = x_in,
                .logits_r = sc.logits_r,
                .bias = w.bias,
                .pick = sc.pick,
                .uids = sc.uids,
                .umem = sc.umem,
                .ucount = sc.ucount,
                .wts = sc.wts,
                .sh_gu_w = w.sh_gate_up.w,
                .sh_gu_s = w.sh_gate_up.s,
                .sh_dn_w = w.sh_down.w,
                .sh_dn_s = w.sh_down.s,
                .act = sc.act,
                .ye = sc.ye,
                .ys = sc.ys,
                .branch = sc.branch,
                .routed_scale = c.routed_scale,
                .has_5b = tl.has_5b,
                .fuse_pw_shared = fuse_pw_sh,
                .fuse_combine = full,
                .fuse_route = fuse_rt,
            }, rows, c.topk, c.experts, c.swiglu_limit);
            if (full) return false;
        }
    } else if (canBoth(w) and s & (Class.shared | Class.routed) == 0) {
        const one = rows == 1 and x.fused_route; // the gate/up groups replay the select: the logits alone
        if (s & Class.route == 0 and one and on(x, "r_router")) logits(x, pass.enc, w, x_in, rows);
        if (s & Class.route == 0 and !one) route(x, pass.enc, w, x_in, rows);
        both(x, pass.enc, w, x_in, rows, one); // the shared expert as the gathers' last slot: two launches fewer
        if (s & Class.combine != 0 or !on(x, "combine")) return false;
        if (leave) return true;
        pass.enc.setPipeline(k.combine_0);
        bind(pass.enc, 0, .{ sc.ye, sc.ye, sc.wts });
        shape(pass.enc, 3, .{ rows, top });
        bind(pass.enc, 4, .{sc.branch});
        pass.enc.dispatchThreads(size(rows * c.hidden, 1, 1), size(256, 1, 1));
        return false;
    } else if (x.k.wide != null and wide.moeOne(parts(w)) and s & (Class.shared | Class.routed) == 0 and
        on(x, "e_gateup") and on(x, "e_down") and on(x, "s_gateup") and on(x, "s_down"))
    {
        if (s & Class.route == 0) route(x, pass.enc, w, x_in, rows);
        wide.moe(
            &x.k.wide.?,
            pass.enc,
            parts(w),
            c.experts,
            c.topk,
            c.swiglu_limit,
            .{ .x = x_in, .ids = sc.pick, .act = sc.act, .acts = sc.acts, .ye = sc.ye, .ys = sc.ys },
            rows,
            .{ .ids = sc.uids, .members = sc.umem, .count = sc.ucount }, // the route's unique experts, every window
        );
    } else {
        if (s & Class.shared == 0) experts(x, pass.enc, w, x_in, rows, 1, .{ sc.none, sc.none, sc.none });
        if (s & Class.route == 0) route(x, pass.enc, w, x_in, rows);
        if (s & Class.routed == 0) experts(x, pass.enc, w, x_in, rows, 2, .{ sc.uids, sc.umem, sc.ucount });
    }
    if (s & Class.combine != 0 or !on(x, "combine")) return false;
    pass.enc.setPipeline(k.moe_combine);
    bind(pass.enc, 0, .{ sc.ys, sc.ye, sc.wts });
    shape(pass.enc, 3, .{ rows, top });
    bind(pass.enc, 4, .{sc.branch});
    pass.enc.dispatchThreads(size(rows * c.hidden, 1, 1), size(256, 1, 1));
    return false;
}

fn parts(w: *const wts.Moe) wide.Moe {
    return .{ .gate = w.gate, .up = w.up, .down = w.down, .sh_gate_up = w.sh_gate_up, .sh_down = w.sh_down };
}

/// The router's fp32 logits (the core route's first launch).
fn logits(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Moe, x_in: Ref, rows: u32) void {
    moe_route.logits(e, if (rows == 1) x.k.route_logits_one else x.k.route_logits, route_shape, x_in, w.router, x.sc.logits_r, rows);
}

/// The router's fp32 logits and the route: picks, weights and the window's unique experts with their members.
fn route(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Moe, x_in: Ref, rows: u32) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    if (x.fused_route) {
        if (on(x, "r_router")) logits(x, e, w, x_in, rows);
        if (!on(x, "r_topk")) return;
        if (x.ep) |ep| if (!c.byRows()) return moe_route.select(e, k.route_select, sc.logits_r, w.bias, c.routed_scale, rows, c.own, ep.outputs(sc.pick, sc.wts));
        const rl = sc.rl;
        const T: usize = c.topk * st.max_rows * 4;
        return moe_route.select(e, k.route_select, sc.logits_r, w.bias, c.routed_scale, rows, .{ 0, c.experts }, .{ .pick = sc.pick, .wts = sc.wts, .ids = sc.uids, .members = sc.umem, .count = sc.ucount, .mine = rl, .theirs = rl.at(T), .counts = rl.at(2 * T), .word = rl.at(2 * T + 64) });
    }
    if (on(x, "r_cast")) {
        e.setPipeline(k.cast_f32);
        bind(e, 0, .{ x_in, sc.xf });
        e.setValue(rows * c.hidden, 2);
        e.dispatchThreads(size(rows * c.hidden, 1, 1), size(256, 1, 1));
    }
    if (on(x, "r_router")) {
        e.setPipeline(k.router[rows - 1]);
        bind(e, 0, .{ sc.xf, w.router, sc.logits_r });
        e.dispatchThreads(size(1024 * c.experts / 16, 1, 1), size(1024, 1, 1));
    }
    if (!on(x, "r_topk")) return;
    e.setPipeline(k.moe_route);
    bind(e, 0, .{sc.logits_r});
    shape(e, 1, .{ rows, c.experts });
    bind(e, 2, .{w.bias});
    e.setValue(c.routed_scale, 3);
    bind(e, 4, .{ sc.pick, sc.wts, sc.uids, sc.umem, sc.ucount });
    e.dispatchThreads(size(512, 1, 1), size(512, 1, 1));
}

/// Whether the shared expert, the routed ones or both take the generated 4/64 kernels.
pub fn native(w: *const wts.Moe, which: enum { shared, routed, both }) bool {
    const shared = wide.native(w.sh_gate_up) and wide.native(w.sh_down);
    const routed = wide.native(w.gate) and wide.native(w.up) and wide.native(w.down);
    return switch (which) {
        .shared => shared,
        .routed => routed,
        .both => shared and routed,
    };
}

/// Whether the shared expert uses 8/64 single-matrix weights (compatible with fused moe_gateup_0_sh8).
pub fn shared8(w: *const wts.Moe) bool {
    return w.sh_gate_up.more == 0 and w.sh_gate_up.bits == 8 and w.sh_gate_up.group == 64 and
        w.sh_down.more == 0 and w.sh_down.bits == 8 and w.sh_down.group == 64;
}

/// Whether both routed and shared experts run in the single fused gather launch (`both`).
pub fn canBoth(w: *const wts.Moe) bool {
    return native(w, .routed) and (native(w, .shared) or shared8(w));
}

/// Part 1: the shared expert into `ys`; part 2: the routed experts of `group` (unique ids, members, count) into `ye`.
fn experts(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Moe, x_in: Ref, rows: u32, part: u32, group: [3]Ref) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const D = c.hidden;
    const N = c.moe_inter;
    if (part == 1 and !native(w, .shared)) return sharedRows(x, e, w, x_in, rows);
    if (part == 2 and !native(w, .routed)) return routedRows(x, e, w, x_in, rows);
    const zs: u32 = if (part == 1) 1 else rows * c.topk;
    const slots: u32 = if (part == 1) 1 else c.topk;
    const act = if (part == 1) sc.acts else sc.act;
    if (if (part == 1) on(x, "s_gateup") else on(x, "e_gateup")) gateUp(x, e, w, x_in, rows, part, group, zs, act);
    if (!(if (part == 1) on(x, "s_down") else on(x, "e_down"))) return;
    e.setPipeline(if (part == 1) k.shared_down else k.moe_down_2);
    bind(e, 0, .{act});
    shape(e, 1, .{ rows, slots, N });
    bind(e, 2, .{ w.down.w, w.down.s, w.down.b, w.sh_down.w, w.sh_down.s, w.sh_down.b, group[0], group[1], group[2], if (part == 1) sc.ys else sc.ye });
    e.dispatchThreads(size(32 * rows, if (part == 1) D else D / 4, zs), size(32 * rows, 1, 1)); // the shared expert: an output a simdgroup
}

/// Routed and shared experts into `act` and `ye` (shared: slot topk); `one`: one row whose groups replay the select.
fn both(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Moe, x_in: Ref, rows: u32, one: bool) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const D = c.hidden;
    const N = c.moe_inter;
    const zs: u32 = rows * c.topk + 1; // the routed ids' slots, then the shared expert's
    // Two outputs a simdgroup (more reads in flight, the same sums): gate/up to 4 rows, down at one (M5 Ultra).
    const gu_two = rows <= 4;
    const rps: u32 = if (gu_two) 2 else 4;
    const sh8 = shared8(w);
    if (on(x, "e_gateup")) { // a profile's knock-outs leave out one launch of this path, never the path
        const pick_p = if (sh8) k.moe_gateup_sh8_pick else k.moe_gateup_pick;
        const one_p = if (sh8) k.moe_gateup_0_sh8_one else k.moe_gateup_0_one;
        const four_p = if (sh8) k.moe_gateup_0_sh8 else k.moe_gateup_0;
        e.setPipeline(if (one) pick_p else if (gu_two) one_p else four_p);
        bind(e, 0, .{x_in});
        shape(e, 1, .{ rows, D });
        bind(e, 2, .{ w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, w.sh_gate_up.w, w.sh_gate_up.s, w.sh_gate_up.b });
        bind(e, 11, if (one) .{ sc.logits_r, w.bias, sc.pick } else .{ sc.uids, sc.umem, sc.ucount });
        e.setValue(c.swiglu_limit, 14);
        bind(e, 15, .{sc.act});
        if (one) bind(e, 16, .{sc.wts});
        if (one) e.setValue(c.routed_scale, 17);
        e.dispatchThreads(size(32 * rows, N / rps, zs), size(32 * rows, 1, 1));
    }
    if (!on(x, "e_down")) return;
    const down_rps: u32 = if (rows == 1) 2 else 4;
    const pick_d = if (sh8) k.moe_down_sh8_pick else k.moe_down_pick;
    const one_d = if (sh8) k.moe_down_0_sh8_one else k.moe_down_0_one;
    const four_d = if (sh8) k.moe_down_0_sh8 else k.moe_down_0;
    e.setPipeline(if (one) pick_d else if (rows == 1) one_d else four_d);
    bind(e, 0, .{sc.act});
    shape(e, 1, .{ rows, c.topk + 1, N });
    bind(e, 2, .{ w.down.w, w.down.s, w.down.b, w.sh_down.w, w.sh_down.s, w.sh_down.b });
    bind(e, 8, if (one) .{ sc.pick, sc.none, sc.none } else .{ sc.uids, sc.umem, sc.ucount });
    bind(e, 11, .{sc.ye});
    e.dispatchThreads(size(32 * rows, D / down_rps, zs), size(32 * rows, 1, 1));
}

/// By rows: every routed pick's half (this Mac's intermediate rows), down's fp32 partials into `yp`.
fn halfExperts(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Moe, x_in: Ref, rows: u32) void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const D = c.hidden;
    const N: u32 = c.inter[1] - c.inter[0];
    const zs: u32 = rows * c.topk;
    if (on(x, "e_gateup")) {
        e.setPipeline(k.moe_gateup_2h);
        bind(e, 0, .{x_in});
        shape(e, 1, .{ rows, D });
        bind(e, 2, .{ w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, w.sh_gate_up.w, w.sh_gate_up.s, w.sh_gate_up.b, sc.uids, sc.umem, sc.ucount });
        e.setValue(c.swiglu_limit, 14);
        bind(e, 15, .{sc.act});
        e.dispatchThreads(size(32 * rows, N / 4, zs), size(32 * rows, 1, 1));
    }
    if (!on(x, "e_down")) return;
    e.setPipeline(k.moe_down_2h);
    bind(e, 0, .{sc.act});
    shape(e, 1, .{ rows, c.topk, N });
    bind(e, 2, .{ w.down.w, w.down.s, w.down.b, w.sh_down.w, w.sh_down.s, w.sh_down.b, sc.uids, sc.umem, sc.ucount, sc.yp });
    e.dispatchThreads(size(32 * rows, D / 4, zs), size(32 * rows, 1, 1));
}

fn gateUp(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Moe, x_in: Ref, rows: u32, part: u32, group: [3]Ref, zs: u32, act: Ref) void {
    const c = x.c;
    const k = x.k;
    const D = c.hidden;
    const N = c.moe_inter;
    e.setPipeline(if (part == 1) k.shared_gateup else k.moe_gateup_2);
    bind(e, 0, .{x_in});
    shape(e, 1, .{ rows, D });
    bind(e, 2, .{ w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, w.sh_gate_up.w, w.sh_gate_up.s, w.sh_gate_up.b, group[0], group[1], group[2] });
    e.setValue(c.swiglu_limit, 14);
    bind(e, 15, .{act});
    e.dispatchThreads(size(32 * rows, if (part == 1) N else N / 4, zs), size(32 * rows, 1, 1));
}

/// The shared expert at its widths apart from the routed launch (0.6.6 fuses only a 4-bit one): gate/up, SwiGLU, down.
fn sharedRows(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Moe, x_in: Ref, rows: u32) void {
    const c = x.c;
    const sc = x.sc;
    const N = c.moe_inter;
    const p = &x.k.wide.?;
    if (on(x, "s_gateup") and w.sh_gate_up.more == 0) { // gate and up one width: one launch, glm_swiglu's bits
        wide.glu(p, e, w.sh_gate_up, N, x_in, sc.acts, rows, c.swiglu_limit);
    } else if (on(x, "s_gateup")) {
        wide.dense(p, e, w.sh_gate_up, .{ .in = x_in, .ldx = c.hidden, .out = sc.gu, .ldo = 2 * N, .rows = rows });
        e.setPipeline(x.k.swiglu);
        bind(e, 0, .{ sc.gu, sc.acts });
        e.setValue(fwd.Rows{ .rows = @intCast(rows), .width = @intCast(N), .x_stride = @intCast(2 * N), .y_stride = @intCast(N), .eps = c.swiglu_limit }, 2);
        e.dispatchThreads(size(N, rows, 1), size(256, 1, 1));
    }
    if (on(x, "s_down")) wide.dense(p, e, w.sh_down, .{ .in = sc.acts, .ldx = N, .out = sc.ys, .ldo = c.hidden, .rows = rows });
}

/// The routed experts at their widths, each (row, pick) its own slot: gate and up SwiGLU'd into `act`, down into `ye`.
fn routedRows(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Moe, x_in: Ref, rows: u32) void {
    const c = x.c;
    const sc = x.sc;
    const p = &x.k.wide.?;
    const slots = rows * c.topk;
    if (on(x, "e_gateup")) wide.byIds(p, e, .{ .w = w.gate, .up = w.up, .experts = c.experts, .repeat = c.topk, .lim = c.swiglu_limit }, x_in, sc.pick, sc.act, slots);
    if (on(x, "e_down")) wide.byIds(p, e, .{ .w = w.down, .experts = c.experts, .repeat = 1 }, sc.act, sc.pick, sc.ye, slots);
}

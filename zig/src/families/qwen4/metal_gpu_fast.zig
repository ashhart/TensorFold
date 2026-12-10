//! Fast Metal BF16 projection batching, fused HC boundaries, and fused routed EXL3 MoE helpers for Qwen4.
const std = @import("std");
const core = @import("core");
const Bf16Mod = @import("metal_bf16.zig");

fn enabled(g: anytype) bool {
    const M = @TypeOf(g.*).Metal;
    const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4") and @hasDecl(M, "Device") and @hasDecl(M.Device, "tensorUnits");
    return if (has_m4) g.backend.queue.isMetal4() and g.backend.device.tensorUnits() else false;
}

pub fn projectPair(g: anytype, w0: anytype, w1: anytype, x: anytype, y0: anytype, y1: anytype) !bool {
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(@TypeOf(g.*).Metal);
    var p0 = w0.params;
    var p1 = w1.params;
    p0.rows = @intCast(x.rows);
    p1.rows = @intCast(x.rows);
    if (!Bf16.canHandle(p0, x.offset) or !Bf16.canHandle(p1, x.offset)) return false;
    if (y0.rows != x.rows or y0.width != w0.params.n or y1.rows != x.rows or y1.width != w1.params.n) return error.Qwen4ProjectionShape;
    const enc = try g.encoder();
    fast.encode(enc, p0, x.buffer, x.offset, w0.weight, y0.buffer, y0.offset, y0.width, 0, false);
    fast.encode(enc, p1, x.buffer, x.offset, w1.weight, y1.buffer, y1.offset, y1.width, 0, false);
    enc.barrier();
    return true;
}

pub fn projectPacked(g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
    if (!enabled(g)) return false;
    if (try g.nax_q8.encodePacked(g, matrices, x, out)) return true;
    const G = @TypeOf(g.*);
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    if (x.rows == 0 or x.rows > G.projection_rows) return false;
    var total_n: usize = 0;
    for (matrices) |m| {
        if (m.exl3_halves != 0 or !Bf16.canHandle(m.params, x.offset) or m.params.k != @as(c_int, @intCast(x.width))) return false;
        total_n += @intCast(m.params.n);
    }
    if (out.rows != x.rows or out.width != total_n) return error.Qwen4ProjectionShape;
    const enc = try g.encoder();
    var col: usize = 0;
    for (matrices) |m| {
        var p = m.params;
        p.rows = @intCast(x.rows);
        fast.encode(enc, p, x.buffer, x.offset, m.weight, out.buffer, out.offset, out.width, col, false);
        col += @intCast(m.params.n);
    }
    enc.barrier();
    return true;
}

pub fn hcFused(g: anytype, hc: anytype, h: anytype, normed: anytype, low: anytype, mixed: anytype, inject_out: anytype, eps: f32) !bool {
    if (!enabled(g)) return false;
    if (try g.nax_q8.hcFused(g, hc, h, normed, low, mixed, inject_out, eps)) return true;
    const G = @TypeOf(g.*);
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    if (!hc.norm.prepared or h.rows == 0 or h.rows > G.projection_rows) return false;
    if ((h.offset & 7) != 0 or (normed.offset & 15) != 0 or (low.offset & 15) != 0 or (g.c.hidden & 3) != 0) return false;
    if (hc.down.exl3_halves != 0 or hc.up.exl3_halves != 0) return false;
    var down_p = hc.down.params;
    down_p.rows = @intCast(h.rows);
    var up_p = hc.up.params;
    up_p.rows = @intCast(h.rows);
    if (!Bf16.canHandle(down_p, normed.offset) or !Bf16.canHandle(up_p, low.offset)) return false;
    var inj_p: core.weight_only.Params = undefined;
    if (inject_out != null) {
        const iw = hc.inject orelse return error.Qwen4InjectionMissing;
        if (iw.exl3_halves != 0) return false;
        inj_p = iw.params;
        inj_p.rows = @intCast(h.rows);
        if (!Bf16.canHandle(inj_p, normed.offset)) return false;
    }
    const enc = try g.encoder();
    fast.hcNormFused(enc, h.rows, g.c.hidden, g.c.streams, eps, h.buffer, h.offset, hc.norm.buffer, normed.buffer, normed.offset);
    if (inject_out) |inj| {
        fast.encodeHcDownInject(enc, down_p, inj_p, normed.buffer, normed.offset, hc.down.weight, hc.inject.?.weight, low.buffer, low.offset, low.width, inj.buffer, inj.offset, inj.width, @intCast(g.c.streams));
    } else {
        fast.encodeAct(enc, down_p, normed.buffer, normed.offset, hc.down.weight, low.buffer, low.offset, low.width, 0, 1, @intCast(g.c.streams), true);
    }
    fast.hcUpMix(enc, h.rows, g.c.hidden, low.width, g.c.streams, low.buffer, low.offset, hc.up.weight, normed.buffer, normed.offset, mixed.buffer, mixed.offset);
    return true;
}

pub fn embedBroadcast(g: anytype, src: anytype, dst: anytype, hidden: usize, streams: usize) !bool {
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    if ((hidden & 7) != 0 or (src.offset & 15) != 0 or (dst.offset & 15) != 0 or src.rows == 0) return false;
    fast.embedBroadcast(try g.encoder(), src.buffer, src.offset, dst.buffer, dst.offset, src.rows, hidden, streams);
    return true;
}

pub fn hcWritebackNorm(g: anytype, h: anytype, branch: anytype, injection: anytype, next_norm: anytype, eps: f32) !bool {
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const pn = g.pre_normed orelse return false;
    if (!next_norm.prepared or h.rows == 0 or h.rows > g.pre_normed_rows) return false;
    if ((h.offset & 7) != 0 or (branch.offset & 7) != 0 or (g.c.hidden & 3) != 0) return false;
    fast.hcWritebackNorm(
        try g.encoder(),
        h.rows,
        g.c.hidden,
        g.c.streams,
        @intFromBool(g.rounding == .hf),
        eps,
        h.buffer,
        h.offset,
        branch.buffer,
        branch.offset,
        injection.buffer,
        injection.offset,
        next_norm.buffer,
        pn,
    );
    return true;
}

pub fn hcFusedPreNormed(g: anytype, hc: anytype, rows: usize, low: anytype, mixed: anytype, inject_out: anytype) !bool {
    if (!enabled(g)) return false;
    if (try g.nax_q8.hcFusedPreNormed(g, hc, rows, low, mixed, inject_out)) return true;
    const G = @TypeOf(g.*);
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    const pn = g.pre_normed orelse return false;
    if (rows == 0 or rows > g.pre_normed_rows or rows > G.projection_rows or (low.offset & 15) != 0 or (g.c.hidden & 3) != 0) return false;
    if (hc.down.exl3_halves != 0 or hc.up.exl3_halves != 0) return false;
    var down_p = hc.down.params;
    down_p.rows = @intCast(rows);
    var up_p = hc.up.params;
    up_p.rows = @intCast(rows);
    if (!Bf16.canHandle(down_p, 0) or !Bf16.canHandle(up_p, low.offset)) return false;
    var inj_p: core.weight_only.Params = undefined;
    if (inject_out != null) {
        const iw = hc.inject orelse return error.Qwen4InjectionMissing;
        if (iw.exl3_halves != 0) return false;
        inj_p = iw.params;
        inj_p.rows = @intCast(rows);
        if (!Bf16.canHandle(inj_p, 0)) return false;
    }
    const enc = try g.encoder();
    if (inject_out) |inj| {
        fast.encodeHcDownInject(enc, down_p, inj_p, pn, 0, hc.down.weight, hc.inject.?.weight, low.buffer, low.offset, low.width, inj.buffer, inj.offset, inj.width, @intCast(g.c.streams));
    } else {
        fast.encodeAct(enc, down_p, pn, 0, hc.down.weight, low.buffer, low.offset, low.width, 0, 1, @intCast(g.c.streams), true);
    }
    fast.hcUpMix(enc, rows, g.c.hidden, low.width, g.c.streams, low.buffer, low.offset, hc.up.weight, pn, 0, mixed.buffer, mixed.offset);
    return true;
}

pub fn routedFused(
    g: anytype,
    layer: usize,
    router_w: anytype,
    shared_router_w: anytype,
    dense: anytype,
    x: anytype,
    logits: anytype,
    shared_gate: anytype,
    shared_act: anytype,
    shared: anytype,
    picks: anytype,
    weights: anytype,
    y: anytype,
) !bool {
    if (!enabled(g)) return false;
    const G = @TypeOf(g.*);
    if (comptime !@hasDecl(core, "exl3_projection")) return false;
    const exw = if (g.exl3) |*v| v else return false;
    if (comptime !@hasField(@TypeOf(exw.*), "nax_moe")) return false;
    const ex = if (exw.nax_moe) |*nax| nax else return false;
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    if (layer >= ex.layers.items.len or x.rows == 0 or x.rows > ex.max_rows or x.rows > G.projection_rows) return false;
    if (router_w.exl3_halves != 0 or shared_router_w.exl3_halves != 0 or dense.gate.exl3_halves != 0 or dense.up.exl3_halves != 0 or dense.down.exl3_halves != 0) return false;
    var rp = router_w.params;
    var srp = shared_router_w.params;
    var gp = dense.gate.params;
    var up = dense.up.params;
    var dp = dense.down.params;
    rp.rows = @intCast(x.rows);
    srp.rows = @intCast(x.rows);
    gp.rows = @intCast(x.rows);
    up.rows = @intCast(x.rows);
    dp.rows = @intCast(x.rows);
    if (!Bf16.canHandle(rp, x.offset) or !Bf16.canHandle(srp, x.offset) or !Bf16.canHandle(gp, x.offset) or !Bf16.canHandle(up, x.offset) or !Bf16.canHandle(dp, shared_act.offset) or gp.n != up.n or gp.k != up.k) return false;
    const enc = try g.encoder();
    if (x.rows == 1 and g.c.experts <= 256) {
        fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
        fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, true);
        ex.encodeRouteRotGuR1(enc, g, layer, x, logits, picks, weights, false);
        fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
        if (ex.canFusedR1(g, layer, 1)) {
            ex.encodeGuSwigluR1(enc, g, layer, picks, false);
            fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
            ex.encodeDownCombR1(enc, g, layer, shared_gate, shared, picks, weights, y, true);
            return true;
        }
        ex.encodeGu(enc, g, layer, x, picks, true);
        ex.encodeSwigluRot(enc, g, layer, x.rows, picks, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        ex.encodeDown(enc, g, layer, x.rows, picks, true);
        ex.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
        return true;
    }
    fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
    fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, false);
    fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
    if (ex.canRouteBucket(g, layer, x.rows)) {
        ex.encodeRouteBucket(enc, g, x.rows, logits, picks, weights, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        ex.encodeRotGuIn(enc, g, layer, x, picks, true);
        ex.encodeGu(enc, g, layer, x, picks, true);
    } else {
        ex.encodeRoute(enc, g, x.rows, logits, picks, weights, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        ex.encodePreMatmul(enc, g, layer, x, picks, true);
        ex.encodeGu(enc, g, layer, x, picks, true);
    }
    ex.encodeSwigluRot(enc, g, layer, x.rows, picks, true);
    ex.encodeDown(enc, g, layer, x.rows, picks, true);
    ex.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
    return true;
}

pub fn enableQ8(comptime Bf16: type, comptime Q8: type, g: anytype, a: std.mem.Allocator) void {
    if (comptime Bf16 != void) if (g.bf16) |*b| {
        b.enableQ8(a, g.backend.device);
        return;
    };
    if (comptime Q8 != void) if (g.q8 == null) {
        g.q8 = Q8.load(a, g.backend.device);
    };
}

pub fn project(g: anytype, comptime Exl3: type, comptime Bf16: type, comptime Q8: type, comptime Projection: type, w: anytype, x: anytype, y: anytype) !void {
    var p = w.params;
    p.rows = @intCast(x.rows);
    if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
    if (comptime Exl3 != void) if (w.exl3_halves != 0) {
        const exl3 = if (g.exl3) |*v| v else return error.Qwen4RoutedLayer;
        return exl3.project(try g.encoder(), w, x, y);
    };
    if (try g.nax_q8.project(g, w, x, y)) return;
    if (comptime Bf16 != void) if (g.bf16) |*fast| if (Bf16.canHandle(p, x.offset)) {
        fast.encode(try g.encoder(), p, x.buffer, x.offset, w.weight, y.buffer, y.offset, y.width, 0, true);
        return;
    };
    if (comptime Q8 != void) if (g.q8) |*q8| if (p.format == .bf16) {
        if (q8.tryEncodeAct(try g.encoder(), p, x.buffer, x.offset, w.weight, y.buffer, y.offset, y.width, 0, 0, 1, true)) return;
    };
    var from: usize = 0;
    while (from < x.rows) : (from += core.weight_only.max_rows) {
        const n = @min(core.weight_only.max_rows, x.rows - from);
        var sp = p;
        sp.rows = @intCast(n);
        const xs = try x.subRows(from, n);
        const ys = try y.subRows(from, n);
        try g.projection.?.encode(
            try g.encoder(),
            core.weight_only_wide.forRows(g.projection_body, x.rows),
            sp,
            @as(Projection.View, .{ .buffer = xs.buffer, .offset = xs.offset, .len = try xs.bytes() }),
            @as(Projection.View, .{ .buffer = w.weight, .len = w.weight.length() }),
            @as(Projection.View, .{ .buffer = w.scales, .len = w.scales.length() }),
            @as(Projection.View, .{ .buffer = w.biases, .len = w.biases.length() }),
            @as(Projection.View, .{ .buffer = ys.buffer, .offset = ys.offset, .len = try ys.bytes() }),
        );
    }
}

pub fn canFuseRouter(g: anytype, comptime Tfp6: type, rm: anytype, srm: anytype, rows: usize) bool {
    if (comptime Tfp6 == void) return false;
    const t = if (g.tfp6) |*v| v else return false;
    if (rm.params.format != .bf16 or srm.params.format != .bf16) return false;
    if (rm.params.n != 256 or srm.params.n != 1 or rm.params.k != srm.params.k or (rm.params.k & 7) != 0) return false;
    return t.canFuseRouter(rows);
}

pub fn expertsForwardWithRouter(g: anytype, comptime Tfp6: type, layer: usize, rm: anytype, srm: anytype, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
    if (comptime Tfp6 != void) if (g.tfp6) |*v| {
        const rw: Tfp6.FusedRouterWeights = .{
            .w_router = rm.weight,
            .w_router_off = 0,
            .w_shared = srm.weight,
            .w_shared_off = 0,
        };
        return v.forwardWithRouter(g, layer, rw, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
    };
    return error.Qwen4RoutedLayer;
}

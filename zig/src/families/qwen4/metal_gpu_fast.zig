//! Fast Metal BF16 projection batching, fused HC boundaries, and fused routed EXL3 MoE helpers for Qwen4.
const std = @import("std");
const core = @import("core");
const Bf16Mod = @import("metal_bf16.zig");

fn enabled(g: anytype) bool {
    const M = @TypeOf(g.*).Metal;
    const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4") and @hasDecl(M, "Device") and @hasDecl(M.Device, "tensorUnits");
    return if (has_m4) g.backend.metal4_kernels and g.backend.device.tensorUnits() else false;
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

pub fn hcStreamMean(g: anytype, h: anytype, dst: anytype, hidden: usize, streams: usize) !bool {
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    if (h.rows == 0 or hidden == 0 or streams == 0) return false;
    fast.hcStreamMean(try g.encoder(), h.buffer, h.offset, dst.buffer, dst.offset, h.rows, hidden, streams);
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
    if (x.rows == 1 and g.c.experts <= 512) {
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
    const fused_m8 = ex.canFusedM8(g, layer, x.rows);
    const route_bucket = ex.canRouteBucket(g, layer, x.rows);
    var shared_down_done = false;
    fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
    if (route_bucket) {
        fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, true);
        ex.encodeRouteBucket(enc, g, x.rows, logits, picks, weights, false);
        fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
        if (!ex.canGuFused(layer, x.rows)) {
            if (!fused_m8) {
                ex.encodeRotGuIn(enc, g, layer, x, picks, false);
                fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
                shared_down_done = true;
            } else {
                ex.encodeRotGuIn(enc, g, layer, x, picks, true);
            }
        }
    } else {
        fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, false);
        fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
        ex.encodeRoute(enc, g, x.rows, logits, picks, weights, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        shared_down_done = true;
        ex.encodePreMatmul(enc, g, layer, x, picks, true);
    }
    if (fused_m8) {
        ex.encodeGuSwigluM8(enc, g, layer, x.rows, shared_down_done);
        if (!shared_down_done) {
            fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        }
        ex.encodeDownCombM8(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y, true);
        return true;
    }
    ex.encodeGu(enc, g, layer, x, picks, true);
    ex.encodeSwigluRot(enc, g, layer, x.rows, picks, shared_down_done);
    if (!shared_down_done) {
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
    }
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

pub fn MtpGpu(comptime M: type) type {
    return struct {
        table: M.Buffer,
        res_ids: []M.objc.Id,
        pub fn deinit(s: *@This(), a: std.mem.Allocator) void {
            s.table.deinit();
            a.free(s.res_ids);
        }
    };
}

pub fn initMtpExperts(comptime M: type, g: anytype, a: std.mem.Allocator, experts: anytype) !?MtpGpu(M) {
    if (!enabled(g) or g.bf16 == null or experts.len == 0) return null;
    for (experts) |e| {
        if (e.gate.exl3_halves != 0 or e.up.exl3_halves != 0 or e.down.exl3_halves != 0) return null;
        if (e.gate.params.format != .bf16 or e.up.params.format != .bf16 or e.down.params.format != .bf16) return null;
    }
    const descs = try a.alloc(Bf16Mod.MtpExpertDesc, experts.len);
    defer a.free(descs);
    const ids = try a.alloc(M.objc.Id, experts.len * 3);
    errdefer a.free(ids);
    for (experts, 0..) |e, i| {
        descs[i] = .{ .gate = e.gate.weight.gpuAddress(), .up = e.up.weight.gpuAddress(), .down = e.down.weight.gpuAddress() };
        ids[i * 3 + 0] = e.gate.weight.id;
        ids[i * 3 + 1] = e.up.weight.id;
        ids[i * 3 + 2] = e.down.weight.id;
    }
    const tbl = try g.backend.upload(std.mem.sliceAsBytes(descs));
    return .{ .table = tbl, .res_ids = ids };
}

pub fn bf16Argmax(g: anytype, logits: anytype, out: anytype, vocab: usize) !bool {
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    fast.bf16Argmax(try g.encoder(), logits.buffer, logits.offset, out.buffer, out.offset, vocab);
    return true;
}

pub fn mtpMoe(g: anytype, tbl: anytype, x: anytype, logits: anytype, picks: anytype, weights: anytype, acts: anytype, shared: anytype, gate: anytype, out: anytype) !bool {
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const args: Bf16Mod.MtpMoeArgs = .{ .hidden = @intCast(g.c.hidden), .inter = @intCast(g.c.intermediate), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k) };
    fast.mtpMoe(try g.encoder(), x.buffer, x.offset, logits.buffer, logits.offset, tbl.table, tbl.res_ids, picks.buffer, picks.offset, weights.buffer, weights.offset, acts.buffer, acts.offset, shared.buffer, shared.offset, gate.buffer, gate.offset, out.buffer, out.offset, args);
    return true;
}

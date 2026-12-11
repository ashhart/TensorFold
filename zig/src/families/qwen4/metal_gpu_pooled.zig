//! The pooled NVFP4 experts' encodes and the expert cache's GPU gates, for metal_gpu.zig's Gpu (as its methods).
const std = @import("std");
const warm = @import("gpu_warm.zig");
const stages = @import("gpu_stages.zig");
const lat = @import("expert_lat.zig");

/// The host's copy of a tensor: submits and drains the queued work, then opens a new command buffer.
pub fn read(g: anytype, t: anytype, out: []u8) !void {
    const n = try t.bytes();
    if (out.len != n) return error.Qwen4ReadShape;
    try g.submit();
    try g.backend.drain();
    @memcpy(out, t.buffer.contents()[t.offset..][0..n]);
    try g.begin();
}
/// The work so far ends by setting the gate to `reached` and is submitted; a new command buffer opens.
pub fn gateSignal(g: anytype, reached: u64) !@TypeOf(g.gate.?) {
    const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
    if (g.gate == null) {
        g.gate = try g.backend.device.sharedEvent();
        g.early = try g.backend.device.sharedEvent();
        warm.open(@TypeOf(g.*).Metal, g.backend.device, @import("expert_gate.zig").Gate.of(@TypeOf(g.early.?), g.early.?));
    }
    const ev = g.gate.?;
    if (s.encoding) |e| {
        e.end();
        s.encoding = null;
    }
    (s.active orelse return error.MetalCommandMissing).signal(ev, reached);
    warm.end(.idle);
    try s.submit();
    try s.begin();
    stages.cut(.route);
    return ev;
}
/// Ends the command buffer after a layer's early expert pass (TF_QWEN4_EXPERT_SPLIT) and begins the next.
pub fn earlyCut(g: anytype, reached: u64) !void {
    const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
    if (warm.filling()) if (g.early) |ev| {
        if (s.encoding) |e| {
            e.end();
            s.encoding = null;
        }
        (s.active orelse return error.MetalCommandMissing).signal(ev, reached);
    };
    try g.submit();
    lat.early();
    try g.begin();
    stages.cut(.early);
}
/// Where `layer`'s read-ahead prediction goes (`width` ids or logits, the same for every layer).
pub fn aheadPicks(g: anytype, layer: usize, width: usize, rows: usize) !@TypeOf(g.*).ScratchTensor {
    if (rows == 0 or rows > 2) return error.Qwen4RoutedShape;
    if (g.ahead == null) {
        const picks = try g.backend.allocate(g.c.layers * 2 * width * 4);
        errdefer g.backend.release(picks);
        g.ahead = .{ .picks = picks, .told = try g.backend.device.sharedEvent() };
    }
    return .{ .buffer = g.ahead.?.picks, .offset = layer * 2 * width * 4, .rows = rows, .width = width, .kind = .f32 };
}
/// The work so far made a prediction: its event is set to `reached` there.
pub fn aheadCut(g: anytype, reached: u64, own: bool) !void {
    const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
    const ev = (g.ahead orelse return error.Qwen4GateMissing).told;
    if (s.encoding) |e| {
        e.end();
        s.encoding = null;
    }
    (s.active orelse return error.MetalCommandMissing).signal(ev, reached);
    if (!own) return;
    try g.submit();
    lat.ahead();
    try g.begin();
    stages.cut(.ahead);
}
/// See the command session's `sideBySide`.
pub fn side(g: anytype, on: bool) void {
    if (g.backend.commands) |s| s.sideBySide(on);
}
/// The work encoded after this waits until the host sets the gate to `resume_at`.
pub fn gateWait(g: anytype, resume_at: u64) !void {
    const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
    if (s.encoding) |e| {
        e.end();
        s.encoding = null;
    }
    (s.active orelse return error.MetalCommandMissing).waitFor(g.gate orelse return error.Qwen4GateMissing, resume_at);
    stages.cut(.gate);
}
/// Submits and drains the queued work, then opens a new command buffer.
pub fn sync(g: anytype) !void {
    try g.submit();
    try g.backend.drain();
    try g.begin();
}
pub fn moeCombine(g: anytype, ys: anytype, weights: anytype, out: anytype, slots: usize) !void {
    try g.moe.?.encode(try g.encoder(), out.rows, out.width, slots, try @TypeOf(g.*).view(@TypeOf(g.*).MoeKernels.View, ys), try @TypeOf(g.*).view(@TypeOf(g.*).MoeKernels.View, weights), try @TypeOf(g.*).view(@TypeOf(g.*).MoeKernels.View, out));
}
/// fp32 router logits [rows, experts + 1], the shared gate's logit last (bf16 router and gate rows).
pub fn routerLogits(g: anytype, router: anytype, gate: anytype, x: anytype, logits: anytype) !void {
    if (router.params.format != .bf16 or gate.params.format != .bf16 or gate.params.n != 1) return error.Qwen4RouterFormat;
    const experts: usize = @intCast(router.params.n);
    if (x.kind != .bf16 or x.width != router.params.k or logits.kind != .f32 or logits.rows != x.rows or logits.width != experts + 1) return error.Qwen4RoutedShape;
    try g.moe.?.encodeRouter(try g.encoder(), x.rows, x.width, experts, try @TypeOf(g.*).view(@TypeOf(g.*).MoeKernels.View, x), @TypeOf(g.*).raw(@TypeOf(g.*).MoeKernels.View, router.weight), @TypeOf(g.*).raw(@TypeOf(g.*).MoeKernels.View, gate.weight), try @TypeOf(g.*).view(@TypeOf(g.*).MoeKernels.View, logits));
}
/// Picks [rows, topk + 1] (slot topk holds the sentinel id `experts`) and their weights, CUDA route semantics.
pub fn moeRoute(g: anytype, logits: anytype, pick: anytype, weight: anytype, experts: usize, topk: usize) !void {
    if (logits.width != experts + 1 or pick.rows != logits.rows or pick.width != topk + 1 or weight.rows != logits.rows or weight.width != topk + 1) return error.Qwen4RoutedShape;
    try g.nvfp4.?.encodeRoute(try g.encoder(), .{ .buffer = logits.buffer, .offset = logits.offset }, .{ .buffer = pick.buffer, .offset = pick.offset }, .{ .buffer = weight.buffer, .offset = weight.offset }, logits.rows, .{ .experts = @intCast(experts), .topk = @intCast(topk), .ld = @intCast(experts + 1), .has_shared_gate = 1 });
}
/// out[slot] = pool[ids[slot]] . x[slot / repeat]; an unmapped id writes zeros. The map starts at `map_offset`.
pub fn moeExperts(g: anytype, pool: anytype, slot_map: anytype, map_offset: usize, x: anytype, ids: anytype, out: anytype, repeat: usize) !void {
    return g.moeExpertsKeep(pool, slot_map, map_offset, x, ids, out, repeat, false);
}
/// The same; with `keep` an unmapped id leaves its rows of `out` as they are (the expert split's late pass).
pub fn moeExpertsKeep(g: anytype, pool: anytype, slot_map: anytype, map_offset: usize, x: anytype, ids: anytype, out: anytype, repeat: usize, keep: bool) !void {
    const slots = out.rows;
    if (x.kind != .bf16 or out.kind != .bf16 or x.width != pool.k or out.width != pool.n or repeat == 0 or x.rows * repeat < slots or try ids.bytes() < slots * 4) return error.Qwen4RoutedShape;
    const args: @import("metal_moe.zig").ExpertsArgs = .{ .slots = @intCast(slots), .n = @intCast(pool.n), .k = @intCast(pool.k), .group = 64, .repeat = @intCast(repeat), .use_map = 1, .use_gs_buf = 1, .keep = @intFromBool(keep), .w_stride_bytes = pool.w_stride, .s_stride_bytes = pool.s_stride };
    try g.nvfp4.?.encodeExpertsOf(try g.encoder(), .{ .buffer = x.buffer, .offset = x.offset }, .{ .buffer = pool.weight, .offset = pool.w_offset }, .{ .buffer = pool.scales, .offset = pool.s_offset }, .{ .buffer = pool.globals }, .{ .buffer = ids.buffer, .offset = ids.offset }, .{ .buffer = slot_map, .offset = map_offset }, .{ .buffer = out.buffer, .offset = out.offset }, args, true, pool.q2);
}
/// The expert gate and up of 2-bit slots in one dispatch (TF_QWEN4_Q2_WIDE=3, qwen4_q2_experts_wide).
pub fn moeExpertsPair(g: anytype, gate: anytype, up: anytype, slot_map: anytype, map_offset: usize, x: anytype, ids: anytype, gate_out: anytype, up_out: anytype, repeat: usize, keep: bool) !bool {
    const Moe2 = @import("metal_moe.zig");
    if (Moe2.q2Wide() & 3 != 3 or !gate.q2 or !up.q2) return false;
    const slots = gate_out.rows;
    if (slots > 10) return false; // the grouped form's slots
    if (gate.n != up.n or gate.k != up.k or gate.w_stride != up.w_stride or gate.s_stride != up.s_stride or up_out.rows != slots) return false;
    if (x.kind != .bf16 or gate_out.kind != .bf16 or up_out.kind != .bf16 or x.width != gate.k or gate_out.width != gate.n or up_out.width != gate.n or repeat == 0 or x.rows * repeat < slots or try ids.bytes() < slots * 4) return error.Qwen4RoutedShape;
    const args: Moe2.ExpertsArgs = .{ .slots = @intCast(slots), .n = @intCast(gate.n), .k = @intCast(gate.k), .group = 64, .repeat = @intCast(repeat), .use_map = 1, .use_gs_buf = 1, .keep = @intFromBool(keep), .w_stride_bytes = gate.w_stride, .s_stride_bytes = gate.s_stride };
    const K = @TypeOf(g.*).ExpertKernels;
    const xb: K.Buf = .{ .buffer = x.buffer, .offset = x.offset };
    const a: K.Projection = .{ .w = .{ .buffer = gate.weight, .offset = gate.w_offset }, .s = .{ .buffer = gate.scales, .offset = gate.s_offset }, .gs = .{ .buffer = gate.globals }, .out = .{ .buffer = gate_out.buffer, .offset = gate_out.offset } };
    const b: K.Projection = .{ .w = .{ .buffer = up.weight, .offset = up.w_offset }, .s = .{ .buffer = up.scales, .offset = up.s_offset }, .gs = .{ .buffer = up.globals }, .out = .{ .buffer = up_out.buffer, .offset = up_out.offset } };
    if (!K.wideFits(args, xb, a.w, a.s) or !K.wideFits(args, xb, b.w, b.s)) return false;
    const k = &(g.nvfp4 orelse return false);
    if (k.q2 == null) return false;
    k.encodeWide(try g.encoder(), xb, a, b, .{ .buffer = ids.buffer, .offset = ids.offset }, .{ .buffer = slot_map, .offset = map_offset }, args);
    return true;
}
/// out = bf16(fma chain over the topk expert slots, then the shared expert already in `out`).
pub fn moeCombineShared(g: anytype, ys: anytype, weight: anytype, out: anytype, topk: usize) !void {
    if (ys.rows != out.rows * (topk + 1) or ys.width != out.width or weight.rows != out.rows or weight.width != topk + 1) return error.Qwen4RoutedShape;
    try g.nvfp4.?.encodeCombine(try g.encoder(), .{ .buffer = ys.buffer, .offset = ys.offset }, .{ .buffer = weight.buffer, .offset = weight.offset }, .{ .buffer = out.buffer, .offset = out.offset }, out.rows, .{ .hidden = @intCast(out.width), .topk = @intCast(topk), .shared_in_out = 1 });
}

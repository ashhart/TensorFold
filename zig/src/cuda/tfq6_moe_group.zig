//! A window's routed experts grouped by expert: rows that pick one expert share its decode, each in one-row order.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq6 = fmt.tfq6;
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const base = @import("tfq6.zig");
const MoeLayer = @import("tfq6_moe.zig").MoeLayer;
const ActivationWorkspace = @import("tfq6_moe_launch.zig").ActivationWorkspace;

/// A warp lists the window's slots, so rows x top_k is at most 32.
pub fn fits(rows: usize, top_k: u32) bool {
    return rows >= 1 and top_k >= 1 and rows * top_k <= 32;
}

/// launchMoe's arguments; the A16 one-row kernels' path only (no A8, no chunks).
pub fn launch(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    picks: u64,
    pick_stride: u32,
    ey: u64,
    out_slot_stride: u32,
    rows: usize,
    top_k: u32,
    mode: tfq6.MoeActMode,
    param0: f32,
    param1: f32,
    in_f32: bool,
    out_f32: bool,
    workspace: ?ActivationWorkspace,
) !void {
    const bad_shape = l.dims == 0 or l.inter == 0 or l.dims % 128 != 0 or l.inter % 128 != 0;
    const bad_layer = l.prefers_a8 or !l.has_gate or bad_shape;
    const bad_rows = !fits(rows, top_k) or x_stride < l.dims or pick_stride < top_k or out_slot_stride < top_k;
    if (bad_layer or bad_rows) return error.InvalidTfq6Geometry;
    const act = workspace orelse ActivationWorkspace{
        .ptr = (k.moe_act orelse return error.Tfq6ScratchNotReserved).ptr,
        .elements = k.moe_act_floats,
        .fp32 = true,
    };
    const slots: u32 = @intCast(rows * top_k);
    const act_elem: usize = if (act.fp32) 4 else 2;
    const pre_off = std.mem.alignForward(usize, @as(usize, slots) * l.inter * act_elem, 256);
    if (act.ptr == 0 or pre_off + @as(usize, slots) * 2 * l.inter * 4 > act.elements * act_elem) {
        return error.Tfq6ScratchNotReserved;
    }
    const f_in: u32 = @intFromBool(in_f32);
    const flags: u32 = f_in | (@as(u32, @intFromBool(out_f32)) << 1) | (@as(u32, @intFromBool(act.fp32)) << 2);
    const pre = act.ptr + pre_off;
    const xs: u32 = @intCast(x_stride);
    {
        var a: launch_.Args = .{};
        inline for (.{ l.words, l.scales, l.su_sv, l.metas, x, picks, pre }) |v| a.add(v);
        inline for (.{ l.dims, l.inter, l.experts, top_k, pick_stride, xs, slots, flags }) |v| a.add(v);
        const grid: launch_.Dim3 = .{ .x = l.inter >> 7, .y = slots, .z = 2 };
        try launch_.launch(k.moe_gu_group, .{ .grid = grid, .block = .{ .x = 256 } }, stream, &a);
    }
    {
        var a: launch_.Args = .{};
        inline for (.{ l.su_sv, l.metas, picks, pre, act.ptr }) |v| a.add(v);
        inline for (.{ l.inter, l.experts, top_k, pick_stride, @backingInt(mode) }) |v| a.add(v);
        a.add(param0);
        a.add(param1);
        a.add(flags);
        const grid: launch_.Dim3 = .{ .x = l.inter >> 7, .y = slots };
        try launch_.launch(k.moe_gu_finish, .{ .grid = grid, .block = .{ .x = 32 } }, stream, &a);
    }
    var a: launch_.Args = .{};
    inline for (.{ l.words, l.scales, l.su_sv, l.metas, act.ptr, picks, ey }) |v| a.add(v);
    inline for (.{ l.dims, l.inter, l.experts, top_k, pick_stride, out_slot_stride, slots, flags }) |v| a.add(v);
    const grid: launch_.Dim3 = .{ .x = l.dims >> 7, .y = slots };
    try launch_.launch(k.moe_down_group, .{ .grid = grid, .block = .{ .x = 256 } }, stream, &a);
}

/// One-row gate/up as two blocks per row block (tf_tfq6_moe_gu_half), then activation (tf_tfq6_moe_gu_finish).
pub fn launchGuHalf(k: *const base.Kernels, stream: Stream, l: MoeLayer, x: u64, picks: u64, act: u64, pre: u64, slots: u32, top_k: u32, pick_stride: u32, x_stride: usize, mode: tfq6.MoeActMode, param0: f32, param1: f32, flags: u32) !void {
    {
        var a: launch_.Args = .{};
        inline for (.{ l.words, l.scales, l.su_sv, l.metas, x, picks, pre }) |v| a.add(v);
        inline for (.{ l.dims, l.inter, l.experts, top_k, pick_stride, @as(u32, @intCast(x_stride)), flags }) |v| a.add(v);
        try launch_.launch(k.moe_gu_half, .{ .grid = .{ .x = l.inter >> 7, .y = slots, .z = 2 }, .block = .{ .x = 256 } }, stream, &a);
    }
    var a: launch_.Args = .{};
    inline for (.{ l.su_sv, l.metas, picks, pre, act }) |v| a.add(v);
    inline for (.{ l.inter, l.experts, top_k, pick_stride, @backingInt(mode) }) |v| a.add(v);
    a.add(param0);
    a.add(param1);
    a.add(flags);
    try launch_.launch(k.moe_gu_finish, .{ .grid = .{ .x = l.inter >> 7, .y = slots }, .block = .{ .x = 32 } }, stream, &a);
}

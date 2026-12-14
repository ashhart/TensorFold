//! Several streams' routed experts grouped by expert through a plan; each row equals its own one-row launch.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq6 = fmt.tfq6;
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const base = @import("tfq6.zig");
const MoeLayer = @import("tfq6_moe.zig").MoeLayer;
const ActivationWorkspace = @import("tfq6_moe_launch.zig").ActivationWorkspace;

/// Slots a plan lists (the planning block's threads).
pub const max_slots = 512;
/// Bytes a group takes in the plan (Tfq6Group).
const group_bytes = 24;

pub fn fits(rows: usize, top_k: u32) bool {
    return rows >= 1 and top_k >= 1 and rows * top_k <= max_slots;
}

/// Activation floats a window of `slots` slots needs: the SwiGLU rows, gate and up, then the plan and its count.
pub fn floats(slots: usize, inter: usize) usize {
    const pre_off = std.mem.alignForward(usize, slots * inter * 4, 256);
    const plan_off = std.mem.alignForward(usize, pre_off + slots * 2 * inter * 4, 256);
    return (plan_off + max_slots * group_bytes + 16) / 4;
}

/// moe_group.launch's arguments: the plan, gate and up, the SwiGLU finish, down, all in the activation workspace.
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
    workspace: ?ActivationWorkspace,
) !void {
    const bad_shape = l.dims == 0 or l.inter == 0 or l.dims % 128 != 0 or l.inter % 128 != 0;
    const bad_layer = l.prefers_a8 or !l.has_gate or bad_shape;
    const bad_rows = !fits(rows, top_k) or x_stride < l.dims or pick_stride < top_k or out_slot_stride < top_k;
    if (bad_layer or bad_rows) return error.InvalidTfq6Geometry;
    const fs = k.moe_plan orelse return error.Tfq6PlanNotLoaded;
    const act = workspace orelse ActivationWorkspace{
        .ptr = (k.moe_act orelse return error.Tfq6ScratchNotReserved).ptr,
        .elements = k.moe_act_floats,
        .fp32 = true,
    };
    const slots: u32 = @intCast(rows * top_k);
    if (!act.fp32 or act.ptr == 0 or floats(slots, l.inter) > act.elements) return error.Tfq6ScratchNotReserved;
    const pre_off = std.mem.alignForward(usize, @as(usize, slots) * l.inter * 4, 256);
    const plan_off = std.mem.alignForward(usize, pre_off + @as(usize, slots) * 2 * l.inter * 4, 256);
    const pre = act.ptr + pre_off;
    const plan = act.ptr + plan_off;
    const count = plan + max_slots * group_bytes;
    const flags: u32 = 1 << 2; // bf16 rows in and out, fp32 activations
    {
        var a: launch_.Args = .{};
        inline for (.{ picks, slots, top_k, pick_stride, l.experts, plan, count }) |v| a.add(v);
        try launch_.launch(fs.plan, .{ .grid = .{ .x = 1 }, .block = .{ .x = max_slots } }, stream, &a);
    }
    const xs: u32 = @intCast(x_stride);
    {
        var a: launch_.Args = .{};
        inline for (.{ l.words, l.scales, l.su_sv, l.metas, x, plan, count, pre }) |v| a.add(v);
        inline for (.{ l.dims, l.inter, top_k, xs, flags }) |v| a.add(v);
        const grid: launch_.Dim3 = .{ .x = l.inter >> 7, .y = slots, .z = 2 };
        try launch_.launch(fs.gu, .{ .grid = grid, .block = .{ .x = 256 } }, stream, &a);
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
    inline for (.{ l.words, l.scales, l.su_sv, l.metas, act.ptr, plan, count, ey }) |v| a.add(v);
    inline for (.{ l.dims, l.inter, top_k, out_slot_stride, flags }) |v| a.add(v);
    const grid: launch_.Dim3 = .{ .x = l.dims >> 7, .y = slots };
    try launch_.launch(fs.down, .{ .grid = grid, .block = .{ .x = 256 } }, stream, &a);
}

test "a plan fits 64 rows of 8 picks and its workspace holds the plan past the activations" {
    try std.testing.expect(fits(64, 8) and !fits(65, 8) and fits(4, 8));
    const f = floats(512, 640);
    try std.testing.expect(f * 4 >= 512 * 640 * 12 + 512 * group_bytes);
}

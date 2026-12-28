//! Pure SMEM aliasing bounds, launch dispatch planner, and multi-stream grouped-expert plan for TFQ MoE kernels.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq6 = fmt.tfq6;
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const base = @import("tfq6.zig");
const moe = @import("tfq6_moe.zig");
const MoeLayer = moe.MoeLayer;
const ActivationWorkspace = @import("tfq6_moe_launch.zig").ActivationWorkspace;

pub const smem_gu_dedup_u32: usize = 2560;
pub const smem_down_dedup_u32: usize = 2048;
pub const smem_slots_u32: usize = 4;
pub const smem_gu_dedup_bytes: usize = (smem_gu_dedup_u32 + smem_slots_u32) * 4;
pub const smem_down_dedup_bytes: usize = (smem_down_dedup_u32 + smem_slots_u32) * 4;
pub const smem_gu_dedup_yg_u32_off: usize = 2048;
pub const smem_pre64_stage_bytes: usize = 2 * 64 * 144 + 2 * 1024 * 4 + 2 * 64 * 4;
pub const smem_pre64_y_bytes: usize = 64 * 128 * 4;
pub const smem_down_a8_64_bytes: usize = @max(smem_pre64_stage_bytes, smem_pre64_y_bytes) + 64 * 4;

pub const MoeDispatchKind = enum { a8_32_pre, a8_32, smem_dedup, smem_solo, batch_a8, batch_a16, solo };

pub const MoeDispatchPlan = struct {
    kind: MoeDispatchKind,
    tile_bm: u32,
    down_tile_bm: u32,
    act_i8_bytes: usize,
    act_sc_bytes: usize,
    gx_i8_bytes: usize,
    gx_sc_bytes: usize,
    prep_grid_x: u32,
    gu_grid_x: u32,
    down_grid_x: u32,
};

fn quantized(slots: usize, width: usize) [2]usize {
    return .{ std.mem.alignForward(usize, slots * width, 256), std.mem.alignForward(usize, slots * (width >> 7) * 4, 256) };
}

/// The activation room that `slots` pairs' inputs, quantized once ahead for gate and up, and their product take.
pub fn aheadBytes(slots: usize, inter: usize, dims: usize) usize {
    const x = quantized(slots, dims);
    const y = quantized(slots, inter);
    return 2 * (x[0] + x[1]) + y[0] + y[1];
}

pub fn planMoeDispatch(l: moe.MoeLayer, take: usize, top_k: u32, act_bytes: usize, act_fp32: bool, can_batch: bool) MoeDispatchPlan {
    const slots_u: usize = take * @as(usize, top_k);
    const act_i8_b, const act_sc_b = quantized(slots_u, l.inter);
    const gx_i8_b, const gx_sc_b = quantized(slots_u, l.dims);
    const smem_need = aheadBytes(slots_u, l.inter, l.dims);
    const use_a8_32 = l.prefers_a8 and act_fp32 and can_batch and take >= 17 and (act_i8_b + act_sc_b) <= act_bytes;
    const use_smem_dec = l.prefers_a8 and act_fp32 and take >= 1 and take <= 16 and smem_need <= act_bytes;
    const apart = take <= apart_rows and l.inter <= apart_inter;
    const kind: MoeDispatchKind = if (l.prefers_a8) blk: {
        if (use_a8_32) break :blk if (smem_need <= act_bytes) .a8_32_pre else .a8_32;
        if (use_smem_dec) break :blk if (take >= 2 and can_batch and !apart) .smem_dedup else .smem_solo;
        break :blk if (can_batch) .batch_a8 else .solo;
    } else if (can_batch and take >= 5)
        .batch_a16
    else
        .solo;
    const tile_bm: u32 = switch (kind) {
        .a8_32_pre, .a8_32 => 32,
        .smem_dedup => 4,
        .batch_a8 => moe.tile_bm_prefill,
        .batch_a16 => moe.pickTileBm(take, top_k, l.experts),
        .smem_solo, .solo => 1,
    };
    const down_tile_bm: u32 = if ((kind == .a8_32_pre or kind == .a8_32) and take >= 3072) 64 else tile_bm;
    return .{
        .kind = kind,
        .tile_bm = tile_bm,
        .down_tile_bm = down_tile_bm,
        .act_i8_bytes = act_i8_b,
        .act_sc_bytes = act_sc_b,
        .gx_i8_bytes = gx_i8_b,
        .gx_sc_bytes = gx_sc_b,
        .prep_grid_x = ((l.dims >> 7) + 3) / 4,
        .gu_grid_x = l.inter >> 7,
        .down_grid_x = l.dims >> 7,
    };
}

/// Whether a one-row launch's gate and up run side by side in each block: where a GB10's 48 SMs take a block each.
pub fn pairs(inter: usize, slots: usize) bool {
    return (inter >> 7) * slots <= 48;
}

/// Slots a plan lists (the planning block's threads).
pub const max_slots = 512;
/// An A8 window this short, of experts this narrow, runs a slot a block: sharing costs more than it saves.
const apart_rows = 8;
const apart_inter = 1024;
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

test "CUDA TFQ v6: gate and up run side by side for one row of 8 picks at a third of 2,048, and not for four rows or a whole width" {
    try std.testing.expect(pairs(640, 8) and pairs(768, 8) and !pairs(640, 32) and !pairs(2048, 8));
}

test "a plan fits 64 rows of 8 picks and its workspace holds the plan past the activations" {
    try std.testing.expect(fits(64, 8) and !fits(65, 8) and fits(4, 8));
    const f = floats(512, 640);
    try std.testing.expect(f * 4 >= 512 * 640 * 12 + 512 * group_bytes);
}

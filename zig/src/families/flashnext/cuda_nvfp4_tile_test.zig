//! Actual family dispatch keeps the baseline function and ABI unless the prompt opt-in selects that epilogue.
const std = @import("std");
const cuda = @import("cuda");
const tile = @import("cuda_nvfp4_tile.zig");
const Mock = struct {
    var selected: usize = 0;
    var threads: u32 = 0;
    var shared: u32 = 0;
    var args: [14]u64 = undefined;
    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, x: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        selected = @intFromPtr(f.?);
        threads = x;
        shared = sm;
        for (0..14) |i| args[i] = switch (i) {
            0, 3, 4, 7, 8, 9, 10 => @as(*const u64, @ptrCast(@alignCast(params.?[i].?))).*,
            else => @as(*const u32, @ptrCast(@alignCast(params.?[i].?))).*,
        };
        return 0;
    }
    fn function(d: *const cuda.Driver, id: usize) cuda.Function {
        return .{ .d = d, .handle = @ptrFromInt(id) };
    }
};
test "K32 family dispatch: flag off, decode and up-only fallback keep the actual baseline ABI" {
    const t = std.testing;
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Mock.launch;
    var k: struct { nvfp4: cuda.experts.Nvfp4Experts, expert_tile: ?cuda.experts_tile.Tile } = .{ .nvfp4 = undefined, .expert_tile = null };
    k.nvfp4.warps = 4;
    for (&k.nvfp4.fns, 0..) |*f, i| f.* = Mock.function(&driver, i + 1);
    for (&k.nvfp4.fact_fns, 0..) |*f, i| f.* = Mock.function(&driver, i + 21);
    for (&k.nvfp4.fact128_fns, 0..) |*f, i| f.* = Mock.function(&driver, i + 41);
    k.nvfp4.resident = @splat(64);
    const s: cuda.Stream = .{ .d = &driver, .handle = null };
    const layer: cuda.experts.Layer = .{ .format = .nvfp4, .up = 20, .down = 30, .up_scale = 40, .down_scale = 50, .width = 160, .dims = 256, .experts = 6, .limit = 3 };
    const plan: cuda.grouped.Plan = .{ .items = 60, .counts = 70, .members = 80, .rank = 90, .hist = 100 };
    try tile.run(&k, 64, s, .up, .{ .x = 10, .stride = 256, .slots = 3 }, layer, plan, 110, 3, 5);
    try t.expectEqual(@as(usize, 21), Mock.selected);
    const baseline_up = Mock.args;
    try tile.run(&k, 64, s, .down_f32, .{ .x = 10, .stride = 160 }, layer, plan, 110, 3, 5);
    try t.expectEqual(@as(usize, 22), Mock.selected);
    const baseline_down = Mock.args;
    k.expert_tile = .{ .mod = undefined, .fns = .{ Mock.function(&driver, 31), Mock.function(&driver, 32) }, .resident = .{ 64, 64 }, .selection = .up };
    try tile.run(&k, 64, s, .up, .{ .x = 10, .stride = 256, .slots = 3 }, layer, plan, 110, 3, 5);
    try t.expectEqual(@as(usize, 31), Mock.selected);
    try t.expectEqualSlices(u64, &baseline_up, &Mock.args);
    try t.expectEqual(@as(u32, 128), Mock.threads);
    try t.expectEqual(cuda.experts_tile.Tile.shared[0], Mock.shared);
    try tile.run(&k, 64, s, .down_f32, .{ .x = 10, .stride = 160 }, layer, plan, 110, 3, 5);
    try t.expectEqual(@as(usize, 22), Mock.selected);
    try t.expectEqualSlices(u64, &baseline_down, &Mock.args);
    k.expert_tile.?.selection = .both;
    try tile.run(&k, 64, s, .down_f32, .{ .x = 10, .stride = 160 }, layer, plan, 110, 3, 5);
    try t.expectEqual(@as(usize, 32), Mock.selected);
    try t.expectEqualSlices(u64, &baseline_down, &Mock.args);
    try t.expectEqual(cuda.experts_tile.Tile.shared[1], Mock.shared);
    // FACT128 dispatches its own WM=2 entries even when the K32 tile selects both epilogues.
    try tile.run(&k, 128, s, .up, .{ .x = 10, .stride = 256, .slots = 3 }, layer, plan, 110, 3, 5);
    try t.expectEqual(@as(usize, 41), Mock.selected);
    try t.expectEqualSlices(u64, &baseline_up, &Mock.args);
    try t.expectEqual(@as(u32, 256), Mock.threads);
    try t.expectEqual(@as(u32, 51200), Mock.shared);
    try tile.run(&k, 128, s, .down_f32, .{ .x = 10, .stride = 160 }, layer, plan, 110, 3, 5);
    try t.expectEqual(@as(usize, 42), Mock.selected);
    try t.expectEqualSlices(u64, &baseline_down, &Mock.args);
    try t.expectEqual(@as(u32, 256), Mock.threads);
    try t.expectEqual(@as(u32, 41984), Mock.shared);
    // decode, 5 blocks on 256 warps: half (fns[6]) at 3 items, classic at 30 (one wave), waves (fns[4]) at 60
    for ([_]usize{ 3, 30, 60 }, [_]usize{ 7, 1, 5 }) |items, id| {
        try tile.run(&k, 16, s, .up, .{ .x = 10, .stride = 256, .slots = 3 }, layer, plan, 110, items, 5);
        try t.expectEqual(id, Mock.selected);
        try t.expectEqualSlices(u64, &baseline_up, &Mock.args);
        try t.expectEqual(@as(u32, 128), Mock.threads);
        try t.expectEqual(@as(u32, 0), Mock.shared);
    }
}

test "FACT_ROWS 128 alone widens prompt plan items; legacy thresholds and decode stay unchanged" {
    const cuda_batch_kernels = @import("cuda_batch_kernels.zig").NS(@import("cuda_shape.zig").flashnext);
    const MockForms = struct { forms: cuda_batch_kernels.Forms };
    var k: MockForms = .{ .forms = .{} };
    try std.testing.expectEqual(@as(usize, 16), tile.size(&k, 63));
    try std.testing.expectEqual(@as(usize, 64), tile.size(&k, 64));
    try std.testing.expectEqual(@as(usize, 64), tile.size(&k, 8192));
    k.forms.fact_rows = 128;
    try std.testing.expectEqual(@as(usize, 16), tile.size(&k, 63));
    try std.testing.expectEqual(@as(usize, 128), tile.size(&k, 64));
    try std.testing.expectEqual(@as(usize, 128), tile.size(&k, 127));
    try std.testing.expectEqual(@as(usize, 128), tile.size(&k, 128));
    try std.testing.expectEqual(@as(usize, 128), tile.size(&k, 8192));
    k.forms.fact_rows = 32;
    try std.testing.expectEqual(@as(usize, 16), tile.size(&k, 31));
    try std.testing.expectEqual(@as(usize, 64), tile.size(&k, 32));
    k.forms.fact_rows = std.math.maxInt(usize);
    try std.testing.expectEqual(@as(usize, 16), tile.size(&k, 8192));
}

const Seen = struct {
    var ids: [4]usize = undefined;
    var n: usize = 0;
    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        ids[n] = @intFromPtr(f.?);
        n += 1;
        return 0;
    }
};

test "W4A4 dispatch: loaded prompt tiles with enough rows quantize then multiply; up_only keeps down on FACT128" {
    const t = std.testing;
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Seen.launch;
    var k: struct {
        nvfp4: cuda.experts.Nvfp4Experts,
        expert_tile: ?cuda.experts_tile.Tile,
        w4a4: ?cuda.nvfp4_w4a4.W4a4,
        forms: struct { w4a4_up_only: bool = false } = .{},
    } = .{ .nvfp4 = undefined, .expert_tile = null, .w4a4 = null };
    k.nvfp4.warps = 4;
    for (&k.nvfp4.fact128_fns, 0..) |*f, i| f.* = Mock.function(&driver, i + 41);
    const s: cuda.Stream = .{ .d = &driver, .handle = null };
    const layer: cuda.experts.Layer = .{ .format = .nvfp4, .up = 20, .down = 30, .up_scale = 40, .down_scale = 50, .width = 192, .dims = 256, .experts = 6, .limit = 3 };
    const plan: cuda.grouped.Plan = .{ .items = 60, .counts = 70, .members = 80, .rank = 90, .hist = 100 };
    const up_in: cuda.experts.Rows = .{ .x = 10, .stride = 256, .slots = 3 };
    const down_in: cuda.experts.Rows = .{ .x = 10, .stride = 192 };
    // not loaded: FACT128
    Seen.n = 0;
    try tile.runRows(&k, 128, s, .up, up_in, layer, plan, 110, 3, 5, 100);
    try t.expectEqualSlices(usize, &.{41}, Seen.ids[0..Seen.n]);
    k.w4a4 = .{
        .mod = undefined,
        .quant = Mock.function(&driver, 101),
        .fns = .{ Mock.function(&driver, 102), Mock.function(&driver, 103) },
        .codes = .{ .d = &driver, .ptr = 0x1000, .len = 1 << 30 },
        .scales = .{ .d = &driver, .ptr = 0x2000, .len = 1 << 30 },
        .inv_g = .{ .d = &driver, .ptr = 0x3000, .len = 1 << 30 },
    };
    Seen.n = 0;
    try tile.runRows(&k, 128, s, .up, up_in, layer, plan, 110, 3, 5, 100);
    try tile.runRows(&k, 64, s, .down_f32, down_in, layer, plan, 110, 3, 5, 300);
    try t.expectEqualSlices(usize, &.{ 101, 102, 101, 103 }, Seen.ids[0..Seen.n]);
    // w4a4_up_only restricts W4A4 to gate+up SwiGLU and keeps down_f32 on FACT128
    k.forms.w4a4_up_only = true;
    Seen.n = 0;
    try tile.runRows(&k, 128, s, .up, up_in, layer, plan, 110, 3, 5, 100);
    try tile.runRows(&k, 128, s, .down_f32, down_in, layer, plan, 110, 3, 5, 300);
    try t.expectEqualSlices(usize, &.{ 101, 102, 42 }, Seen.ids[0..Seen.n]);
    k.forms.w4a4_up_only = false;
    // decode form, too few rows, and unaligned width fall back to FACT128
    Seen.n = 0;
    try tile.runRows(&k, 128, s, .up, up_in, layer, plan, 110, 3, 5, 31);
    var odd = layer;
    odd.width = 160; // down's 160 inputs are 2.5 steps
    try tile.runRows(&k, 128, s, .down_f32, down_in, odd, plan, 110, 3, 5, 300);
    try t.expectEqualSlices(usize, &.{ 41, 42 }, Seen.ids[0..Seen.n]);
}

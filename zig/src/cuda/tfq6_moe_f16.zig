//! A TFQ v6 layer's experts on FP16 inputs: rows that pick one expert share its decode, each summed in one order.
const std = @import("std");
const base = @import("tfq6.zig");
const moe = @import("tfq6_moe.zig");
const tfq6 = @import("tfq3_format.zig").tfq6;
const launch = @import("launch.zig");
const Function = @import("module.zig").Function;
const Module = @import("module.zig").Module;
const Stream = @import("stream.zig").Stream;
const ActivationWorkspace = @import("tfq6_moe_launch.zig").ActivationWorkspace;

/// Slots of one expert a tile takes: a decode window's, and a prompt's.
pub const tiles = [2]u32{ 16, 64 };

pub const Fns = struct {
    gu: [2]Function,
    down: [2]Function,

    pub fn load(mod: *Module) !Fns {
        return .{
            .gu = .{ try mod.function("tf_tfq6_moe_gu_f16_16"), try mod.function("tf_tfq6_moe_gu_f16_64") },
            .down = .{ try mod.function("tf_tfq6_moe_down_f16_16"), try mod.function("tf_tfq6_moe_down_f16_64") },
        };
    }
};

/// launchMoe for a layer whose inputs are rounded to FP16; its arguments are checked there.
pub fn run(k: *const base.Kernels, s: Stream, l: moe.MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, mode: tfq6.MoeActMode, p0: f32, p1: f32, in_f32: bool, out_f32: bool, act: ActivationWorkspace) !void {
    const fns = k.moe_f16 orelse return error.BuiltWithoutKernels;
    const bucket = k.moe_batch orelse return error.Tfq6ScratchNotReserved;
    if (l.prefers_a8 or l.experts > moe.max_batch_experts) return error.InvalidTfq6Geometry;
    const held = act.elements * @as(usize, if (act.fp32) 2 else 1) / (@as(usize, top_k) * l.inter); // rows of halves
    const most = @min(held, k.moe_batch_slots / top_k);
    if (most == 0) return error.Tfq6ScratchNotReserved;
    if (rows > most and x_stride % 4 != 0) return error.Tfq6UnalignedChunkStride; // x moves four values at a time
    const slots = bucket.ptr + try moe.tilesRegionBytes(k.moe_batch_slots);
    var done: usize = 0;
    while (done < rows) : (done += most) {
        const take: u32 = @intCast(@min(rows - done, most));
        const at: usize = @intFromBool(take > tiles[0]); // a row picks an expert once: no tile of 16 overflows at 16 rows
        const count = try moe.maxTiles(take, top_k, l.experts, tiles[at]);
        try moe.launchBucketTokens(k, s, picks + done * pick_stride * 4, bucket.ptr, slots, take, top_k, pick_stride, l.experts, tiles[at], count);
        var g: launch.Args = .{};
        inline for (.{ l.words, l.scales, l.su_sv, l.metas, x + done * x_stride * @as(usize, if (in_f32) 4 else 2), bucket.ptr, slots, act.ptr, l.dims, l.inter, l.experts, top_k, @as(u32, @intCast(x_stride)), @as(u32, @backingInt(mode)), p0, p1, @as(u32, @intFromBool(in_f32)) }) |v| g.add(v);
        try launch.launch(fns.gu[at], .{ .grid = .{ .x = l.inter / 128, .y = count }, .block = .{ .x = if (at == 0) 512 else 256 } }, s, &g);
        var d: launch.Args = .{};
        inline for (.{ l.words, l.scales, l.su_sv, l.metas, act.ptr, bucket.ptr, slots, ey + done * out_slot_stride * l.dims * @as(usize, if (out_f32) 4 else 2), l.dims, l.inter, l.experts, top_k, out_slot_stride, @as(u32, @intFromBool(out_f32)) }) |v| d.add(v);
        try launch.launch(fns.down[at], .{ .grid = .{ .x = l.dims / 128, .y = count }, .block = .{ .x = 256 } }, s, &d);
    }
}

test "CUDA TFQ v6: experts on FP16 inputs, up to 16 rows take 16-slot tiles, more 64, in runs of what the scratch holds" {
    const t = std.testing;
    const driver = @import("driver.zig");
    const abi = @import("abi.zig");
    const Device = struct {
        const Seen = struct { f: usize, x: c_uint, y: c_uint, block: c_uint, from: u64, to: u64 };
        var seen: std.ArrayList(Seen) = .empty;
        fn launched(f: abi.Function, x: c_uint, y: c_uint, _: c_uint, block: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const at = struct {
                fn of(p: ?*anyopaque) u64 {
                    return std.mem.bytesToValue(u64, @as([*]const u8, @ptrCast(p.?))[0..8]);
                }
            }.of;
            const id = @intFromPtr(f.?) / 16;
            seen.append(t.allocator, .{ .f = id, .x = x, .y = y, .block = block, .from = at(params.?[if (id == 1) 0 else 4]), .to = at(params.?[if (id == 1) 1 else 7]) }) catch return abi.error_not_ready;
            return abi.success;
        }
    };
    defer Device.seen.deinit(t.allocator);
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Device.launched;
    const at = struct {
        fn f(drv: *driver.Driver, n: usize) Function {
            return .{ .d = drv, .handle = @ptrFromInt(16 * n) };
        }
    }.f;
    var k: base.Kernels = undefined;
    k.d = &d;
    k.moe_bucket = at(&d, 1);
    k.moe_f16 = .{ .gu = .{ at(&d, 2), at(&d, 3) }, .down = .{ at(&d, 4), at(&d, 5) } };
    k.moe_batch = .{ .d = &d, .ptr = 0x10000, .len = 0 };
    k.moe_batch_slots = 8 * 2048;
    var l: moe.MoeLayer = .{ .words = 1, .scales = 1, .su_sv = 1, .metas = 1, .dims = 6144, .inter = 768, .experts = 256, .fp16 = true };
    const act: ActivationWorkspace = .{ .ptr = 0x20000, .elements = 8 * 2048 * 768 / 2, .fp32 = true };
    for ([_]usize{ 1, 16, 17, 2049 }, [_]usize{ 1, 1, 1, 2 }) |rows, runs| {
        Device.seen.clearRetainingCapacity();
        try run(&k, .{ .d = &d, .handle = null }, l, 0x1000, 6144, 0x2000, 8, 0x3000, 8, rows, 8, .swiglu_clamp, 0, 0, false, true, act);
        try t.expectEqual(3 * runs, Device.seen.items.len);
        for (0..runs) |i| {
            const take: u32 = @intCast(@min(rows - i * 2048, 2048));
            const few = take <= 16;
            const count = try moe.maxTiles(take, 8, 256, if (few) 16 else 64);
            const plan, const gu, const down = Device.seen.items[3 * i ..][0..3].*;
            try t.expectEqual(Device.Seen{ .f = 1, .x = 1, .y = 1, .block = 256, .from = 0x2000 + i * 2048 * 32, .to = 0x10000 }, plan);
            try t.expectEqual(Device.Seen{ .f = if (few) 2 else 3, .x = 6, .y = count, .block = if (few) 512 else 256, .from = 0x1000 + i * 2048 * 6144 * 2, .to = 0x20000 }, gu);
            try t.expectEqual(Device.Seen{ .f = if (few) 4 else 5, .x = 48, .y = count, .block = 256, .from = 0x20000, .to = 0x3000 + i * 2048 * 8 * 6144 * 4 }, down);
        }
    }
    l.prefers_a8 = true;
    try t.expectError(error.InvalidTfq6Geometry, run(&k, .{ .d = &d, .handle = null }, l, 0x1000, 6144, 0x2000, 8, 0x3000, 8, 1, 8, .swiglu_clamp, 0, 0, false, true, act));
    k.moe_batch = null;
    try t.expectError(error.Tfq6ScratchNotReserved, run(&k, .{ .d = &d, .handle = null }, l, 0x1000, 6144, 0x2000, 8, 0x3000, 8, 1, 8, .swiglu_clamp, 0, 0, false, true, act));
}

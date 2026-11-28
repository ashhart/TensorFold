//! Record the scalar TFQ3 launcher ABI, including TP signs and the guarded decoder-resume flag.
const std = @import("std");
const tf = @import("tfq3.zig");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;
const t = std.testing;

const Trace = struct {
    var calls: usize = 0;
    var fail: usize = 0;
    var tags: [3]usize = undefined;
    var values: [3][15]u64 = undefined;

    fn launch(f: abi.Function, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const tag = @intFromPtr(f);
        std.debug.assert(calls < 3);
        tags[calls] = tag;
        const widths: []const u8 = if (tag == 1) &.{ 8, 8, 4, 4 } else &.{ 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4 };
        for (widths, 0..) |width, i| {
            const p: [*]const u8 = @ptrCast(params.?[i].?);
            values[calls][i] = if (width == 8) std.mem.readInt(u64, p[0..8], .little) else std.mem.readInt(u32, p[0..4], .little);
        }
        calls += 1;
        return if (calls == fail) abi.error_not_ready else abi.success;
    }
};

fn function(d: *const Driver, tag: usize) Function {
    return .{ .d = d, .handle = @ptrFromInt(tag) };
}

fn run(offset: u32, softcap: bool, fail: usize) !void {
    var d: Driver = undefined;
    d.api.cuLaunchKernel = Trace.launch;
    var kernels: tf.Kernels = undefined;
    kernels.fwht_x = function(&d, 1);
    kernels.moe_gu = function(&d, 2);
    kernels.moe_down = function(&d, 3);
    kernels.moe_gu_softcap = function(&d, 4);
    kernels.xrot = .{ .d = &d, .ptr = 0x100000001, .len = 512 };
    kernels.xrot_elems = 256;
    kernels.act_rot = .{ .d = &d, .ptr = 0x200000002, .len = 512 };
    kernels.act_rot_elems = 256;
    const layer: tf.MoeLayer = .{ .weights = 0x300000003, .scales = 0x400000004, .metas = 0x500000005, .tables = 0x600000006, .experts = 3, .dims = 256, .inter = 128, .inter_offset = offset };
    const stream = @import("stream.zig").Stream{ .d = &d, .handle = null };
    Trace.calls = 0;
    Trace.fail = fail;
    const result = if (softcap)
        kernels.moeSoftcap(stream, layer, 0x700000007, 256, 0x800000008, 3, 0x900000009, 3, 1, 2, 7, 7, true)
    else
        kernels.moe(stream, layer, 0x700000007, 256, 0x800000008, 3, 0x900000009, 3, 1, 2, 7, 0, true);
    if (fail != 0) {
        try t.expectError(error.NotReady, result);
        try t.expectEqual(fail, Trace.calls);
        return;
    }
    try result;
    try t.expectEqual(@as(usize, 3), Trace.calls);
    try t.expectEqualSlices(usize, &.{ 1, if (softcap) 4 else 2, 3 }, &Trace.tags);
    try t.expectEqual(@as(u64, offset), Trace.values[1][14]);
    try t.expectEqual(@as(u64, @intFromBool(offset != 0)), Trace.values[2][14]);
    try t.expectEqual(layer.weights, Trace.values[1][0]);
    try t.expectEqual(layer.weights, Trace.values[2][0]);
    try t.expectEqual(layer.metas, Trace.values[2][2]);
}

test "CUDA TFQ3: TP scalar launches pass global signs and enable decoder resume only for a nonzero cut" {
    for ([_]u32{ 0, 128, 1536 }) |offset| for ([_]bool{ false, true }) |softcap| try run(offset, softcap, 0);
}

test "CUDA TFQ3: TP scalar launch failures propagate before subsequent kernels" {
    for (1..4) |fail| try run(128, false, fail);
}

//! Host checks for Qwen27 opt-in inline sums pipeline selection and schedule validation.
const std = @import("std");
const mtl = @import("metal");
const quant = @import("src/families/qwen27/quant_gpu.zig");
const lane_projection = @import("src/core/lane_projection.zig");
const affine = @import("src/core/affine4_lane.zig");
const projection = @import("src/families/qwen27/projection.zig");
const a = std.testing.allocator;
const t = std.testing;

fn matrix(r: *mtl.Record, n: u32) projection.Linear {
    return .{ .words = .{ .buffer = r.virtual() }, .pairs = .{ .buffer = r.virtual() }, .n = n, .k = 5120, .tile = 32, .slices = 1 };
}

test "qwen27 quant: prepared inline sums reject malformed schedules before allocation" {
    const weights: [32 * 64]u16 = @splat(0x3f80);
    var prepared = try affine.cpu.prepare(a, &weights, 32, 64);
    defer prepared.deinit();
    var r: mtl.Record = .{};
    const order = try lane_projection.RegOrder.init(r.device());
    defer order.deinit();
    for ([_]bool{ false, true }) |enabled| for ([_]usize{ 0, 33, std.math.maxInt(usize) }) |sk| {
        try t.expectError(error.InvalidSchedule, affine.Adapter.initWithInlineSums(a, r.device(), prepared, sk, order, enabled));
        try t.expectEqual(@as(usize, 0), r.live_bytes);
        try t.expectEqual(@as(usize, 0), r.count);
    };
}

test "qwen27 quant: inline sums select fitting Q4 decode pipelines only with the switch on" {
    for ([_]bool{ false, true }) |enabled| {
        for ([_]u8{ 4, 5, 6 }) |bits| {
            var r: mtl.Record = .{};
            var k = quant.Kernels{ .allocator = a, .device = r.device(), .inline_sums = enabled };
            defer k.deinit();
            var p = matrix(&r, 5120);
            p.bits = bits;
            p.slices = 8;
            for ([_]u32{ 17408, 25600 }) |width| {
                p.k = width;
                try k.prepareDecode(p);
                const key = quant.Key{
                    .kind = .projection,
                    .n = p.n,
                    .k = p.k,
                    .bits = bits,
                    .slices = p.slices,
                    .inline_sums = enabled and bits == 4 and width == 17408,
                };
                try t.expectEqual(key.inline_sums, k.lanes.get(key).?.inline_sums);
            }
        }
    }
}

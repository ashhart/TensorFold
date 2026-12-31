//! Host regressions for batch-invariant shape-only TFQ v6 A8 Split-K dispatch.
const std = @import("std");
const base = @import("tfq6.zig");

test "CUDA TFQ v6: pickSplitKShape is batch-invariant and matches tfq5 shape split" {
    const tfq5 = @import("tfq5.zig");
    const cases = [_][3]u32{
        .{ 0, 14336, 1 },
        .{ 64, 14336, 1 },
        .{ 4096, 128, 1 },
        .{ 128, 1024, 8 },
        .{ 1024, 1024, 8 },
        .{ 4096, 14336, 4 },
        .{ 8192, 14336, 2 },
        .{ 14336, 4096, 2 },
        .{ 16384, 4096, 1 },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c[2], base.pickSplitKShape(c[0], c[1]));
        try std.testing.expectEqual(base.pickSplitK(c[0], c[1], 1), base.pickSplitKShape(c[0], c[1]));
        try std.testing.expectEqual(tfq5.pickSplitK(c[0], c[1]), base.pickSplitKShape(c[0], c[1]));
    }
}

test "CUDA TFQ v6: matvecDecodeA8FromQuant and groupA8 keep one shape-only split_k across rows 1..8" {
    const driver = @import("driver.zig");
    const abi = @import("abi.zig");
    const Module = @import("module.zig");
    const Stream = @import("stream.zig").Stream;
    const Device = struct {
        const Seen = struct { f: usize, x: c_uint, y: c_uint, z: c_uint };
        var seen: std.ArrayList(Seen) = .empty;
        fn launch(f: abi.Function, x: c_uint, y: c_uint, z: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            seen.append(std.testing.allocator, .{ .f = @intFromPtr(f.?), .x = x, .y = y, .z = z }) catch return abi.error_not_ready;
            return abi.success;
        }
    };
    defer Device.seen.deinit(std.testing.allocator);
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Device.launch;
    const at = struct {
        fn f(drv: *driver.Driver, id: usize) Module.Function {
            return .{ .d = drv, .handle = @ptrFromInt(16 * id) };
        }
    }.f;
    var k: base.Kernels = undefined;
    k.d = &d;
    k.fwht_a8 = at(&d, 1);
    k.reduce_sv = at(&d, 2);
    k.decode_a8 = @splat(at(&d, 3));
    const mem = @import("memory.zig").DeviceBuffer;
    k.x_i8 = mem{ .d = &d, .ptr = 0x10000, .len = 8 * 14336 };
    k.x_sc = mem{ .d = &d, .ptr = 0x20000, .len = 8 * 112 * 4 };
    k.partials = mem{ .d = &d, .ptr = 0x30000, .len = 8 * 4096 * 4 * 4 };
    k.x_i8_elems = 8 * 14336;
    k.partials_floats = 8 * 4096 * 4;
    const s: Stream = .{ .d = &d, .handle = null };
    const w: base.DenseWeight = .{
        .words = 0x100,
        .scales = 0x200,
        .su = 0x300,
        .sv = 0x400,
        .n = 4096,
        .k = 14336,
        .rate_x2 = 8,
        .flags = @import("tfq3_format.zig").tfq6.flag_a8_hadamard,
    };
    const group = [_]base.GroupProj{.{ .w = w, .out = 0x2000, .ldo = 4096 }};
    for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |rows| {
        Device.seen.clearRetainingCapacity();
        try k.matvecDecodeA8FromQuant(s, w, 0x10000, 0x20000, 0x2000, 4096, rows, 0, false);
        try std.testing.expectEqual(@as(usize, 2), Device.seen.items.len);
        try std.testing.expectEqual(@as(usize, 48), Device.seen.items[0].f);
        try std.testing.expectEqual(@as(c_uint, 4), Device.seen.items[0].y);
        try std.testing.expectEqual(@as(c_uint, @intCast(rows)), Device.seen.items[0].z);
        try std.testing.expectEqual(@as(usize, 32), Device.seen.items[1].f);

        Device.seen.clearRetainingCapacity();
        try k.runGroupA8(s, &group, 0x1000, 14336, rows, 0, 0, false, false, false);
        try std.testing.expectEqual(@as(usize, 3), Device.seen.items.len);
        try std.testing.expectEqual(@as(usize, 16), Device.seen.items[0].f);
        try std.testing.expectEqual(@as(usize, 48), Device.seen.items[1].f);
        try std.testing.expectEqual(@as(c_uint, 4), Device.seen.items[1].y);
        try std.testing.expectEqual(@as(usize, 32), Device.seen.items[2].f);
    }
    k.partials_floats = 8 * 4096 * 4 - 1;
    try std.testing.expectError(error.Tfq6ScratchNotReserved, k.matvecDecodeA8FromQuant(s, w, 0x10000, 0x20000, 0x2000, 4096, 8, 0, false));
}

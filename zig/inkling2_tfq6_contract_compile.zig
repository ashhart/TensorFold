const std = @import("std");
const mtl = @import("metal");
const ct = @import("core").contract;
pub const spec = ct.spec;
pub const gates = ct.gates;
pub const register = ct.register;
pub const limits = ct.limits;
pub const reference_threads = ct.reference_threads;
pub const rows = ct.rows;
pub const inkling2_metal_host = @import("src/families/inkling2/metal/metal.zig");
export fn checkTfq6(device_id: *anyopaque, queue_id: *anyopaque) void {
    const a = std.heap.page_allocator;
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(a);
    var suite = @import("tests/contract/metal_inkling2_tfq6.zig").Suite{
        .a = a,
        .device = .{ .id = @ptrCast(@alignCast(device_id)) },
        .queue = .{ .id = @ptrCast(@alignCast(queue_id)) },
        .kernels = &kernels,
    };
    defer suite.deinit();
    suite.collect(null) catch return;
    for (suite.probes.items) |probe| {
        if (!(probe.prepare(.{ .rows = 17, .n = 128, .k = 256 }, .nonfinite, 7) catch return)) return;
        probe.run() catch return;
        const want = a.alloc(f64, probe.count()) catch return;
        defer a.free(want);
        const mag = a.alloc(f64, probe.count()) catch return;
        defer a.free(mag);
        probe.reference(want, mag) catch return;
    }
}

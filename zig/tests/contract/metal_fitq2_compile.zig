//! Force semantic checking of the FITQ 2.0 device probes on a host that cannot link or execute Metal.
const std = @import("std");
const M = @import("metal");
const plan = @import("fitq2_plan");
pub export fn fitq2ContractCompile() void {
    comptime std.debug.assert(M.fitq2_plan.Desc == plan.Desc);
    comptime std.debug.assert(@sizeOf(plan.Desc) == 64);
    comptime std.debug.assert(@sizeOf(plan.Call) == 32);
    comptime std.debug.assert(@sizeOf(plan.RotCall) == 16);
    comptime std.debug.assert(@sizeOf(plan.MixCall) == 16);
    const device = M.Device.init() catch return;
    defer device.deinit();
    const queue = device.queue() catch return;
    defer queue.deinit();
    _ = @import("metal_fitq2.zig").run(std.heap.page_allocator, device, queue, null) catch return;
}

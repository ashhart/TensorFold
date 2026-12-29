//! Force semantic checking of the FITQ 2.0 Metal contract suite on hosts without Metal.
const std = @import("std");
const M = @import("metal");
const g = @import("contract").gates;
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
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(std.heap.page_allocator);
    const suite = @import("metal_fitq2.zig").Suite.create(std.heap.page_allocator, device, queue, &list, null) catch return;
    defer suite.destroy();
}

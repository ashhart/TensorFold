//! Force semantic checking of the device probes on a host that cannot link or execute Metal.
const std = @import("std");
const M = @import("metal");
const core_fitq = @import("tensorfold").fitq;
const plan = @import("fitq_plan");
pub export fn fitqContractCompile() void {
    comptime std.debug.assert(core_fitq.Record == plan.format.Record);
    const device = M.Device.init() catch return;
    defer device.deinit();
    const queue = device.queue() catch return;
    defer queue.deinit();
    @import("metal_fitq.zig").run(std.heap.page_allocator, device, queue, null) catch return;
    @import("metal_fitq2_moe.zig").run(std.heap.page_allocator, device, queue, null) catch return;
}

//! Force semantic checking of the device probes on a host that cannot link or execute Metal.
const std = @import("std");
const M = @import("metal");
pub export fn fitqContractCompile() void {
    const device = M.Device.init() catch return;
    defer device.deinit();
    const queue = device.queue() catch return;
    defer queue.deinit();
    @import("metal_fitq.zig").run(std.heap.page_allocator, device, queue, null) catch return;
}

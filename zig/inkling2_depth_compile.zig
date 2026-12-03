//! Compile-only exercise of the real GPU probes; no function here is installed or executed.
const std = @import("std");
const mtl = @import("metal");
const core_contract = @import("core").contract;
pub const spec = core_contract.spec;
pub const gates = core_contract.gates;
pub const rows = core_contract.rows;
pub const register = core_contract.register;
const depth = @import("tests/contract/metal_inkling2_depth.zig");
pub const inkling2_metal_host = struct {
    pub const attention = @import("src/families/inkling2/metal/attention.zig");
};
export fn checkInklingDepth(device_id: *anyopaque, queue_id: *anyopaque) void {
    const device = mtl.Device{ .id = @ptrCast(@alignCast(device_id)) };
    const queue = mtl.Queue{ .id = @ptrCast(@alignCast(queue_id)) };
    const a = std.heap.page_allocator;
    var kernels: std.ArrayList(@import("contract").gates.Kernel) = .empty;
    defer kernels.deinit(a);
    var suite = depth.Suite{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer suite.deinit();
    suite.collect("depth") catch return;
    for (suite.probes.items) |probe| {
        if (!(probe.prepare(.{ .rows = 1, .n = 3072, .k = 16385 }, .random, 123) catch return)) return;
        probe.run() catch return;
        _ = probe.replaced() catch return;
        _ = probe.check(.nonfinite) catch return;
    }
}

export fn checkInklingForward() usize {
    return @intFromPtr(&@import("src/families/inkling2/metal/forward.zig").runShared);
}

//! Analyze both actual serving and direct-reference Metal call bodies, never execute them here.
const std = @import("std");
const mtl = @import("metal");
const g = @import("contract").gates;
export fn tf_inkling2_exlr8_metal_contract(device: *mtl.Device, queue: *mtl.Queue) void {
    const a = std.heap.page_allocator;
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    const suite = @import("probe").Metal.Suite.create(a, .{ .device = device.*, .queue = queue.* }, &kernels, null) catch return;
    defer suite.destroy();
    var tally: g.Tally = .{};
    g.runAll(a, kernels.items, 1, &tally) catch return;
}

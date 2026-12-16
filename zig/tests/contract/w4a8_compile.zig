// Force analysis of the registered device-facing contract bodies without linking or running Metal.
const std = @import("std");
const mtl = @import("metal");
const g = @import("contract").gates;
const Suite = @import("metal_w4a8_nax.zig").Suite;
export fn w4a8_contract_body(raw: *anyopaque) c_int {
    const a = std.heap.page_allocator;
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    const device: mtl.Device = .{ .id = @ptrCast(raw) };
    const queue: mtl.Queue = .{ .id = @ptrCast(raw) };
    const suite = Suite.create(a, device, queue, &kernels, null) catch return 1;
    defer suite.destroy();
    for (kernels.items) |kernel| {
        if (!(kernel.vt.prepare(kernel.ctx, .{ .rows = 129, .n = 32, .k = 192 }, .random, 19) catch return 2)) return 3;
        kernel.vt.run(kernel.ctx) catch return 4;
        var want: [129 * 32]f64 = undefined;
        var mag: [129 * 32]f64 = undefined;
        kernel.vt.reference(kernel.ctx, &want, &mag) catch return 5;
        kernel.vt.simulate.?(kernel.ctx, .f32, .sequential, &want) catch return 6;
    }
    return 0;
}

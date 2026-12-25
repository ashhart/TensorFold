//! Emit the actual block and split contract hooks without a Metal shader compile, link or device execution.
const std = @import("std");
const mtl = @import("metal");
const g = @import("contract").gates;
const blocks = @import("tests/contract/metal_qwen4_blocks.zig");
const split = @import("tests/contract/metal_weight_only.zig");
export fn qwen4SmallRowContractBodies(raw: *anyopaque) usize {
    const a = std.heap.page_allocator;
    const device: mtl.Device = .{ .id = @ptrCast(raw) };
    const queue: mtl.Queue = .{ .id = @ptrCast(raw) };
    var out: std.ArrayList(g.Kernel) = .empty;
    defer out.deinit(a);
    const suite = blocks.Suite.create(a, device, queue, &out, null) catch return 0;
    defer suite.destroy();
    const text = split.text(a) catch return 0;
    defer a.free(text);
    var kernels = split.Kernels.loadWithOptions(device, text, true, .{ .wo = .{ .split = true } }) catch return 0;
    defer kernels.deinit();
    var cases: [split.count]split.Case = undefined;
    const count = split.collect(a, device, queue, &kernels, &cases, &out, null) catch return 0;
    defer for (cases[0..count]) |*case| case.deinit();
    const off = @import("tests/contract/metal_weight_only_off.zig").Suite.create(a, device, queue, &out, null) catch return 0;
    defer off.destroy();
    return out.items.len;
}

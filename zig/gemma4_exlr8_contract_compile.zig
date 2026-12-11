//! Compile the real new Metal device contract cases without executing a Metal command or a platform entry point.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const suite = @import("tests/contract/metal_gemma_exlr8.zig").Suite;
export fn gemma_exlr8_contract(a: *std.mem.Allocator, device: *mtl.Device, queue: *mtl.Queue) void {
    var kernels: std.ArrayList(contract.gates.Kernel) = .empty;
    defer kernels.deinit(a.*);
    const s = suite.create(a.*, device.*, queue.*, &kernels, null) catch return;
    s.destroy();
}

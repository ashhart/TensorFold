//! Compiles the actual registered adapters and every numeric hook without linking or running Metal.
const std = @import("std");
const mtl = @import("metal");
const g = @import("contract").gates;
export fn compileQwenTfq3Contract() void {
    var suite: @import("tests/contract/metal_q27_tfq3.zig").Suite = .{};
    var kernels: std.ArrayList(g.Kernel) = .empty;
    suite.collect(std.heap.page_allocator, undefined, undefined, null, &kernels) catch {};
    suite.deinit(std.heap.page_allocator);
    _ = mtl;
}

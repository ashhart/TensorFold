//! Analyze both actual serving and direct-reference CUDA call bodies, never execute them here.
const std = @import("std");
const cuda = @import("cuda");
const g = @import("contract").gates;
export fn tf_inkling2_exlr8_cuda_contract(d: *const cuda.Driver, stream: *cuda.Stream) void {
    const a = std.heap.page_allocator;
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    const suite = @import("probe").Cuda.Suite.create(a, .{ .d = d, .s = stream.* }, &kernels, null) catch return;
    defer suite.destroy();
    var tally: g.Tally = .{};
    g.runAll(a, kernels.items, 1, &tally) catch return;
}

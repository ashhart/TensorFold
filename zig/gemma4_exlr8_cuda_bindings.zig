//! Type-check Gemma CUDA's actual manifest weight loader and complete forward graph without a device.
const std = @import("std");
const g = @import("gemma4");
const cuda = @import("cuda");
export fn gemma_exlr8_load(a: *std.mem.Allocator, io: *std.Io, d: *const cuda.Driver, s: *cuda.Stream, k: *g.kernels.Kernels) void {
    var w = g.weights.loadVariant(a.*, io.*, d, s.*, k, ".", null, false, "bit309") catch return;
    w.deinit();
}
export fn gemma_exlr8_forward(m: *g.forward.Model, k: *g.kernels.Kernels, s: *cuda.Stream, c: *g.forward.Chain) void {
    m.forward(k, s.*, @as(*[1]g.forward.Chain, @ptrCast(c)), false, 0, 1) catch {};
}

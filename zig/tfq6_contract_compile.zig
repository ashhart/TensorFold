//! Compile TFQ6's production contract callbacks without shader compilation or device access.
const probe = @import("tests/contract/metal_tfq6.zig");
export fn tfq6Contract(p: *probe.Probe) usize {
    const kernel = p.kernel();
    kernel.vt.run(kernel.ctx) catch {};
    _ = kernel.vt.prepare(kernel.ctx, .{ .rows = 1, .n = 128, .k = 128 }, .random, 1) catch {};
    return @intFromPtr(&probe.Probe.init);
}

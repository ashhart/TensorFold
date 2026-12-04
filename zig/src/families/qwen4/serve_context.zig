//! Preserve explicit context requests. A backend may start with a smaller default for a new packed route.
const std = @import("std");
const Problem = @import("fields.zig").Problem;

pub const tfp6_cuda_default: usize = 8192;

pub fn choose(requested: ?i64, trained: usize, default: usize, problem: *Problem) !usize {
    const count = requested orelse return @min(trained, default);
    if (count < 0) return problem.reject("--context");
    if (count == 0) return trained;
    return std.math.cast(usize, count) orelse return problem.reject("--context");
}

test "Qwen4 packed CUDA default is bounded and explicit contexts still use the requested window" {
    var p: Problem = .{};
    const trained = 1 << 20;
    try std.testing.expectEqual(tfp6_cuda_default, try choose(null, trained, tfp6_cuda_default, &p));
    try std.testing.expectEqual(@as(usize, 4096), try choose(null, 4096, tfp6_cuda_default, &p));
    try std.testing.expectEqual(@as(usize, trained), try choose(null, trained, trained, &p));
    try std.testing.expectEqual(@as(usize, trained), try choose(0, trained, tfp6_cuda_default, &p));
    try std.testing.expectEqual(@as(usize, 16384), try choose(16384, trained, tfp6_cuda_default, &p));
    try std.testing.expectError(error.UnsupportedQwen4, choose(-1, trained, tfp6_cuda_default, &p));
    try std.testing.expectEqualStrings("--context", p.name());
}

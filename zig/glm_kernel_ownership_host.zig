//! Exercise the actual GLM loader and destructor on both Metal capability paths.
const std = @import("std");
const metal = @import("metal");
const kernels = @import("tensorfold").glm.kernels;
const contract = @import("contract");
const bits = @import("tests/contract/metal_glm_bits.zig");
const experts = @import("tests/contract/metal_glm_experts.zig");
const experts_pick = @import("tests/contract/metal_glm_experts_pick.zig");
fn check(tensor: bool) !void {
    metal.reset();
    const a = std.testing.allocator;
    const k = try kernels.load(a, .{ .tensor = tensor });
    defer a.destroy(k);
    k.deinit();
    try std.testing.expectEqual(metal.created.load(.monotonic), metal.released.load(.monotonic));
    try std.testing.expect(metal.created.load(.monotonic) > 0);
}
test "GLM kernel ownership: pre-M5 releases every compiled pipeline exactly once" {
    try check(false);
}
test "GLM kernel ownership: M5 releases every compiled pipeline exactly once" {
    try check(true);
}
test "GLM kernel ownership: the contract's expert cases compile the loader's own texts" {
    for ([_]bool{ false, true }) |tensor| {
        metal.reset();
        var registered: std.ArrayList(contract.gates.Kernel) = .empty;
        var suite: bits.Suite = .{ .a = std.testing.allocator, .device = .{ .tensor = tensor }, .queue = .{}, .kernels = &registered };
        defer suite.deinit();
        inline for (.{ experts.Case, experts_pick.Case }) |Case| for ([_]bool{ false, true }) |control| {
            var case = try Case.init(&suite, control);
            case.deinit();
        };
        try std.testing.expectEqual(metal.created.load(.monotonic), metal.released.load(.monotonic));
    }
}

//! The MTP head's router and shared-expert gate widths, as their own tensors' shapes declare them.
const std = @import("std");

pub const Width = struct { bits: u8, group: u16 };

/// The affine width an MLX triple of `k` columns declares: packed u32 words [n, k * bits / 32], scales [n, k / group].
pub fn declared(k: usize, weight: []const usize, scales: []const usize) !Width {
    if (weight.len != 2 or scales.len != 2 or k == 0 or scales[1] == 0 or weight[0] != scales[0]) return error.BadNativeTensor;
    if (weight[1] * 32 % k != 0 or k % scales[1] != 0) return error.BadNativeTensor;
    const bits = weight[1] * 32 / k;
    const group = k / scales[1];
    if (std.mem.indexOfScalar(usize, &.{ 2, 3, 4, 5, 6, 8 }, bits) == null) return error.BadAffine;
    if (std.mem.indexOfScalar(usize, &.{ 32, 64, 128 }, group) == null) return error.BadAffine;
    return .{ .bits = @intCast(bits), .group = @intCast(group) };
}

/// One width for both (the router matrix stacks the gate's row under the experts'), at a width the routed kernels run.
pub fn routed(router: Width, gate: Width, bits: []const u8, group: u16) !Width {
    if (router.bits != gate.bits or router.group != gate.group) return error.SharedGateWidth;
    if (std.mem.indexOfScalar(u8, bits, router.bits) == null or router.group != group) return error.UncheckedRoutedWidth;
    return router;
}

test "MTP head widths: a 4-bit or 8-bit g64 router is read as its file declares, and a gate of another width is refused" {
    const k = 2048; // the 35B's hidden width
    const four = try declared(k, &.{ 256, k * 4 / 32 }, &.{ 256, k / 64 });
    const eight = try declared(k, &.{ 256, k * 8 / 32 }, &.{ 256, k / 64 });
    try std.testing.expectEqual(Width{ .bits = 4, .group = 64 }, four);
    try std.testing.expectEqual(Width{ .bits = 8, .group = 64 }, eight);
    const gate4 = try declared(k, &.{ 1, k * 4 / 32 }, &.{ 1, k / 64 });
    const gate8 = try declared(k, &.{ 1, k * 8 / 32 }, &.{ 1, k / 64 });
    const kernels = [_]u8{ 4, 8 };
    try std.testing.expectEqual(four, try routed(four, gate4, &kernels, 64));
    try std.testing.expectEqual(eight, try routed(eight, gate8, &kernels, 64));
    try std.testing.expectError(error.SharedGateWidth, routed(four, gate8, &kernels, 64));
    try std.testing.expectError(error.SharedGateWidth, routed(eight, gate4, &kernels, 64));
    const six = try declared(k, &.{ 256, k * 6 / 32 }, &.{ 256, k / 64 });
    try std.testing.expectError(error.UncheckedRoutedWidth, routed(six, six, &kernels, 64));
    const g32 = try declared(k, &.{ 256, k * 4 / 32 }, &.{ 256, k / 32 });
    try std.testing.expectError(error.UncheckedRoutedWidth, routed(g32, g32, &kernels, 64));
    try std.testing.expectError(error.BadNativeTensor, declared(k, &.{ 256, 7 }, &.{ 256, k / 64 }));
    try std.testing.expectError(error.BadNativeTensor, declared(k, &.{ 256, k * 4 / 32 }, &.{ 255, k / 64 }));
    try std.testing.expectError(error.BadAffine, declared(k, &.{ 256, k * 7 / 32 }, &.{ 256, k / 64 }));
}

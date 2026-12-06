//! --loop-cd-omega and --loop-cd-ref ride --loop-adapter at family admission; split from cuda_refusal.zig (cap).
const std = @import("std");
const F = @import("flashnext").native;
const family = @import("cuda_refusal.zig").family;

test "--loop-cd-omega rides --loop-adapter: alone it is refused, with the adapter it opens at any passes" {
    try std.testing.expectStringStartsWith(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_cd_omega = 0.15 }) orelse "", "--loop-cd-omega");
    for ([_]?u32{ null, 1, 3, 4 }) |t| try std.testing.expect(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = t, .loop_cd_omega = 0.15 }) == null);
    try std.testing.expectStringStartsWith(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_cd_ref_first = true }) orelse "", "--loop-cd-ref");
    for ([_]bool{ false, true }) |f| try std.testing.expect(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = 4, .loop_cd_omega = 0.15, .loop_cd_ref_first = f }) == null);
}

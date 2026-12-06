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

test "--loop-cd-omega refuses non-finite native requests by name even at one pass" {
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |value| {
        for ([_]u32{ 1, 2, 3 }) |passes| {
            const why = family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = passes, .loop_cd_omega = value });
            try std.testing.expectStringStartsWith(why orelse "", "--loop-cd-omega");
        }
    }
}

test "--loop-cd-omega and reference flags without an adapter fail at the common CUDA boundary" {
    const backend = @import("cuda_refusal.zig").backend;
    for ([_][]const u8{ "qwen4_exp", "qwen4", "qwen4_text", "fish_omni", "zonos3", "lfm2", "sensenova_loop" }) |model| {
        try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = model, .loop_cd_omega = 0 }) orelse "", "--loop-cd-omega");
        for ([_]bool{ false, true }) |first| {
            try std.testing.expectStringStartsWith(backend(.{ .dir = "d", .model_type = model, .loop_cd_ref_first = first }) orelse "", "--loop-cd-ref");
        }
    }
}

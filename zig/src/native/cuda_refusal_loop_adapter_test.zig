//! Loop adapter prompt-cache and disk admission on the host.
const std = @import("std");
const family = @import("cuda_refusal.zig").family;

test "--loop-adapter keeps the prompt cache at any passes; disk states only at one pass" {
    const F = @import("flashnext").native;
    for ([_]?u32{ null, 1, 2, 3 }) |t| try std.testing.expect(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = t, .prompt_cache_gib = 4 }) == null);
    try std.testing.expect(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = 1, .learn_conversations = true }) == null);
    for ([_]?u32{ null, 2 }) |t| try std.testing.expectStringStartsWith(family(F, .{ .dir = "d", .model_type = "qwen4_exp", .loop_adapter = "a", .loop_passes = t, .learn_conversations = true }) orelse "", "--loop-adapter at two passes");
}

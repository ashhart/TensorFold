const std = @import("std");

pub fn check(comptime refusal: anytype, comptime open: anytype) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "nemotron_h", "qwen3_5", "gemma4", "glm5_next" }) |t| {
        try std.testing.expectEqualStrings("--loops: Metal supports --loops for Qwen4 Loop4-HC checkpoints only; serve without it", (try refusal(a, .{ .dir = "d", .model_type = t, .loops = 3 }, true)).?);
    }
    for ([_][]const u8{ "fish_omni", "hy_v4_flash" }) |t| {
        var problem: []const u8 = "";
        try std.testing.expect((try open(a, a, std.testing.io, .{ .dir = "d", .model_type = t, .loops = 3 }, &problem)) == null);
        try std.testing.expectStringStartsWith(problem, "--loops:");
    }
}

pub fn checkHcCascade(comptime refusal: anytype, comptime open: anytype) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "nemotron_h", "qwen3_5", "gemma4", "glm5_next" }) |t| {
        try std.testing.expectStringStartsWith((try refusal(a, .{ .dir = "d", .model_type = t, .hc_cascade = "  adapter.safetensors  " }, true)).?, "--hc-cascade:");
        try std.testing.expectStringStartsWith((try refusal(a, .{ .dir = "d", .model_type = t, .hc_cascade_phase_gated = false }, true)).?, "--hc-cascade-mode:");
        try std.testing.expect((try refusal(a, .{ .dir = "d", .model_type = t, .hc_cascade = " off " }, true)) == null);
    }
    for ([_][]const u8{ "fish_omni", "zonos3", "kimi_k3", "kimi_k31", "qwen3", "mistral_contrastive", "hy_v4_flash" }) |t| {
        var problem: []const u8 = "";
        try std.testing.expect((try open(a, a, std.testing.io, .{ .dir = "d", .model_type = t, .hc_cascade = "adapter.safetensors" }, &problem)) == null);
        try std.testing.expectStringStartsWith(problem, "--hc-cascade:");
        problem = "";
        try std.testing.expect((try open(a, a, std.testing.io, .{ .dir = "d", .model_type = t, .hc_cascade_phase_gated = true }, &problem)) == null);
        try std.testing.expectStringStartsWith(problem, "--hc-cascade-mode:");
    }
}

pub fn checkHcCascadeRefusals(comptime early: anytype, comptime refusal: anytype) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "fish_omni", "zonos3", "kimi_k3", "kimi_k31" }) |t| {
        try std.testing.expectStringStartsWith(early(.{ .dir = "d", .model_type = t, .hc_cascade = " adapter.safetensors " }).?, "--hc-cascade:");
        try std.testing.expectStringStartsWith(early(.{ .dir = "d", .model_type = t, .hc_cascade_phase_gated = false }).?, "--hc-cascade-mode:");
        try std.testing.expect(early(.{ .dir = "d", .model_type = t, .hc_cascade = " off " }) == null);
    }
    try std.testing.expect(early(.{ .dir = "d", .model_type = "qwen4_moe", .hc_cascade = "adapter.safetensors" }) == null);
    for ([_][]const u8{ "qwen3", "mistral_contrastive", "hy_v4_flash", "nemotron_h", "qwen3_5", "gemma4", "glm5_next" }) |t| {
        try std.testing.expectStringStartsWith((try refusal(a, .{ .dir = "d", .model_type = t, .hc_cascade = " adapter.safetensors " }, true)).?, "--hc-cascade:");
        try std.testing.expectStringStartsWith((try refusal(a, .{ .dir = "d", .model_type = t, .hc_cascade_phase_gated = true }, true)).?, "--hc-cascade-mode:");
        try std.testing.expect((try refusal(a, .{ .dir = "d", .model_type = t, .hc_cascade = " off " }, true)) == null);
    }
}

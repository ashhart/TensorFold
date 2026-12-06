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

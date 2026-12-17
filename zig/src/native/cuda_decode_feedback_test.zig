//! TF_X_DECODE_FEEDBACK through the production CUDA opener: refused by name before any dispatch, MOSS-Image too.
const std = @import("std");
const cuda = @import("cuda.zig");
const feedback = @import("cuda_decode_feedback_refusal.zig");
const pipeline = @import("cuda_pipeline.zig");
const env = @import("sys").env;
const t = std.testing;

fn opened(a: std.mem.Allocator, dir: []const u8, model_type: []const u8, problem: *[]const u8) !bool {
    return try cuda.open(a, t.allocator, t.io, .{ .dir = dir, .model_type = model_type }, problem) != null;
}

test "the decode feedback switch refuses MOSS-Image and every token family by name in cuda.open" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var moss = t.tmpDir(.{});
    defer moss.cleanup();
    try moss.dir.writeFile(t.io, .{ .sub_path = "model_index.json", .data = "{\"_class_name\":\"MOSSImagePipeline\"}" });
    const image = try moss.dir.realPathFileAlloc(t.io, ".", a);
    try t.expect(pipeline.detect(a, t.io, image).image_host == .moss_image);
    _ = env.setenv("TF_X_DECODE_FEEDBACK", "1", 1);
    defer _ = env.unsetenv("TF_X_DECODE_FEEDBACK");
    const missing = "/missing-decode-feedback-checkpoint";
    const asks = [_][2][]const u8{ .{ image, "unknown" }, .{ missing, "qwen4" }, .{ missing, "qwen4_moe" }, .{ missing, "qwen3_5" } };
    for (asks) |ask| {
        var problem: []const u8 = "";
        try t.expect(!try opened(a, ask[0], ask[1], &problem));
        try t.expectEqualStrings(feedback.refused, problem);
    }
    const blanks: []const [:0]const u8 = if (@import("sys").windows) &.{" "} else &.{ "", " " }; // Windows drops ""
    for (blanks) |blank| {
        _ = env.setenv("TF_X_DECODE_FEEDBACK", blank, 1);
        var problem: []const u8 = "";
        try t.expect(!try opened(a, image, "unknown", &problem));
        const want = try std.fmt.allocPrint(a, "TF_X_DECODE_FEEDBACK=\"{s}\": expected 0 or 1", .{blank});
        try t.expect(std.mem.startsWith(u8, problem, want));
    }
}

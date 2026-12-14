//! TF_CUDA_HOST_KV_PAGING through the production CUDA opener: refused by name before any dispatch, MOSS-Image too.
const std = @import("std");
const cuda = @import("cuda.zig");
const paging = @import("cuda_host_kv_paging.zig");
const pipeline = @import("cuda_pipeline.zig");
const env = @import("sys").env;
const t = std.testing;

fn opened(a: std.mem.Allocator, dir: []const u8, model_type: []const u8, problem: *[]const u8) !bool {
    return try cuda.open(a, t.allocator, t.io, .{ .dir = dir, .model_type = model_type }, problem) != null;
}

test "the host KV paging switch refuses MOSS-Image and token checkpoints by name in cuda.open" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var moss = t.tmpDir(.{});
    defer moss.cleanup();
    try moss.dir.writeFile(t.io, .{ .sub_path = "model_index.json", .data = "{\"_class_name\":\"MOSSImagePipeline\"}" });
    const image = try moss.dir.realPathFileAlloc(t.io, ".", a);
    // the fixture takes the MOSS-Image branch, which returns before every token family's checks
    try t.expect(pipeline.detect(a, t.io, image).moss_image);
    _ = env.setenv("TF_CUDA_HOST_KV_PAGING", "1", 1);
    defer _ = env.unsetenv("TF_CUDA_HOST_KV_PAGING");
    for ([_][2][]const u8{ .{ image, "unknown" }, .{ "/missing-host-kv-paging-checkpoint", "qwen3_5" }, .{ "/missing-host-kv-paging-checkpoint", "qwen3" } }) |ask| {
        var problem: []const u8 = "";
        try t.expect(!try opened(a, ask[0], ask[1], &problem));
        try t.expectEqualStrings(paging.refused, problem);
    }
    _ = env.setenv("TF_CUDA_HOST_KV_PAGING", "", 1);
    var problem: []const u8 = "";
    try t.expect(!try opened(a, image, "unknown", &problem));
    try t.expect(std.mem.startsWith(u8, problem, "TF_CUDA_HOST_KV_PAGING=\"\": expected 0 or 1"));
}

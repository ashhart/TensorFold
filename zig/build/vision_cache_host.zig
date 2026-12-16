//! test-vision-embed-cache-host: the opt-in host-RAM LRU of merged vision embeddings (std only, no device).
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/vision_embed_cache.zig"), .target = b.graph.host, .optimize = .Debug });
    const safe = b.createModule(.{ .root_source_file = b.path("zig/src/core/vision_embed_cache.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    const step = b.step("test-vision-embed-cache-host", "Vision embedding LRU: SHA-256 keys, bit-exact zero-copy hits, byte budget, pins and OOM");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = safe })).step);
    test_step.dependOn(step);
}

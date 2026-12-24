//! Muse-Glimmer's ViT CUDA graph plan on the host (no GPU), Debug and ReleaseSafe.
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step("test-muse-vit-graph-host", "Muse-Glimmer ViT CUDA graph plan: eager program, buckets, keys, LRU, slots and bounds (Debug, ReleaseSafe)");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const module = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/vit_graph_test.zig"), .target = b.graph.host, .optimize = mode });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);
    }
    test_step.dependOn(step);
}

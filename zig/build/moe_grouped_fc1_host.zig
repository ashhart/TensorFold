const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/moe_grouped_fc1/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step(
        "test-moe-grouped-fc1-host",
        "Unified LJF grouped MoE FC1 and 512-expert top-10 dispatch tests without a GPU",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

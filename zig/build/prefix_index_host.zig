const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/prefix_index/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step(
        "test-prefix-index-host",
        "Collision-proof exact prefix-block radix index and bounded LRU host tests",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

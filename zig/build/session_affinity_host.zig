const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/session_affinity/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step(
        "test-session-affinity-host",
        "Zero-copy prefix-cache hot-tier pinning and locality-aware session affinity tests",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

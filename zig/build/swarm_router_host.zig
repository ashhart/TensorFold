const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/swarm_router/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step(
        "test-swarm-router-host",
        "Deterministic cross-vendor swarm router, exactness-seal registry and audit-bypass headers",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

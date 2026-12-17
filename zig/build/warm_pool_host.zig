const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/warm_pool/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-warm-pool-host", "Deterministic model residency, revision identity and request pinning")
        .dependOn(&b.addRunArtifact(tests).step);
}

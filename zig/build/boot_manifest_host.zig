const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/boot_manifest/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-boot-manifest-host", "Cached-weight boot manifest integrity verification and coalesced shard read planner")
        .dependOn(&b.addRunArtifact(tests).step);
}

const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/myelin/hive_reputation_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    b.step("test-myelin-hive-reputation-host", "Sybil-resistant quorum consensus and anti-poisoning reputation tests")
        .dependOn(&run.step);
}

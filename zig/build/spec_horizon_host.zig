const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/spec_horizon/spec_horizon_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step("test-spec-horizon-host", "Adaptive speculative verify-depth EMA controller and prefix checkpoint planner");
    step.dependOn(&b.addRunArtifact(tests).step);
}

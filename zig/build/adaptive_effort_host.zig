const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/adaptive_effort/adaptive_effort_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step("test-adaptive-effort-host", "Deterministic reasoning_effort=auto controller and two-stage soft thinking landing");
    step.dependOn(&b.addRunArtifact(tests).step);
}

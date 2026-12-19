const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/fair_scheduler/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step(
        "test-fair-scheduler-host",
        "Deterministic fair-share admission, starvation rescue, locality credit and committed preemption progress",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

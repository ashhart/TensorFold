const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/reasoning_auto/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-reasoning-auto-host", "Pure-integer reasoning_effort=auto estimator and two-stage soft thinking landing")
        .dependOn(&run.step);
}

const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/hetero_tp_plan/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step("test-hetero-tp-plan-host", "Deterministic heterogeneous layer placement and fabric admission");
    step.dependOn(&b.addRunArtifact(tests).step);
}

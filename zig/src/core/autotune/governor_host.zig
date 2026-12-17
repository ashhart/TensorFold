//! Dedicated host registration for resumable idle tuning and the tune presentation contract.

const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/autotune/governor_suite.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const step = b.step("test-autotune-governor-host", "Idle tuning: budgets, resume, exactness, persistence and tune plans");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

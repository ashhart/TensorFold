//! test-multi-stream-spec-host: roofline draft horizon and batch-invariant multi-stream speculative verification.
const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe` runs this step's safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/multi_stream_spec/multi_stream_spec_test.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const desc = "Multi-stream speculative rounds: roofline draft depth and batch-invariant verify";
    const step = b.step("test-multi-stream-spec-host", desc);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

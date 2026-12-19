//! test-qsa-tc-index-host: QSA BF16 MMA indexer scoring reference, tile planner, and parity checks.
const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe` runs this step's safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/qsa_tc_index/root.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const desc = "QSA BF16 MMA indexer scoring reference, SMEM tile planner, paged parity, and fail-closed guards";
    const step = b.step("test-qsa-tc-index-host", desc);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

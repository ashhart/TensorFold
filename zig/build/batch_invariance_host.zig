//! test-batch-invariance-host: strict canonical reductions and cross-batch SHA-256 exactness audit.
const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe` runs this step's safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/batch_invariance/root.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const desc = "Batch invariance: strict RMSNorm/RoPE/Softmax/GEMM reductions and SHA-256 cross-batch auditor";
    const step = b.step("test-batch-invariance-host", desc);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

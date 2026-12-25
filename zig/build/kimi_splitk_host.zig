//! Kimi K3's scalar split-K row kernels on the host: canon bits per row block, live dispatch, planted faults.
const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe test-kimi-splitk-host` runs the safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const m = b.createModule(.{ .root_source_file = b.path("zig/kimi_splitk_rows_host.zig"), .target = b.graph.host, .optimize = mode });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    test_step.dependOn(&run.step);
    b.step("test-kimi-splitk-host", "Kimi K3 split-K rows: every row block gives the canon's fp32 bits, faults fail").dependOn(&run.step);
}

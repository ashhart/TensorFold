//! test-solospec-forge-host: SoloSpec adapter forge planner and the exactness receipt gate for publication.
const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe` runs this step's safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/solospec_forge/root.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const desc = "SoloSpec forge: adapter sizing, VRAM budget, distill schedule and exactness receipt";
    const step = b.step("test-solospec-forge-host", desc);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe` runs the same tests with safety checks.
pub fn steps(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/gpu_preflight/root.zig"),
        .target = b.graph.host,
        .optimize = if (b.user_input_options.contains("optimize")) optimize else .Debug,
    });
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const about = "GPU preflight: PCIe TP host checks, VRAM cap planner and bounded autotune scratch arena";
    const step = b.step("test-gpu-preflight-host", about);
    step.dependOn(&tests.step);
    all.dependOn(step);
}

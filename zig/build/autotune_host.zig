//! test-autotune-host: the self-tuning engine core (fingerprints, knobs, exactness seal, profiles, governor).

const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe test-autotune-host` runs the safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/autotune/autotune.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const step = b.step("test-autotune-host", "Autotune core: digests, exactness seal, atomic profiles, yield and promotion");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

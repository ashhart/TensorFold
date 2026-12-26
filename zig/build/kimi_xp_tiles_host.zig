//! Kimi K3 routed expert row tiles on the host, without Metal: the unmasked whole tiles and the masked tail.
const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe` runs this step's safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const m = b.createModule(.{ .root_source_file = b.path("zig/kimi_xp_tiles_host.zig"), .target = b.graph.host, .optimize = mode });
    const step = b.step("test-kimi-xp-tiles-host", "Kimi K3 expert tiles: whole tiles skip padding masks bit-exactly, tails stay masked");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    test_step.dependOn(step);
}

//! test-kv-canonical-host: canonical stored-form KV, latent and indexer-key reads across chunks and resume.
const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe test-kv-canonical-host` runs the safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_canonical/kv_canonical_test.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const step = b.step("test-kv-canonical-host", "Canonical KV reads: bit-identical chunked, resumed and top-k");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

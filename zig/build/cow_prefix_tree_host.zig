//! test-cow-prefix-tree-host: prefix KV tree core (shared pages, prefill coalescing, copy-on-write lineage).

const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe test-cow-prefix-tree-host` runs the safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/cow_prefix_tree/root.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const step = b.step("test-cow-prefix-tree-host", "Prefix KV tree: shared pages, waiters, copy-on-write, lineage");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

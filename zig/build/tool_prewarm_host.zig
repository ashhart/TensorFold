//! test-tool-prewarm-host: speculative tool-call boilerplate compiler, multi-session drafter, and exact verifier.
const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe` runs this step's safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tool_prewarm/root.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const desc = "Speculative tool-call boilerplate pre-warm: schema skeleton, LRU drafter, exact verify, OOM unwind";
    const step = b.step("test-tool-prewarm-host", desc);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

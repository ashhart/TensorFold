//! Muse Glimmer GPU-core planning host tests: 40- vs 80-core buffer cuts and the seam, in Debug and ReleaseSafe.
const std = @import("std");

pub fn add(b: *std.Build) void {
    const step = b.step("test-muse-glimmer-plan-host", "Muse Glimmer core-aware EXL3 rows and prefill command-buffer cuts");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/families/muse_glimmer/gpu_plan_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

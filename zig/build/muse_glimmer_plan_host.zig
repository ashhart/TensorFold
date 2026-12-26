//! Muse Glimmer GPU-core planning host tests: 40- vs 80-core buffer cuts and the seam, in Debug and ReleaseSafe.
const std = @import("std");

pub fn add(b: *std.Build) void {
    const step = b.step("test-muse-glimmer-plan-host", "Muse Glimmer core-aware EXL3 rows and prefill command-buffer cuts");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/families/muse_glimmer/gpu_plan_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "muse_glimmer", .module = bridge(b, mode) }},
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

/// `muse_glimmer` with only the planning files, so the test imports them as test_root's Metal build does.
fn bridge(b: *std.Build, mode: std.builtin.OptimizeMode) *std.Build.Module {
    const plan = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/gpu_plan.zig"), .target = b.graph.host, .optimize = mode });
    return b.createModule(.{
        .root_source_file = b.addWriteFiles().add("muse-glimmer-plan.zig", "pub const gpu_plan = @import(\"gpu_plan\");\npub const config = gpu_plan.config;\n"),
        .target = b.graph.host,
        .optimize = mode,
        .imports = &.{.{ .name = "gpu_plan", .module = plan }},
    });
}

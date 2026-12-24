//! `test-fluid-tune-host`: the first-boot schedule tuner on a scripted clock, without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/fluid_tune_host_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"instant tune:"} }));
    b.step("test-fluid-tune-host", "First-boot schedule tuner: hard budget, bit-exact gate and keyed cache").dependOn(&run.step);
}

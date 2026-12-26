//! `test-fluid-bootcard-host`: the startup card and the too-big answer, checked without a model or GPU.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/fluid/boot_card.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-fluid-bootcard-host", "Startup card text, exactness badge, refused defaults and the too-big answer").dependOn(&run.step);
}

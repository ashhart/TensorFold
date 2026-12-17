//! Host unit checks for silicon-ceiling roofline calculation and HUD/JSON banners without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/roofline_banner/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-roofline-banner-host", "Silicon-ceiling roofline math, exactness-sealed auto-tune tags, and HUD/JSON banners")
        .dependOn(&run.step);
}

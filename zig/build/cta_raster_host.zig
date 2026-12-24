//! test-cta-raster-host: CTA raster bijection, 0-ULP launch order, L2 weight reuse and tail-wave tile planning.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/cta_raster/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step("test-cta-raster-host", "CTA raster bijection, 0-ULP launch order, L2 weight reuse, tail waves");
    step.dependOn(&b.addRunArtifact(tests).step);
}

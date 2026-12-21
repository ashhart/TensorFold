//! Host tests for multi-generation Linux ANE ABI-1/2/3 negotiation, DVFS probing, and parallel wavefront DAGs.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/accel/ane.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-ane-wavefront-host", "Multi-gen ANE ABI-1/2/3, DVFS probe, exact-S rungs and parallel wavefront")
        .dependOn(&run.step);
}

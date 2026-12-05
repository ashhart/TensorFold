//! Molmo3 host admission checks: config and tensor layout, without a GPU, weights or an engine.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/families/molmo3/host_test.zig"),
        .target = b.graph.host,
        .link_libc = true,
    });
    root.addImport("safetensors", b.createModule(.{
        .root_source_file = b.path("zig/src/core/safetensors.zig"),
        .target = b.graph.host,
        .link_libc = true,
    }));
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-molmo3-host", "Molmo3 config and tensor layout admission against the pinned 4B metadata").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

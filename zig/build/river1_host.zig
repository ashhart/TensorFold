//! River-1 host admission checks: config, 2,949-tensor layout, and Engram metadata without a GPU or weights.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const host = b.graph.host;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/families/river1/host_test.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    root.addImport("config_fields", b.createModule(.{
        .root_source_file = b.path("zig/src/core/config_fields.zig"),
        .target = host,
        .optimize = optimize,
    }));
    root.addImport("safetensors", b.createModule(.{
        .root_source_file = b.path("zig/src/core/safetensors.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    }));
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-river1-host", "River-1 config, 2,949-tensor layout, and Engram admission against pinned River-1-Base metadata").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

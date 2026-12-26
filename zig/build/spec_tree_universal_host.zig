//! test-spec-tree-universal-host: draft trees over a chain-only family, alone and through the lane engine.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/spec_tree_universal/spec_tree_universal_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-spec-tree-universal-host", "Draft trees on chain-only targets: paths, caches and whole replies equal the undrafted ones").dependOn(&run.step);
}

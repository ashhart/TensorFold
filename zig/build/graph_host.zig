//! Host tests for Declarative Block-Graph IR, zone memory planner, FP64 oracle, and Myelin PCKG contract.
const std = @import("std");

pub fn add(b: *std.Build) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/graph/root.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    b.step("test-graph-host", "Declarative Block-Graph IR, zone planner, FP64 oracle, and Myelin 0-ULP contract").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
}

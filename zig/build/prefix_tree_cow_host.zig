const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/prefix_tree_cow/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-prefix-tree-cow-host", "Tenant-isolated CoW prefix KV page tree and content-addressed block dedup")
        .dependOn(&run.step);
}

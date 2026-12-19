const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/sampled_block_verify/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-sampled-block-verify-host", "Exact FP64 sampled block and multi-branch speculative verification")
        .dependOn(&run.step);
}

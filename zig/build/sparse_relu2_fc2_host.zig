const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/sparse_relu2_fc2/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-sparse-relu2-fc2-host", "Bit-exact zero-skipping Clamped-ReLU2 FC2 and w2_col transpose tests")
        .dependOn(&b.addRunArtifact(tests).step);
}

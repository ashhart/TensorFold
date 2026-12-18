const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/verify_seal/verify_seal_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const tests = b.addTest(.{ .root_module = module });
    const step = b.step("test-verify-seal-host", "Exactness seal and speed HUD contracts without a device");
    step.dependOn(&b.addRunArtifact(tests).step);
    const matrix_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/verify_seal/matrix_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const matrix_tests = b.addTest(.{ .root_module = matrix_module });
    step.dependOn(&b.addRunArtifact(matrix_tests).step);
}

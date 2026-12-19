const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/mode_sampling/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-mode-sampling-host", "Per-mode defaults, exact sampling digests and FP32 penalty/bias resolution")
        .dependOn(&b.addRunArtifact(tests).step);
}

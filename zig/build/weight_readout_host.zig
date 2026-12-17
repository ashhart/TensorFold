const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/weight_readout/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step("test-weight-readout-host", "Read-only FP64 probes, bounded telemetry and digest receipts");
    step.dependOn(&b.addRunArtifact(tests).step);
}

const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/myelin/hive_metrics_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    b.step("test-myelin-hive-metrics-host", "Lock-free Hive metrics, latency histogram and redacted exporter tests")
        .dependOn(&run.step);
}

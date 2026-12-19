const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/bos_sink_guard/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-bos-sink-guard-host", "BOS guard identity, calibration, bias exactness and allocation cleanup")
        .dependOn(&b.addRunArtifact(tests).step);
}

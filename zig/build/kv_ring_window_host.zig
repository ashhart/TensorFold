const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_ring_window/kv_ring_window_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-kv-ring-window-host", "Exact sink and sliding-window KV ring metadata without devices")
        .dependOn(&b.addRunArtifact(tests).step);
}

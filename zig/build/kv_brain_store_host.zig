const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_brain_store/kv_brain_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step("test-kv-brain-store-host", "Content-addressed NVMe KV brain keys, edit-prefix resume, recovery, and LRU budget");
    step.dependOn(&b.addRunArtifact(tests).step);
}

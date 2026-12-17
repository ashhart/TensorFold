const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_defrag/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step(
        "test-kv-defrag-host",
        "Zero-loss deterministic KV-pool physical page compaction planner and invariance verifier",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/kv_offload_tier/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const desc = "Preemption-only lossless KV spill planner and torn-file-proof eviction registry";
    b.step("test-kv-offload-tier-host", desc)
        .dependOn(&b.addRunArtifact(tests).step);
}

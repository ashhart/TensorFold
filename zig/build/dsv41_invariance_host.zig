//! Isolated host test step for DeepSeek-V4.1 batch-invariance policy, emitter wiring and runner (Refs #8506).
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const dsv41 = @import("dsv41_cuda.zig");
    const mod = dsv41.moduleAt(b, b.graph.host, optimize, "batch_invariance_test.zig", false);
    const peer = dsv41.moduleAt(b, b.graph.host, optimize, "rows_peer_test.zig", false);
    const step = b.step(
        "test-dsv41-invariance-host",
        "DeepSeek-V4.1 batch-invariance policy, peer rows, emitter wiring and lanes.invariance runner",
    );
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = peer })).step);
}

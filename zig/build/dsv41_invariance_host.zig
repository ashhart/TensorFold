//! Isolated host test step for DeepSeek-V4.1 batch-invariance policy, emitter wiring and runner (Refs #8506).
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const mod = @import("dsv41_cuda.zig").moduleAt(b, b.graph.host, optimize, "batch_invariance_test.zig", false);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step(
        "test-dsv41-invariance-host",
        "DeepSeek-V4.1 batch-invariance policy, emitter wiring and lanes.invariance runner without devices",
    ).dependOn(&run.step);
}

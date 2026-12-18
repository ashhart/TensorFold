//! TFQ latent Q2's host step: the std-only budget, span and codec contract in Debug and ReleaseSafe.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const step = b.step("test-dsv41-latent-q2-host", "DeepSeek-V4.1 2-bit latent KV: exact sinks, FWHT-256 codec, budget");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/families/deepseek_v41/kv/latent_q2_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/moe_expert_prefetch/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const tests = b.addTest(.{ .root_module = module });
    const step = b.step(
        "test-moe-expert-prefetch-host",
        "Deterministic MoE routing-horizon expert prefetcher and pinning-budget controller tests",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

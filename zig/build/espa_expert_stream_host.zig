//! Host test step for the 4 KiB-aligned inclusive GPU/Host/SSD MoE expert cache and A/B wave prefill module.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/espa_expert_stream/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const tests = b.addTest(.{ .root_module = module });
    const step = b.step(
        "test-espa-expert-stream-host",
        "4 KiB-aligned inclusive GPU/Host/SSD expert cache, 1-anchor/layer LRU, and A/B wave prefill tests",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

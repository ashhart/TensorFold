//! Host tests for unwired model config and memory-budget helpers (`day0_loader`, `hybrid_offload`).
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const test_step = b.step("test-model-helpers-host", "Host unit tests for HF config parsing, Q8_0/Q4_0 block dequant, and memory-budget planning");
    for ([_][]const u8{
        "zig/src/core/day0_loader.zig",
        "zig/src/core/hybrid_offload.zig",
    }) |path| {
        const mod = b.createModule(.{
            .root_source_file = b.path(path),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
        });
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
    }
}

//! Host test step for SiOQ-DynaMoE SIQPROF2, Soft-LRU eviction, and SIQKVMN1 KV channel-mean helpers.

const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step(
        "test-sioq-dynamoe-host",
        "SiOQ-DynaMoE SIQPROF2 prototype bank, dual-clock Soft-LRU eviction, and SIQKVMN1 sidecar on the host",
    );
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/sioq_dynamoe_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
    test_step.dependOn(step);
}

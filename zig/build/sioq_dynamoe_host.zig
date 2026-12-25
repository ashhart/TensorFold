//! Host test step for SiOQ-DynaMoE SIQPROF2 prototype bank and Soft-LRU eviction helpers.

const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step(
        "test-sioq-dynamoe-host",
        "SiOQ-DynaMoE SIQPROF2 prototype bank and step-deterministic Soft-LRU eviction on the host",
    );
    const sys = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/sys.zig"),
        .target = b.graph.host,
        .link_libc = true,
    });
    const sioq_types = b.createModule(.{
        .root_source_file = b.path("zig/src/core/sioq_v098_types.zig"),
        .target = b.graph.host,
    });
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/experimental/sioq_dynamoe_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "sys", .module = sys },
            .{ .name = "sioq_v098_types", .module = sioq_types },
        },
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
    test_step.dependOn(step);
}

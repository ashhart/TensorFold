//! Host test step for the SiOQ v0.9.8 direct multi-shard reader, validators, HI01, and C12 codec.

const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step(
        "test-sioq-v098-host",
        "SiOQ v0.9.8 direct multi-shard reader, fail-closed validators, SIOQHI01, and C12 codec on the host",
    );
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/sioq_v098_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
    test_step.dependOn(step);
}

//! TF_METAL_ASYNC_PLE_STAGE: the double-buffered PLE row ring, its faults and the Metal boundary's refusal.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const step = b.step("test-metal-async-ple-stage-host", "Async PLE row staging against the synchronous gather, and its refusal, without a GPU");
    const ring = b.createModule(.{ .root_source_file = b.path("zig/src/core/fsr/ple_stage_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ring })).step);
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const gate = b.createModule(.{
        .root_source_file = b.path("zig/src/native/fsr_options_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "sys", .module = sys }},
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gate })).step);
}

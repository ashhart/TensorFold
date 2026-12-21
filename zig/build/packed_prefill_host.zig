//! Host test step for packed multi-request bit-exact prefill (unit, oracle, and live LaneHost integration).
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const unit_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/packed_prefill/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const lanes_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const live_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lane_host_packed_prefill_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes_mod }},
    });
    const step = b.step(
        "test-packed-prefill-host",
        "Packed multi-request bit-exact prefill cohorts, descriptor invariants, serial oracle and live LaneHost integration",
    );
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = unit_mod })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = live_mod, .filters = &.{"packed prefill live:"} })).step);
}

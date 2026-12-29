//! Host tests for HorizonKV radix cold tier, live `prompt_radix.Store` integration, and Qwen4 handoff exporter.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const lanes = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    });
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/hkv_cold_tier_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod, .filters = &.{"hkv"} }));
    const step = b.step("test-hkv-host", "HorizonKV radix cold-tier store, PageDisk integration, SIMD .xq screening and Qwen4 handoff");
    step.dependOn(&run.step);
    test_step.dependOn(step);
}

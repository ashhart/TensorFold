const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/hkv_cold_tier.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    const step = b.step("test-hkv-host", "HorizonKV radix cold-tier store, cut-point walk, SIMD .xq screening and Qwen4 handoff exporter");
    step.dependOn(&run.step);
    test_step.dependOn(step);
}

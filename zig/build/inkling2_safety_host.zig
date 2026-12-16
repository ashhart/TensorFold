const std = @import("std");

pub fn steps(b: *std.Build) void {
    const metal = b.createModule(.{ .root_source_file = b.path("zig/test_support/metal_pipeline_fault.zig"), .target = b.graph.host });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/inkling2_exl3_safety_host.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    b.step("test-inkling2-exl3-safety-host", "Actual Metal matvec constructor fault ownership and prompt-step progress without a device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
}

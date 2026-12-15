//! test-cuda-mxf8-host: the opt-in MXFP8 and zero-sync W4A8 wrappers and their kernel-source contract, no device.
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const host = b.graph.host;
    const root = b.createModule(.{ .root_source_file = b.path("zig/cuda_mxf8_host_test.zig"), .target = host, .optimize = .Debug, .link_libc = true });
    root.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host));
    root.addOptions("kernel_options", @import("cuda_runtime.zig").kernelOptions(b, false, null));
    root.addImport("stagger", b.createModule(.{ .root_source_file = b.path("zig/src/core/stagger.zig"), .target = host, .optimize = .Debug }));
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-cuda-mxf8-host", "Opt-in Blackwell MXFP8 and zero-sync W4A8 wrappers, mirrors and kernel-source contract (no GPU)").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

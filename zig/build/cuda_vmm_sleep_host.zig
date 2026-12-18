//! Host tests for opt-in CUDA VMM sleep/wake (TF_CUDA_VMM_SLEEP_WAKE): no GPU, an injected VMM driver.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const host = b.graph.host;
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = host, .link_libc = true });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/cuda_vmm_sleep_host_test.zig"), .target = host, .optimize = .Debug, .link_libc = true });
    root.addImport("sys", sys);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.has_side_effects = true;
    b.step("test-cuda-vmm-sleep-host", "CUDA VMM sleep/wake: same addresses, graphs and verified bytes over 200 cycles; planted faults").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

//! Build wiring for NemoChonk (Mistral 5 Nano) on HIP: host tests, and its GPU kernel tests alone.
const std = @import("std");

pub fn host(b: *std.Build, core: *std.Build.Module, test_step: *std.Build.Step) void {
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/hip_root.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-nemochonk-hip-host", "NemoChonk HIP EXL3 config, admission and placement without devices").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

/// The GPU kernel tests whose names hold "NemoChonk", alone: real-checkpoint ones run when TF_NEMOCHONK_EXL3 is set.
pub fn kernels(b: *std.Build, kernel_module: *std.Build.Module) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = kernel_module, .filters = &.{"NemoChonk"} }));
    run.has_side_effects = true; // the checkpoint folder comes from the environment, which the step's cache does not see
    b.step("nemochonk-hip-kernel-test", "NemoChonk's HIP kernels against their host references (TF_NEMOCHONK_EXL3)").dependOn(&run.step);
}

//! Build wiring for NemoChonk (Mistral 5 Nano) on HIP: host tests, and its GPU kernel tests alone.
const std = @import("std");

/// The family module the native HIP host links.
pub fn family(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, imports: []const std.Build.Module.Import) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/nemochonk/hip_family.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = imports });
}

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, host_hip: *std.Build.Module, gpu_hip: *std.Build.Module, kernel_module: *std.Build.Module, test_step: *std.Build.Step) void {
    host(b, host_hip.import_table.get("core").?, test_step);
    kernels(b, kernel_module);
    gpuTests(b, target, gpu_hip);
}

fn host(b: *std.Build, core: *std.Build.Module, test_step: *std.Build.Step) void {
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
fn kernels(b: *std.Build, kernel_module: *std.Build.Module) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = kernel_module, .filters = &.{"NemoChonk"} }));
    run.has_side_effects = true; // the checkpoint folder comes from the environment, which the step's cache does not see
    b.step("nemochonk-hip-kernel-test", "NemoChonk's HIP kernels against their host references (TF_NEMOCHONK_EXL3)").dependOn(&run.step);
}

/// The family's GPU checks on real weights (TF_NEMOCHONK_EXL3), run by nemochonk-hip-kernel-test with the kernels'.
fn gpuTests(b: *std.Build, target: std.Build.ResolvedTarget, hip: *std.Build.Module) void {
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemochonk/hip_gpu_root.zig"),
        .target = target,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = hip }, .{ .name = "core", .module = hip.import_table.get("core").? } },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"NemoChonk"} }));
    run.has_side_effects = true;
    b.top_level_steps.get("nemochonk-hip-kernel-test").?.step.dependOn(&run.step);
    b.step("nemochonk-hip-gpu-test", "NemoChonk's MoE layer and forward on real weights (TF_NEMOCHONK_EXL3)").dependOn(&run.step);
}

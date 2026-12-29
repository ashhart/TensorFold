//! FITQ CUDA host tests: segment planner, dense coalescing, routed MoE rules, and contract specs without a GPU.
const std = @import("std");

/// `test-fitq-cuda-host` over the cuda module's `fitq` tests and contract specs, attached to `test-cuda-host`.
pub fn steps(b: *std.Build, host: std.Build.ResolvedTarget, cuda: *std.Build.Module, core: *std.Build.Module) void {
    const step = b.step("test-fitq-cuda-host", "FITQ CUDA host tests: planner, dense/MoE rules, contract specs");
    const run = b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"fitq"} }));
    step.dependOn(&run.step);
    const ref_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_fitq.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } },
    });
    const contract_run = b.addRunArtifact(b.addTest(.{ .root_module = ref_mod }));
    step.dependOn(&contract_run.step);
    const admit = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/fitq2_admit_test.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } },
    }) }));
    step.dependOn(&admit.step);
    if (b.top_level_steps.get("test-cuda-host")) |all| {
        all.step.dependOn(&admit.step);
        all.step.dependOn(&run.step);
        all.step.dependOn(&contract_run.step);
    }
}

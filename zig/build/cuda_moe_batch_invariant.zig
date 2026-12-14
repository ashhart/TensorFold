//! Host-only MoE planner/reference and direct CLI refusal checks.
const std = @import("std");

pub fn steps(b: *std.Build, parent: *std.Build.Step) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/moe_batch_invariant/root.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    run.has_side_effects = true;
    const step = b.step("test-cuda-moe-batch-invariant-host", "CUDA batch-invariant cross-lane MoE decode parity, shuffles, overflow and mutations");
    step.dependOn(&run.step);
    parent.dependOn(step);
}

pub fn cli(b: *std.Build, cli_exe: *std.Build.Step.Compile) void {
    const moe_refusal = b.addRunArtifact(cli_exe);
    moe_refusal.addArgs(&.{ "run", "missing-dormant-moe-checkpoint", "--tokens", "1" });
    moe_refusal.setEnvironmentVariable("TF_CUDA_BATCH_INVARIANT_MOE", "1");
    moe_refusal.expectExitCode(2);
    moe_refusal.expectStdErrEqual(@import("../src/platform/cuda_moe_admission.zig").unsupported_message ++ "\n");
    b.step("test-cuda-moe-batch-invariant-cli-host", "Direct CUDA CLI refuses dormant mode before driver or checkpoint access").dependOn(&moe_refusal.step);
}

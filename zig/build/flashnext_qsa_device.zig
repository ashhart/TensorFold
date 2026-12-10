const std = @import("std");

pub fn steps(b: *std.Build, runner: *std.Build.Step.Compile) void {
    const qsa_fp8_pool_lanes = b.addRunArtifact(runner);
    qsa_fp8_pool_lanes.addArg("flashnext-qsa-fp8-pool-lanes");
    b.step("flashnext-qsa-fp8-pool-lanes", "FP8 QSA prep, pooling, paging, lane and score contracts").dependOn(&qsa_fp8_pool_lanes.step);
    const lifecycle = b.addRunArtifact(runner);
    lifecycle.addArg("flashnext-qsa-fp8-lifecycle");
    b.step("flashnext-qsa-fp8-lifecycle", "Qwen4 rollback and prefix restoration").dependOn(&lifecycle.step);
}

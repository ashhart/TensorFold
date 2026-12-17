//! Host test step for opt-in Qwen4 Metal zero-copy safetensors MoE layout, routing plan, and FP32 oracle.
const std = @import("std");

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe` runs this step's safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    const suite = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen4/metal_safetensors_moe_plan_test.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const desc = "Opt-in Qwen4 Metal zero-copy safetensors MoE alignment, routing plan, and NVFP4/FP8 oracle";
    const step = b.step("test-qwen4-metal-sf-plan-host", desc);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = suite })).step);
    test_step.dependOn(step);
}

//! Inkling 2 Mini's opt-in CUDA FP8 KV pages and image tower plan host checks (no GPU), Debug and ReleaseSafe.
const std = @import("std");

const roots = [_][]const u8{
    "zig/src/families/inkling2/cuda_kv8_pages_test.zig",
    "zig/src/families/inkling2/cuda_vision_plan_test.zig",
    "zig/src/families/inkling2/cuda_vision_launch_test.zig",
};

/// The tower sources whose launch sites and int indices the image plan models, embedded for its anchor checks.
const sources = [_][2][]const u8{
    .{ "ink2v_vision_cu", "zig/kernels/cuda/inkling2/vision.cu" },
    .{ "ink2v_vit_cu", "zig/kernels/cuda/vit.cu" },
    .{ "ink2v_vit_norm", "zig/kernels/cuda/vit_norm.cuh" },
    .{ "ink2v_attn_cu", "zig/kernels/cuda/prefill_attention.cu" },
    .{ "ink2v_attn_cuh", "zig/kernels/cuda/prefill_attention.cuh" },
    .{ "ink2v_vit_zig", "zig/src/cuda/vit.zig" },
    .{ "ink2v_abi_zig", "zig/src/cuda/abi.zig" },
};

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const step = b.step("test-inkling2-cuda-plan-host", "Inkling 2 Mini CUDA FP8 KV pages and pass reads, image tower scratch, step bounds and launches (Debug, ReleaseSafe)");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        for (roots) |root| {
            const module = @import("inkling2_host.zig").module(b, target, mode, root);
            for (sources) |src| module.addAnonymousImport(src[0], .{ .root_source_file = b.path(src[1]) });
            step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);
        }
    }
    test_step.dependOn(step);
}

//! Inkling 2 Mini's opt-in CUDA FP8 KV addresses and image framing host checks (no GPU), Debug and ReleaseSafe.
const std = @import("std");

const roots = [_][]const u8{
    "zig/src/families/inkling2/cuda_kv8_layout_test.zig",
    "zig/src/families/inkling2/cuda_vision_tiles_test.zig",
};

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const step = b.step("test-inkling2-kv8-host", "Inkling 2 Mini CUDA FP8 KV row addresses and image tile framing (Debug, ReleaseSafe)");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        for (roots) |root| {
            const module = @import("inkling2_host.zig").module(b, target, mode, root);
            step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);
        }
    }
    test_step.dependOn(step);
    @import("inkling2_cuda_plan_host.zig").tests(b, target, test_step);
}

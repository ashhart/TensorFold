//! The MLX quantizer's and `tensorfold merge`'s host checks: tf-merge-check and its tests, on every OS.

const std = @import("std");

/// `tf-merge-check` and the tests of the MLX quantizer and the folder merge: host only, no model, no GPU.
pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    const merge_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lora_merge_dir.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const merge_test_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lora_merge_dir.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
    });
    const merge_tests = b.addRunArtifact(b.addTest(.{ .root_module = merge_test_mod }));
    b.step("test-merge", "tensorfold merge: synthetic-tensor and folder tests (no model, no GPU)").dependOn(&merge_tests.step);
    const runtime_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/runtime_lora.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
    });
    const runtime_tests = b.addRunArtifact(b.addTest(.{ .root_module = runtime_mod }));
    b.step("test-runtime-lora", "Runtime PEFT overlays: exact host arithmetic, identities and refusal without a model or GPU").dependOn(&runtime_tests.step);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .debug, .link_libc = true });
    const keys = b.createModule(.{ .root_source_file = b.path("zig/src/core/runtime_lora_cache_test.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    b.step("test-runtime-lora-cache-host", "Runtime adapters: registry, cache identity and prompt-store isolation over 16 adapters").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = keys, .filters = &.{"runtime lora"} })).step);
    const merge_check = b.addExecutable(.{ .name = "tf-merge-check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/merge_check.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "lora_merge", .module = merge_mod }},
    }) });
    const about = "Identity and precision gates of tensorfold merge on a base, an adapter and the merged folder, or the quantizer against shipped tensors";
    b.step("tf-merge-check", about).dependOn(&b.addInstallArtifact(merge_check, .{}).step);
}

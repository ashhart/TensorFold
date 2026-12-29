//! The HIP DFlash2 drafter's GPU checks: reference checkpoints and cases come from the environment, not the cache.
const std = @import("std");
const hydrox = @import("hip.zig");

/// The drafter's first round against reference taps and served BF16 WMMA parity (TF_DRAFT_PARITY_*), on a device.
pub fn parity(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, gpu: hydrox.Engine) void {
    const core = gpu.hip.import_table.get("core").?;
    const draft_parity = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/hip_serve/draft/parity_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = gpu.hip }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = gpu.lanes }, .{ .name = "hip_serve", .module = gpu.serve } },
    }) });
    const draft_parity_run = b.addRunArtifact(draft_parity);
    draft_parity_run.has_side_effects = true; // the checkpoints and cases TF_DRAFT_PARITY_* name are not cached inputs
    const wmma_parity = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/qwen35/draft_wmma_parity_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = gpu.hip }, .{ .name = "lanes", .module = gpu.lanes }, .{ .name = "hip_serve", .module = gpu.serve }, .{ .name = "qwen3_5", .module = gpu.family } },
    }) });
    const wmma_parity_run = b.addRunArtifact(wmma_parity);
    wmma_parity_run.has_side_effects = true;
    const parity_build = b.step("draft-parity-hip-gpu-build", "Compile the DFlash2 drafter's parity checks without running them");
    parity_build.dependOn(&draft_parity.step);
    parity_build.dependOn(&wmma_parity.step);
    const parity_run = b.step("draft-parity-hip-gpu-test", "The DFlash2 drafter's first-round and served BF16 WMMA parity checks (TF_DRAFT_PARITY_*)");
    parity_run.dependOn(&draft_parity_run.step);
    parity_run.dependOn(&wmma_parity_run.step);
    b.step("draft-wmma-parity-hip-gpu-build", "Compile the served BF16 WMMA drafter parity check without running it").dependOn(&wmma_parity.step);
    b.step("draft-wmma-parity-hip-gpu-test", "Served BF16 WMMA drafter parity check (exact target tokens and logit fingerprints)").dependOn(&wmma_parity_run.step);
}

/// Host tests for DFlash2 draft selection, calibration, checkpoint loading, projection scoping, and wave32 admission.
pub fn hostTests(b: *std.Build, host: hydrox.Engine, test_step: *std.Build.Step) void {
    const core = host.hip.import_table.get("core").?;
    const fused_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_draft_fused.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = host.hip }, .{ .name = "core", .module = core } },
    });
    const fused_run = b.addRunArtifact(b.addTest(.{ .root_module = fused_mod }));
    const subgrid_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_draft_subgrid.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = host.hip }, .{ .name = "core", .module = core } },
    });
    const subgrid_run = b.addRunArtifact(b.addTest(.{ .root_module = subgrid_mod }));
    const parity_check = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/hip_serve/draft/parity_gpu_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = host.hip }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = host.lanes }, .{ .name = "hip_serve", .module = host.serve } },
    }) });
    const wmma_parity_check = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/qwen35/draft_wmma_parity_gpu_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = host.hip }, .{ .name = "lanes", .module = host.lanes }, .{ .name = "hip_serve", .module = host.serve }, .{ .name = "qwen3_5", .module = host.family } },
    }) });
    test_step.dependOn(&fused_run.step);
    test_step.dependOn(&subgrid_run.step);
    const step = b.step("test-hip-draft-host", "HIP DFlash2 host unit tests (selection, weights, calibration, scoping, wave32)");
    step.dependOn(&fused_run.step);
    step.dependOn(&subgrid_run.step);
    step.dependOn(&parity_check.step);
    step.dependOn(&wmma_parity_check.step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.serve })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.hip, .filters = &.{ "draft", "wave64", "bf16 projection" } })).step);
}

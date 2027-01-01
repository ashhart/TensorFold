//! CPU references for the CUDA contracts: Flash Next writeback, utility, row-best and QSA, rows, windows and FP64.
const std = @import("std");

/// Each contract reference joins test-cuda-host and its own step; none needs a GPU.
pub fn steps(b: *std.Build, host: std.Build.ResolvedTarget, cuda: *std.Build.Module, mods: anytype, step: *std.Build.Step) void {
    const grouped = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_tfq5_grouped.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    b.step("test-tfq5-grouped-contract-host", "TFQ5 native BF16 contract hooks, rate coverage and input bytes").dependOn(&grouped.step);
    step.dependOn(&grouped.step);
    @import("qmmf_exact_host.zig").steps(b, cuda, mods.core, step);
    const mhc = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/mhc_ref.zig"),
        .target = host,
        .optimize = .debug,
    }) }));
    step.dependOn(&mhc.step);
    const mhc_sig = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/mhc_sig.zig"),
        .target = host,
    }) }));
    step.dependOn(&mhc_sig.step);
    const loop_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/loop_ref.zig"),
        .target = host,
        .optimize = .debug,
    }) }));
    step.dependOn(&loop_ref.step);
    const loop_sig = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/loop_sig.zig"),
        .target = host,
    }) }));
    step.dependOn(&loop_sig.step);
    const loop_contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_loop.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    b.step("test-loop-contract-host", "Loop contract FP32 bit comparisons without a GPU").dependOn(&loop_contract.step);
    step.dependOn(&loop_contract.step);
    const mhc_sums = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_mhc_sums.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    b.step("test-mhc-sums-host", "mHC FP32 accumulator stress without a device").dependOn(&mhc_sums.step);
    step.dependOn(&mhc_sums.step);
    const glm_fact = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_nvfp4_glm_host.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    b.step("test-glm-fact-contract-host", "Actual factored-expert contract envelope at GLM shapes without devices").dependOn(&glm_fact.step);
    step.dependOn(&glm_fact.step);
    const drama3_fp8 = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_drama3_fp8_routed.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    b.step("test-drama3-fp8-contract-host", "Drama 3 FP8 gate-up's error bound without a GPU").dependOn(&drama3_fp8.step);
    step.dependOn(&drama3_fp8.step);
    const writeback_contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_flashnext_writeback.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    step.dependOn(&writeback_contract.step);
    const set_pair = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_set_pair.zig"), .target = host, .optimize = .debug }) }));
    b.step("test-contract-set-pair-host", "Contract sets set up in pairs: a failing second set releases the first").dependOn(&set_pair.step);
    step.dependOn(&set_pair.step);
    @import("cuda_row_contracts.zig").host(b, host, cuda, mods.core, step);
    @import("cuda_window_host.zig").steps(b, host, step);
    const utility_contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_utility_ref.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = mods.core }},
    }) }));
    step.dependOn(&utility_contract.step);
    const flash_contract = b.step("test-flashnext-contract-host", "Flash Next contract stress and rounding references without a GPU");
    flash_contract.dependOn(&writeback_contract.step);
    const roce_sum = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_roce_sum_host.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    b.step("test-flashnext-roce-sum-contract-host", "Flash Next TP2 roce_sum_f32's record, cases, oracle and controls").dependOn(&roce_sum.step);
    step.dependOn(&roce_sum.step);
    flash_contract.dependOn(&roce_sum.step);
    flash_contract.dependOn(&utility_contract.step);
    const row_best_contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_row_best_ref.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = mods.core }},
    }) }));
    step.dependOn(&row_best_contract.step);
    flash_contract.dependOn(&row_best_contract.step);
    const qsa_contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_qsa_ref.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = mods.core }},
    }) }));
    step.dependOn(&qsa_contract.step);
    flash_contract.dependOn(&qsa_contract.step);
    @import("cuda_window_host.zig").contracts(b, host, cuda, mods.core, step);
    const moss_contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_moss_image_ref.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    b.step("test-moss-contract-host", "MOSS-Image contract references' float64 silu against fp32 expf, no GPU").dependOn(&moss_contract.step);
    step.dependOn(&moss_contract.step);
    const tfq3_mma = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_tfq3_mma_host.zig"),
        .target = host,
        .optimize = .safe,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    b.step("test-tfq3-mma-contract-host", "TFQ3 MMA MoE contract decode, plans, intervals and stress sums without a GPU").dependOn(&tfq3_mma.step);
    step.dependOn(&tfq3_mma.step);
    const tfq3_grouped = @import("tfq3_grouped_cuda_host.zig").step(b, host, cuda, mods.core);
    if (tfq3_grouped) |run_grouped| step.dependOn(run_grouped);
    const nd_common = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_nemotron_decision_common.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = mods.core },
            .{ .name = "nemotron", .module = mods.nemotron },
            .{ .name = "nemotron_decision", .module = @import("cuda_engines.zig").nemotronDecisionModule(b, host, .debug, cuda, mods.core) },
        },
    }) }));
    step.dependOn(&nd_common.step);
    const reference_step = b.step("test-cuda-reference", "CUDA's FP64 comparison with CPU-only readback (no GPU)");
    const projection_step = b.step("test-cuda-projection-fixture", "Projection fixture dispatch controls with CPU-only CUDA calls");
    for ([_]std.builtin.OptimizeMode{ .debug, .fast }) |mode| {
        const reference = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/cuda/quant_ref_host_tests.zig"),
            .target = host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
        }) }));
        step.dependOn(&reference.step);
        reference_step.dependOn(&reference.step);
        const projection = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/cuda/projection_f32_host_tests.zig"),
            .target = host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
        }) }));
        step.dependOn(&projection.step);
        projection_step.dependOn(&projection.step);
    }
}

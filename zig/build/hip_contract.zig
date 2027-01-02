//! The kernel contract on HIP: tf-hip-kernel-contract, its controls' code object, and every served chip's objects.
const std = @import("std");
const hip = @import("hip.zig");
const limits = @import("../src/core/contract/limits.zig");

pub const Options = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    hipcc: hip.Hipcc,
    arch: []const u8,
    /// The HIP backend over -Dhip-arch's kernels, and over stub kernels for the host build.
    gpu: *std.Build.Module,
    host: *std.Build.Module,
    test_step: *std.Build.Step,
    lighton_gpu: *std.Build.Module,
    lighton_host: *std.Build.Module,
    prefill_negative: bool = false,
};

fn prefillHost(b: *std.Build, all: *std.Build.Step, old: bool) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/hip/prefill_nonfinite_host.zig"), .target = b.graph.host, .link_libc = true, .link_libcpp = true });
    root.addIncludePath(b.path("zig/kernels/hip"));
    root.addCSourceFile(.{ .file = b.path("zig/tests/hip/prefill_nonfinite_host.cpp"), .flags = if (old) &.{ "-std=c++17", "-ffp-contract=off", "-DTF_PREFILL_OLD" } else &.{ "-std=c++17", "-ffp-contract=off" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-hip-prefill-nonfinite-host", "HIP prompt underflow and FP64 exceptional classes without a device").dependOn(&run.step);
    all.dependOn(&run.step);
}

fn moeSelectHost(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const headers = b.addWriteFiles();
    for ([_][]const u8{ "hip/hip_bfloat16.h", "hip/hip_fp16.h" }) |name| _ = headers.add(name, "");
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/hip/moe_select_host.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true, .link_libcpp = true });
    root.addIncludePath(headers.getDirectory());
    root.addIncludePath(b.path("zig/kernels/hip"));
    root.addCSourceFile(.{ .file = b.path("zig/tests/hip/moe_select_host.cpp"), .flags = &.{ "-std=c++20", "-ffp-contract=off" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-hip-moe-select-host", "The production HIP router selector on NaN, tied and infinite logits without a device").dependOn(&run.step);
    all.dependOn(&run.step);
}

fn nvfp4WmmaHost(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const headers = b.addWriteFiles();
    const hip_stub =
        \\#pragma once
        \\#include <cmath>
        \\#include <cstdint>
        \\#include <cstring>
        \\#define __device__
        \\#define __global__
        \\#define __shared__
        \\#define __forceinline__ inline
        \\#define __launch_bounds__(...)
        \\#define __bf16 uint16_t
        \\struct dim3 { unsigned x, y, z; };
        \\inline dim3 threadIdx{0, 0, 0}, blockIdx{0, 0, 0}, blockDim{1, 1, 1}, gridDim{1, 1, 1};
        \\inline uint64_t __ballot(bool p) { return p ? 1ull : 0ull; }
        \\inline int __builtin_amdgcn_readfirstlane(int v) { return v; }
        \\inline float __builtin_amdgcn_cvt_f32_fp8(unsigned, int) { return 0.f; }
        \\inline void __builtin_amdgcn_fence(int, const char*, const char*) {}
        \\inline void __builtin_amdgcn_s_barrier() {}
        \\inline void __builtin_amdgcn_s_sleep(int) {}
        \\inline int min(int a, int b) { return a < b ? a : b; }
        \\inline void __syncthreads() {}
        \\inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, sizeof(u)); return u; }
        \\inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }
        \\inline unsigned __builtin_amdgcn_perm(unsigned hi, unsigned lo, unsigned sel) {
        \\    unsigned out = 0;
        \\    for (int i = 0; i < 4; ++i) {
        \\        unsigned s = (sel >> (i * 8)) & 0xffu;
        \\        unsigned byte = (s < 4u) ? ((lo >> (s * 8u)) & 0xffu) : ((hi >> ((s - 4u) * 8u)) & 0xffu);
        \\        out |= byte << (i * 8u);
        \\    }
        \\    return out;
        \\}
        \\
    ;
    _ = headers.add("hip/hip_runtime.h", hip_stub);
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/hip/nvfp4_wmma_host.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true, .link_libcpp = true });
    root.addIncludePath(headers.getDirectory());
    root.addIncludePath(b.path("zig/kernels/hip"));
    root.addCSourceFile(.{ .file = b.path("zig/tests/hip/nvfp4_wmma_host.cpp"), .flags = &.{ "-std=c++20", "-ffp-contract=off", "-DTF_WAVE=32", "-DTF_MATRIX=1" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-nvfp4-wmma-host", "Production NVFP4 WMMA SwiGLU rounding, unscaled dequant and post-group scale placement without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
    if (b.top_level_steps.get("hip-host-test")) |host_test| host_test.step.dependOn(&run.step);
}

fn mgAttnBoundaryHost(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const headers = b.addWriteFiles();
    const hip_stub =
        \\#pragma once
        \\#include <cmath>
        \\#include <cstdint>
        \\#define __host__
        \\#define __device__
        \\#define __global__
        \\#define __shared__
        \\#define __forceinline__ inline
        \\#define __launch_bounds__(...)
        \\#define __bf16 uint16_t
        \\struct dim3 { unsigned x, y, z; };
        \\struct int2 { int x, y; };
        \\struct uint2 { unsigned x, y; };
        \\struct uint4 { unsigned x, y, z, w; };
        \\struct float4 { float x, y, z, w; };
        \\inline dim3 threadIdx{0, 0, 0}, blockIdx{0, 0, 0}, blockDim{1, 1, 1}, gridDim{1, 1, 1};
        \\inline uint64_t __ballot(bool p) { return p ? 1ull : 0ull; }
        \\inline int __builtin_amdgcn_readfirstlane(int v) { return v; }
        \\inline void __syncthreads() {}
        \\
    ;
    _ = headers.add("hip/hip_runtime.h", hip_stub);
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/hip/mg_attn_boundary_host.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true, .link_libcpp = true });
    root.addIncludePath(headers.getDirectory());
    root.addIncludePath(b.path("zig/kernels/hip"));
    root.addCSourceFile(.{ .file = b.path("zig/tests/hip/mg_attn_boundary_host.cpp"), .flags = &.{ "-std=c++20", "-fno-fast-math", "-ffp-contract=off", "-DTF_WAVE=32", "-DTF_MATRIX=1", "-DTF_DEVICE_WMMA_GFX12=0" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-mg-attn-boundary-host", "Muse Glimmer attention 32-key online softmax, chunk boundaries and CUDA math parity without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
    if (b.top_level_steps.get("hip-host-test")) |host_test| host_test.step.dependOn(&run.step);
}

/// hip-kernel-contract (gates 1-5 on this GPU), hip-kernel-contract-objects and hip-kernel-contract-limits (no GPU).
pub fn steps(b: *std.Build, o: Options) void {
    prefillHost(b, o.test_step, o.prefill_negative);
    moeSelectHost(b, o.test_step, o.optimize);
    nvfp4WmmaHost(b, o.test_step, o.optimize);
    mgAttnBoundaryHost(b, o.test_step, o.optimize);
    const pair_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_relu2_pair.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = o.host }, .{ .name = "core", .module = o.host.import_table.get("core").? } },
    }), .filters = &.{"HIP pair contract:"} }));
    pair_host.has_side_effects = true;
    o.test_step.dependOn(&pair_host.step);
    b.step("test-hip-pair-contract-host", "Paired projection simulation without uninitialized magnitude reads or GPU calls").dependOn(&pair_host.step);
    const mapped_cleanup_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_mapped.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = o.host },
            .{ .name = "core", .module = o.host.import_table.get("core").? },
            .{ .name = "hip_controls", .module = controls(b, "", null, null) },
        },
    }) }));
    o.test_step.dependOn(&mapped_cleanup_host.step);
    const mapped_admission_host = b.addRunArtifact(b.addTest(.{ .root_module = o.host, .filters = &.{ "mapped host admission:", "mapped host kernel probe:" } }));
    o.test_step.dependOn(&mapped_admission_host.step);
    const mapped_cleanup = b.step("test-hip-mapped-cleanup-host", "Mapped HIP admission probes and cleanup failures without a device");
    mapped_cleanup.dependOn(&mapped_cleanup_host.step);
    mapped_cleanup.dependOn(&mapped_admission_host.step);
    const select_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_select.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = o.host }, .{ .name = "core", .module = o.host.import_table.get("core").? } },
    }) }));
    o.test_step.dependOn(&select_host.step);
    const select_what = "Which entry and records `image <group>` runs, and its exit status, on fixtures without a GPU";
    b.step("test-hip-contract-select-host", select_what).dependOn(&select_host.step);
    const index_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_flashnext_index.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = o.host }, .{ .name = "core", .module = o.host.import_table.get("core").? } },
    }), .filters = &.{"index select oracle:"} }));
    o.test_step.dependOn(&index_host.step);
    b.step("test-flashnext-index-contract-hip-host", "The index select contract's oracle on tie and order fixtures without a GPU").dependOn(&index_host.step);
    const ple_anchor_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_ple_anchor.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = o.host }, .{ .name = "core", .module = o.host.import_table.get("core").? } },
    }), .filters = &.{"PLE anchor contract:"} }));
    const sparse_batch_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_sparse_lanes_batch.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = o.host }, .{ .name = "core", .module = o.host.import_table.get("core").? } },
    }), .filters = &.{"sparse lanes batch contract:"} }));
    const fnx_batch_contract = b.step("test-flashnext-batch-contract-hip-host", "Independent PLE anchor and batched sparse-lanes HIP contract references without a GPU");
    for ([_]*std.Build.Step{ &ple_anchor_host.step, &sparse_batch_host.step }) |st| {
        fnx_batch_contract.dependOn(st);
        o.test_step.dependOn(st);
    }
    const exl3_hc_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_exl3_hc.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = o.host }, .{ .name = "core", .module = o.host.import_table.get("core").? } },
    }) }));
    const exl3_m24_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_exl3_mul24.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = o.host }, .{ .name = "core", .module = o.host.import_table.get("core").? } },
    }) }));
    o.test_step.dependOn(&exl3_hc_host.step);
    o.test_step.dependOn(&exl3_m24_host.step);
    const exl3_m24_step = b.step("test-exl3-mul24-contract-host", "EXL3 HC and mul24 contract references and negative-control checks without a GPU");
    exl3_m24_step.dependOn(&exl3_hc_host.step);
    exl3_m24_step.dependOn(&exl3_m24_host.step);
    const lighton_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_lighton_ref_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "core", .module = o.host.import_table.get("core").? }},
    }) }));
    b.step("test-lighton-hip-contract-host", "Independent LightOn HIP contract references without a device").dependOn(&lighton_ref.step);
    o.test_step.dependOn(&lighton_ref.step);
    // one family module for every host test binary, so none holds config.zig twice
    const fam = family(b, b.graph.host, .Debug, o.host);
    const ink_plan = b.addRunArtifact(b.addTest(.{ .root_module = inkling2(b, b.graph.host, .Debug, o.host, fam) }));
    const ink_layout = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_inkling2_fill.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{ .{ .name = "core", .module = o.host.import_table.get("core").? }, .{ .name = "inkling2_hip", .module = inkling2(b, b.graph.host, .Debug, o.host, fam) } },
    }) }));
    const ink_refusals = b.addRunArtifact(b.addTest(.{ .root_module = refusals(b, o.lighton_host) }));
    const ink_weights = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/hip_weights.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = o.host }, .{ .name = "core", .module = o.host.import_table.get("core").? } },
    }) }));
    const ink_state = b.addRunArtifact(b.addTest(.{ .root_module = state(b, b.graph.host, .Debug, o.host, fam, "zig/src/families/inkling2/hip_engine.zig"), .filters = &.{ "inkling2 hip state:", "hip snapshot walk:" } }));
    b.step("test-inkling2-hip-state-host", "Inkling 2 Mini's HIP stream state: sizes, slots, refusals and snapshot copies over a recording runtime").dependOn(&ink_state.step);
    const ink_step = b.step("test-inkling2-hip-host", "Inkling 2's HIP attention plan, contract layouts, serve-flag refusals, text weights and stream state without a device");
    for ([_]*std.Build.Step{ &ink_plan.step, &ink_layout.step, &ink_refusals.step, &ink_weights.step, &ink_state.step }) |st| {
        ink_step.dependOn(st);
        o.test_step.dependOn(st);
    }
    const loop_plan = b.addRunArtifact(b.addTest(.{ .root_module = inkling2Loop(b, b.graph.host, .Debug, o.host, fam) }));
    const loop_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_inkling2_loop_ref.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{ .{ .name = "core", .module = o.host.import_table.get("core").? }, .{ .name = "inkling2_loop_hip", .module = inkling2Loop(b, b.graph.host, .Debug, o.host, fam) } },
    }) }));
    const loop_step = b.step("test-inkling2-loop-hip-host", "Inkling 2's HIP loop launches and their named baselines' host model without a device");
    for ([_]*std.Build.Step{ &loop_plan.step, &loop_ref.step }) |st| {
        loop_step.dependOn(st);
        o.test_step.dependOn(st);
    }
    const experts_plan = b.addRunArtifact(b.addTest(.{ .root_module = inkling2Experts(b, b.graph.host, .Debug, o.host, fam) }));
    const experts_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_inkling2_experts_ref.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{ .{ .name = "inkling2_loop_model", .module = loopModel(b, b.graph.host, .Debug) }, .{ .name = "core", .module = o.host.import_table.get("core").? } },
    }) }));
    const experts_step = b.step("test-inkling2-experts-hip-host", "Inkling 2's HIP expert launches and their loop_model reference without a device");
    for ([_]*std.Build.Step{ &experts_plan.step, &experts_ref.step }) |st| {
        experts_step.dependOn(st);
        o.test_step.dependOn(st);
    }
    const dense_plan = b.addRunArtifact(b.addTest(.{ .root_module = inkling2Dense(b, b.graph.host, .Debug, o.host, fam) }));
    const dense_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_inkling2_dense_ref.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{ .{ .name = "core", .module = o.host.import_table.get("core").? }, .{ .name = "inkling2_dense_hip", .module = inkling2Dense(b, b.graph.host, .Debug, o.host, fam) } },
    }) }));
    const dense_step = b.step("test-inkling2-dense-hip-host", "Inkling 2's HIP dense launches and HIP-DOT-Q4's host model without a device");
    for ([_]*std.Build.Step{ &dense_plan.step, &dense_ref.step }) |st| {
        dense_step.dependOn(st);
        o.test_step.dependOn(st);
    }
    const logits_dense = inkling2Dense(b, b.graph.host, .Debug, o.host, fam);
    const logits_plan = b.addRunArtifact(b.addTest(.{ .root_module = inkling2Logits(b, b.graph.host, .Debug, o.host, logits_dense) }));
    const logits_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_inkling2_logits_ref.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{
            .{ .name = "core", .module = o.host.import_table.get("core").? },
            .{ .name = "inkling2_dense_hip", .module = logits_dense },
            .{ .name = "inkling2_logits_hip", .module = inkling2Logits(b, b.graph.host, .Debug, o.host, logits_dense) },
        },
    }) }));
    const logits_step = b.step("test-inkling2-logits-hip-host", "Inkling 2's HIP logits launches and the softcap and pick host models without a device");
    for ([_]*std.Build.Step{ &logits_plan.step, &logits_ref.step }) |st| {
        logits_step.dependOn(st);
        o.test_step.dependOn(st);
    }
    const conv_plan = b.addRunArtifact(b.addTest(.{ .root_module = inkling2Conv(b, b.graph.host, .Debug, o.host, fam) }));
    const conv_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_inkling2_conv_ref.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{
            .{ .name = "core", .module = o.host.import_table.get("core").? },
            .{ .name = "inkling2_conv_hip", .module = inkling2Conv(b, b.graph.host, .Debug, o.host, fam) },
        },
    }) }));
    const conv_step = b.step("test-inkling2-conv-hip-host", "Inkling 2's HIP conv, rewind and router launches and their host models without a device");
    for ([_]*std.Build.Step{ &conv_plan.step, &conv_ref.step }) |st| {
        conv_step.dependOn(st);
        o.test_step.dependOn(st);
    }
    const norms_plan = b.addRunArtifact(b.addTest(.{ .root_module = inkling2Norms(b, b.graph.host, .Debug, o.host, fam) }));
    const norms_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_inkling2_norms_ref.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{
            .{ .name = "core", .module = o.host.import_table.get("core").? },
            .{ .name = "inkling2_norms_hip", .module = inkling2Norms(b, b.graph.host, .Debug, o.host, fam) },
        },
    }) }));
    const norms_step = b.step("test-inkling2-norms-hip-host", "Inkling 2's HIP norm and residual launches and their W32 host models without a device");
    for ([_]*std.Build.Step{ &norms_plan.step, &norms_ref.step }) |st| {
        norms_step.dependOn(st);
        o.test_step.dependOn(st);
    }
    // the device check compiles in `test`; only its own step runs it, on the GPU
    const ink_device = b.addTest(.{ .root_module = state(b, o.target, .ReleaseSafe, o.host, family(b, o.target, .ReleaseSafe, o.host), "zig/src/families/inkling2/hip_snapshot_test.zig"), .filters = &.{"inkling2 hip snapshots on gfx1151:"} });
    o.test_step.dependOn(&ink_device.step);
    b.step("inkling2-hip-state-build", "Compile the Inkling 2 Mini HIP snapshot check without running it").dependOn(&ink_device.step);
    const ink_device_run = b.addRunArtifact(ink_device);
    ink_device_run.has_side_effects = true;
    b.step("inkling2-hip-state-test", "Inkling 2 Mini HIP stream snapshots saved, clobbered and restored byte for byte on the GPU").dependOn(&ink_device_run.step);
    const source = b.path("zig/kernels/hip/contract_controls.hip");
    const own = hip.compile(b, o.hipcc, o.arch, source, "contract_controls.hsaco");
    // main's TFQ6 scalar A8 kernels, strict as quant/tfq6_moe.hip builds: gate 3 holds the group's to their bytes
    const old = hip.compileStrict(b, o.hipcc, o.arch, b.path("zig/kernels/hip/contract_tfq6_old.hip"), "tfq6_old.hsaco");
    const exe = runner(b, o.target, o.optimize, o.gpu, o.lighton_gpu, controls(b, o.arch, own, old));
    const compiler = hip.hipccRun(b, o.hipcc.name, &.{"--version"});
    const version_file = compiler.captureStdOut(.{});
    const binding = b.addSystemCommand(&.{ "python3", "tools/zig/check_gfx942_compiler.py" });
    binding.addFileArg(version_file);
    binding.addFileArg(b.path("zig/src/core/contract/measurements/gfx942-compiler.txt"));
    if (std.mem.eql(u8, o.arch, "gfx942") or std.mem.startsWith(u8, o.arch, "gfx942:")) exe.step.dependOn(&binding.step);

    b.step("hip-kernel-contract-build", "Compile and install the HIP kernel contract without running a GPU").dependOn(&b.addInstallArtifact(exe, .{}).step);
    const install = b.addInstallArtifact(exe, .{});
    const build_only = "Build the kernel contract's HIP gates and controls (-Dhip-arch, no run)";
    b.step("tf-hip-kernel-contract", build_only).dependOn(&install.step);
    const run = b.addRunArtifact(exe);
    const gates = "Every registered HIP kernel through the contract's gates on this GPU, each control red";
    b.step("hip-kernel-contract", gates).dependOn(&run.step);
    const host_offload = b.addRunArtifact(exe);
    host_offload.addArg("host-offload");
    b.step("hip-host-offload-contract", "Strict mapped HIP embedding and tied-head contracts on this GPU").dependOn(&host_offload.step);
    const all = auditObjects(b, o.hipcc, .bringup);
    _ = all.addCopyFile(version_file, "gfx942/compiler-version.txt");
    const measured = auditObjects(b, o.hipcc, .measured);
    const to: std.Build.Step.InstallDir.Options = .{
        .source_dir = all.getDirectory(),
        .install_dir = .prefix,
        .install_subdir = "hsaco",
    };
    const dir = b.addInstallDirectory(to);
    dir.step.dependOn(&binding.step);
    const each = "Every target image and controls, including compiler-bound gfx942 images (hsaco/)";
    b.step("hip-kernel-contract-objects", each).dependOn(&dir.step);
    const audit = b.addRunArtifact(runner(b, b.graph.host, .Debug, o.host, o.lighton_host, controls(b, "", null, null)));
    audit.addArg("limits");
    audit.addDirectoryArg(measured.getDirectory());
    const fits = "Every registered HIP launch against the four measured RDNA chips; bringup exports stay separate";
    b.step("hip-kernel-contract-limits", fits).dependOn(&audit.step);
    // the runner compiles on any host against stub kernels, so `test` catches what only it reaches
    const host_runner = runner(b, b.graph.host, .Debug, o.host, o.lighton_host, controls(b, "", null, null));
    o.test_step.dependOn(&host_runner.step);
    const screen_checks = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/hip/contract_exl3_screen_check.zig"), .target = b.graph.host }) }));
    const bound_mod = b.createModule(.{ .root_source_file = b.path("zig/tests/hip/head_screen_bound_host.zig"), .target = b.graph.host, .link_libc = true, .link_libcpp = true });
    bound_mod.addIncludePath(b.path("zig/kernels/hip"));
    bound_mod.addCSourceFile(.{ .file = b.path("zig/tests/hip/head_screen_bound_host.cpp"), .flags = &.{ "-std=c++20", "-fno-fast-math", "-ffp-contract=off" } });
    const screen_bounds = b.addRunArtifact(b.addTest(.{ .root_module = bound_mod }));
    o.test_step.dependOn(&screen_bounds.step);
    if (b.top_level_steps.get("hip-host-test")) |host_test| host_test.step.dependOn(&screen_bounds.step);
    const screen_step = b.step("test-exl3-screen-contract-host", "Independent tie, bound, survivor, adversarial error-bound and nonfinite controls");
    screen_step.dependOn(&screen_checks.step);
    screen_step.dependOn(&screen_bounds.step);
    b.step("check-hip-kernel-contract-host", "Compile the complete HIP contract registry with inert kernels").dependOn(&host_runner.step);
    const matrix = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_tfq6_matrix.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    o.test_step.dependOn(&matrix.step);
    if (b.top_level_steps.get("hip-host-test")) |host_test| host_test.step.dependOn(&matrix.step);
    const reach = "TFQ6's scalar A8 contract shapes reach each strip path and both LDS capacity sides, without a GPU";
    b.step("test-hip-tfq6-matrix-host", reach).dependOn(&matrix.step);
    const mg_pre_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_mg_prefill_ref.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "core", .module = o.host.import_table.get("core").? }},
    }) }));
    o.test_step.dependOn(&mg_pre_ref.step);
    b.step("test-mg-prefill-contract-host", "Lossless Muse Glimmer NVFP4 prompt contract reference and records tests without a GPU").dependOn(&mg_pre_ref.step);
    const mg_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_muse_glimmer_ref.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "core", .module = o.host.import_table.get("core").? }},
    }) }));
    o.test_step.dependOn(&mg_ref.step);
    b.step("test-muse-glimmer-contract-host", "Muse Glimmer HIP contract float64 helpers without a GPU").dependOn(&mg_ref.step);
}

fn auditObjects(b: *std.Build, cc: hip.Hipcc, scope: @import("hip_audit_scope.zig").Scope) *std.Build.Step.WriteFile {
    const files = b.addWriteFiles();
    for (@import("hip_audit_scope.zig").arches(scope)) |arch| {
        _ = files.addCopyDirectory(hip.objectFiles(b, cc, arch).getDirectory(), arch, .{});
        const ctl = hip.compile(b, cc, arch, b.path("zig/kernels/hip/contract_controls.hip"), "contract_controls.hsaco");
        _ = files.addCopyFile(ctl, b.fmt("{s}/contract_controls.hsaco", .{arch}));
    }
    return files;
}

/// The family files Inkling 2's HIP launchers and state share (config, plan, names, loop, weights), in one module.
fn family(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip_mod: *std.Build.Module) *std.Build.Module {
    const root = b.path("zig/src/families/inkling2/hip_family.zig");
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "core", .module = hip_mod.import_table.get("core").? }, .{ .name = "hip", .module = hip_mod } };
    return b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .imports = imports });
}

/// Inkling 2's HIP attention launches over the HIP backend `hip_mod` and the family module `fam`.
fn inkling2(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip_mod: *std.Build.Module, fam: *std.Build.Module) *std.Build.Module {
    const root = b.path("zig/src/families/inkling2/hip_attention.zig");
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "hip", .module = hip_mod }, .{ .name = "inkling2_family", .module = fam } };
    return b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .imports = imports });
}

/// Inkling 2's HIP dense projections over the HIP backend `hip_mod` and the family module `fam`.
fn inkling2Dense(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip_mod: *std.Build.Module, fam: *std.Build.Module) *std.Build.Module {
    const root = b.path("zig/src/families/inkling2/hip_dense.zig");
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "hip", .module = hip_mod }, .{ .name = "inkling2_family", .module = fam } };
    return b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .imports = imports });
}

/// Inkling 2's HIP logits over the HIP backend `hip_mod` and `dense_mod`, whose `config` is the family's.
fn inkling2Logits(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip_mod: *std.Build.Module, dense_mod: *std.Build.Module) *std.Build.Module {
    const root = b.path("zig/src/families/inkling2/hip_logits.zig");
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "hip", .module = hip_mod }, .{ .name = "inkling2_dense_hip", .module = dense_mod } };
    return b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .imports = imports });
}

/// Inkling 2's HIP convs, rewind and router over the HIP backend `hip_mod` and the family module `fam`.
fn inkling2Conv(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip_mod: *std.Build.Module, fam: *std.Build.Module) *std.Build.Module {
    const root = b.path("zig/src/families/inkling2/hip_conv.zig");
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "hip", .module = hip_mod }, .{ .name = "inkling2_family", .module = fam } };
    return b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .imports = imports });
}

/// Inkling 2's HIP norms and residual mixes over the HIP backend `hip_mod` and the family module `fam`.
fn inkling2Norms(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip_mod: *std.Build.Module, fam: *std.Build.Module) *std.Build.Module {
    const root = b.path("zig/src/families/inkling2/hip_norms.zig");
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "hip", .module = hip_mod }, .{ .name = "inkling2_family", .module = fam } };
    return b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .imports = imports });
}

/// Inkling 2 Mini's HIP stream state rooted at `root`, over `hip_mod` (its runtime only), `fam` and the attention plan.
fn state(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip_mod: *std.Build.Module, fam: *std.Build.Module, root: []const u8) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path(root),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip_mod },
            .{ .name = "core", .module = hip_mod.import_table.get("core").? },
            .{ .name = "inkling2_family", .module = fam },
            .{ .name = "inkling2_hip", .module = inkling2(b, target, optimize, hip_mod, fam) },
        },
    });
}

/// Inkling 2 Mini's HIP refusals through the host's hook, over the host build's `engine_api` and `hip_serve`.
fn refusals(b: *std.Build, family_mod: *std.Build.Module) *std.Build.Module {
    const api = family_mod.import_table.get("engine_api").?;
    const serve = family_mod.import_table.get("hip_serve").?;
    const families = b.createModule(.{
        .root_source_file = b.path("zig/src/native/hip_families.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "hip_serve", .module = serve } },
    });
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/hip_native_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "hip_families", .module = families } },
    });
}

/// Inkling 2's HIP loop launches (message, gate) over the HIP backend `hip_mod` and the family module `fam`.
fn inkling2Loop(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip_mod: *std.Build.Module, fam: *std.Build.Module) *std.Build.Module {
    const root = b.path("zig/src/families/inkling2/hip_loop.zig");
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "hip", .module = hip_mod }, .{ .name = "inkling2_family", .module = fam } };
    return b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .imports = imports });
}

/// Inkling 2's HIP expert launches over `hip_mod` and `fam`; `core` reads the fixture headers its tests check.
fn inkling2Experts(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip_mod: *std.Build.Module, fam: *std.Build.Module) *std.Build.Module {
    const root = b.path("zig/src/families/inkling2/hip_experts.zig");
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "hip", .module = hip_mod }, .{ .name = "core", .module = hip_mod.import_table.get("core").? }, .{ .name = "inkling2_family", .module = fam } };
    return b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .imports = imports });
}

/// Inkling 2's serial reference (std and bf16_round only), the experts' contract compares against bit for bit.
fn loopModel(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/loop_model.zig"), .target = target, .optimize = optimize });
}

/// The controls' and main's TFQ6 kernels' code objects as the `hip_controls` module (empty without hipcc).
fn controls(b: *std.Build, arch: []const u8, object: ?std.Build.LazyPath, old: ?std.Build.LazyPath) *std.Build.Module {
    const files = b.addWriteFiles();
    if (object) |obj| _ = files.addCopyFile(obj, "controls.hsaco") else _ = files.add("controls.hsaco", "");
    if (old) |obj| _ = files.addCopyFile(obj, "tfq6_old.hsaco") else _ = files.add("tfq6_old.hsaco", "");
    const bytes = "pub const bytes align(8) = @embedFile(\"controls.hsaco\").*;\npub const tfq6_old align(8) = @embedFile(\"tfq6_old.hsaco\").*;\n";
    const src = b.fmt("pub const arch = \"{s}\";\n{s}", .{ arch, bytes });
    return b.createModule(.{ .root_source_file = files.add("controls.zig", src) });
}

fn runner(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    hip_mod: *std.Build.Module,
    lighton_mod: *std.Build.Module,
    ctl: *std.Build.Module,
) *std.Build.Step.Compile {
    const shaders = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("glm_ocr_shaders.zig", "const hip = @import(\"hip\");\npub const arch = hip.kernels.arch;\npub const bytes = hip.kernels.images[@backingInt(hip.kernels.Group.glm_ocr)];\n"),
        .imports = &.{.{ .name = "hip", .module = hip_mod }},
    });
    const ocr_ops = b.createModule(.{
        .root_source_file = b.path("zig/src/families/glm_ocr/hip_ops.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "hip", .module = hip_mod }, .{ .name = "glm_ocr_kernels", .module = shaders } },
    });
    const core_mod = hip_mod.import_table.get("core").?;
    const fam = family(b, target, optimize, hip_mod);
    const dense_mod = inkling2Dense(b, target, optimize, hip_mod, fam);
    return b.addExecutable(.{ .name = "tf-hip-kernel-contract", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "hip", .module = hip_mod },
            .{ .name = "core", .module = core_mod },
            .{ .name = "hip_controls", .module = ctl },
            .{ .name = "glm_ocr_ops", .module = ocr_ops },
            .{ .name = "lighton_ocr", .module = lighton_mod },
            .{ .name = "inkling2_hip", .module = inkling2(b, target, optimize, hip_mod, fam) },
            .{ .name = "inkling2_loop_hip", .module = inkling2Loop(b, target, optimize, hip_mod, fam) },
            .{ .name = "inkling2_experts_hip", .module = inkling2Experts(b, target, optimize, hip_mod, fam) },
            .{ .name = "inkling2_loop_model", .module = loopModel(b, target, optimize) },
            .{ .name = "inkling2_dense_hip", .module = dense_mod },
            .{ .name = "inkling2_logits_hip", .module = inkling2Logits(b, target, optimize, hip_mod, dense_mod) },
            .{ .name = "inkling2_conv_hip", .module = inkling2Conv(b, target, optimize, hip_mod, fam) },
            .{ .name = "inkling2_norms_hip", .module = inkling2Norms(b, target, optimize, hip_mod, fam) },
            .{ .name = "qwen_hip_vision", .module = @import("lighton_hip.zig").vision(b, target, optimize, hip_mod, core_mod, lighton_mod.import_table.get("lanes").?, lighton_mod.import_table.get("hip_serve").?) },
            .{ .name = "muse_glimmer_ops", .module = @import("muse_glimmer_hip.zig").ops(b, target, optimize, hip_mod) },
            .{ .name = "muse_glimmer_hip_vision", .module = @import("muse_glimmer_vision_hip.zig").module(b, target, optimize, hip_mod) },
        },
    }) });
}

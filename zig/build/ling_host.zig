//! Ling family host checks: config, weight map, fixtures, synth JSON and the CPU GGUF reader. No GPU.
const std = @import("std");

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/host_test.zig"),
        .target = target,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-ling-host", "Ling family package: config, names, tiny fixtures, synth JSON, grouped routing, KDA mixer, MLA RoPE and mixer").dependOn(&run.step);
    test_step.dependOn(&run.step);
    const fake_metal = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/native_metal_fake.zig"),
        .target = target,
    });
    const quant_fake_metal = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/native_quant_fake_metal.zig"),
        .target = target,
    });
    const ling_sources = b.createModule(.{
        .root_source_file = b.path("zig/kernels/metal/ling_sources.zig"),
        .target = target,
    });
    const fitq_core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/fitq.zig"),
        .target = target,
        .link_libc = true,
    });
    const fake_st = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("ling_init_fake_st.zig", "pub const fitq = @import(\"fitq\");\n"),
        .target = target,
        .imports = &.{.{ .name = "fitq", .module = fitq_core }},
    });
    const metal_init_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/native_kernels_init_test.zig"),
        .target = target,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = fake_metal },
            .{ .name = "ling_sources", .module = ling_sources },
            .{ .name = "safetensors", .module = fake_st },
        },
    });
    const metal_init_run = b.addRunArtifact(b.addTest(.{ .root_module = metal_init_mod }));
    b.step("test-ling-metal-init-host", "Ling Metal Bf16NaxPipes.load and initKernels partial-failure ownership tests under a counting fake").dependOn(&metal_init_run.step);
    test_step.dependOn(&metal_init_run.step);
    const quant_own_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/native_quant_ownership_test.zig"),
        .target = target,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = quant_fake_metal },
            .{ .name = "ling_sources", .module = ling_sources },
            .{ .name = "safetensors", .module = fake_st },
        },
    });
    const quant_own_run = b.addRunArtifact(b.addTest(.{ .root_module = quant_own_mod }));
    b.step("test-ling-metal-quant-ownership-host", "Ling Metal EXL3 NaxPipes.load and FITQ 2.0 Store.loadLayer ownership tests under a counting fake").dependOn(&quant_own_run.step);
    test_step.dependOn(&quant_own_run.step);
    const weights = b.createModule(.{ .root_source_file = b.path("zig/src/core/cpu_weights.zig"), .target = target });
    const cpu = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/cpu.zig"),
        .target = target,
        .imports = &.{.{ .name = "core", .module = weights }},
    });
    avx2Body(b, cpu, target);
    const cpu_run = b.addRunArtifact(b.addTest(.{ .root_module = cpu }));
    const sme2_run = b.addRunArtifact(b.addTest(.{ .root_module = cpu, .filters = &.{"SME2 CPU"} }));
    b.step("test-ling-sme2-host", "SME2 admission, exact portable contract and real GGUF pre-open refusals").dependOn(&sme2_run.step);
    const arm = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .gnu });
    const arm_weights = b.createModule(.{ .root_source_file = b.path("zig/src/core/cpu_weights.zig"), .target = arm });
    const arm_cpu = b.createModule(.{ .root_source_file = b.path("zig/src/families/ling/cpu.zig"), .target = arm, .imports = &.{.{ .name = "core", .module = arm_weights }} });
    const arm_tests = b.addTest(.{ .root_module = arm_cpu, .filters = &.{"SME2 CPU"}, .emit_object = true });
    _ = arm_tests.getEmittedBin();
    b.step("compile-ling-sme2-aarch64", "Compile the baseline aarch64 Linux capability and projection entry without execution").dependOn(&arm_tests.step);
    b.step("test-ling-cpu-host", "Ling CPU GGUF reader: names, views, metadata refusals, exact Q4_K/Q6_K/Q5_0 decode and projections").dependOn(&cpu_run.step);
    test_step.dependOn(&cpu_run.step);
    const release_weights = b.createModule(.{ .root_source_file = b.path("zig/src/core/cpu_weights.zig"), .target = target, .optimize = .ReleaseSafe });
    const release_cpu = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/cpu.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .imports = &.{.{ .name = "core", .module = release_weights }},
    });
    avx2Body(b, release_cpu, target);
    const decode = b.addExecutable(.{ .name = "ling-cpu-decode", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/ling_cpu_decode.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .imports = &.{.{ .name = "ling_cpu", .module = release_cpu }},
    }) });
    b.step("tf-ling-cpu-decode", "Greedy Ling-3.0-tiny decode on the CPU from the Q4_K_M GGUF and prompt token IDs")
        .dependOn(&b.addInstallArtifact(decode, .{}).step);
}

fn avx2Body(b: *std.Build, module: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    if (target.result.cpu.arch != .x86_64 or target.result.os.tag != .linux) return;
    module.link_libc = true;
    module.addCSourceFile(.{ .file = b.path("zig/src/families/ling/cpu_rows_avx2_dot.c"), .flags = &.{ "-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off" } });
}

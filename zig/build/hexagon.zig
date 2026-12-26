const std = @import("std");

const flags = &.{ "-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off", "-fno-vectorize", "-fno-slp-vectorize", "-Wall", "-Wextra", "-Werror" };

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget) void {
    const host = b.createModule(.{ .target = b.graph.host, .optimize = .ReleaseFast, .link_libc = true });
    host.addIncludePath(b.path("zig/kernels/hexagon"));
    host.addCSourceFiles(.{
        .files = &.{ "zig/kernels/hexagon/scale_kernel.c", "zig/tests/hexagon/test_scale_kernel.c" },
        .flags = flags,
    });
    const tests = b.addExecutable(.{ .name = "tf-hexagon-scale-host", .root_module = host });
    const host_step = b.step("test-hexagon-scale-host", "Run FP32 scale fixtures and contract controls on the CPU without the Hexagon SDK");
    host_step.dependOn(&b.addRunArtifact(tests).step);

    const rms_host = b.createModule(.{ .target = b.graph.host, .optimize = .ReleaseFast, .link_libc = true });
    rms_host.addIncludePath(b.path("zig/kernels/hexagon"));
    rms_host.addCSourceFiles(.{
        .files = &.{ "zig/kernels/hexagon/rms_kernel.c", "zig/tests/hexagon/test_rms_kernel.c" },
        .flags = flags,
    });
    rms_host.linkSystemLibrary("m", .{});
    const rms_tests = b.addExecutable(.{ .name = "tf-hexagon-rms-host", .root_module = rms_host });
    b.step("test-hexagon-rms-host", "Check the Gemma layer 0 RMS kernels and planted faults without the SDK").dependOn(&b.addRunArtifact(rms_tests).step);

    const qproj_host = b.createModule(.{ .target = b.graph.host, .optimize = .ReleaseFast, .link_libc = true });
    qproj_host.addIncludePath(b.path("zig/kernels/hexagon"));
    qproj_host.addCSourceFiles(.{
        .files = &.{ "zig/kernels/hexagon/qproj_kernel.c", "zig/tests/hexagon/test_qproj_kernel.c" },
        .flags = flags,
    });
    const qproj_tests = b.addExecutable(.{ .name = "tf-hexagon-qproj-host", .root_module = qproj_host });
    b.step("test-hexagon-qproj-host", "Check Gemma layer 0 Q4_0 projections and planted faults without the SDK")
        .dependOn(&b.addRunArtifact(qproj_tests).step);

    const qk_host = b.createModule(.{ .target = b.graph.host, .optimize = .ReleaseFast, .link_libc = true });
    qk_host.addIncludePath(b.path("zig/kernels/hexagon"));
    qk_host.addCSourceFiles(.{
        .files = &.{ "zig/kernels/hexagon/qk_rope_kernel.c", "zig/kernels/hexagon/rms_kernel.c", "zig/tests/hexagon/test_qk_rope_kernel.c" },
        .flags = flags,
    });
    qk_host.linkSystemLibrary("m", .{});
    const qk_tests = b.addExecutable(.{ .name = "tf-hexagon-qk-rope-host", .root_module = qk_host });
    b.step("test-hexagon-qk-rope-host", "Check Gemma layer 0 Q/K normalization and RoPE without the SDK")
        .dependOn(&b.addRunArtifact(qk_tests).step);

    const kv_cache_host = b.createModule(.{ .target = b.graph.host, .optimize = .ReleaseFast, .link_libc = true });
    kv_cache_host.addIncludePath(b.path("zig/kernels/hexagon"));
    kv_cache_host.addIncludePath(b.path("zig/tests/hexagon/sdk"));
    kv_cache_host.addCSourceFiles(.{
        .files = &.{ "zig/kernels/hexagon/rms_kernel.c", "zig/tests/hexagon/sdk/kv_cache.c", "zig/tests/hexagon/test_kv_cache.c" },
        .flags = flags,
    });
    kv_cache_host.linkSystemLibrary("m", .{});
    const cache_tests = b.addExecutable(.{ .name = "tf-hexagon-kv-cache-host", .root_module = kv_cache_host });
    b.step("test-hexagon-kv-cache-host", "Check Gemma layer 0 cache prefill and decode without the SDK")
        .dependOn(&b.addRunArtifact(cache_tests).step);

    const exp_host = b.createModule(.{ .target = b.graph.host, .optimize = .ReleaseFast, .link_libc = true });
    exp_host.addIncludePath(b.path("zig/kernels/hexagon"));
    exp_host.addCSourceFiles(.{
        .files = &.{ "zig/kernels/hexagon/exp32_kernel.c", "zig/tests/hexagon/test_exp32_kernel.c" },
        .flags = flags,
    });
    exp_host.linkSystemLibrary("m", .{});
    const exp_tests = b.addExecutable(.{ .name = "tf-hexagon-exp32-host", .root_module = exp_host });
    b.step("test-hexagon-exp32-host", "Check the 0-ulp binary32 exp used by Hexagon softmax and SwiGLU")
        .dependOn(&b.addRunArtifact(exp_tests).step);

    const swiglu_host = b.createModule(.{ .target = b.graph.host, .optimize = .ReleaseFast, .link_libc = true });
    swiglu_host.addIncludePath(b.path("zig/kernels/hexagon"));
    swiglu_host.addCSourceFiles(.{
        .files = &.{
            "zig/kernels/hexagon/exp32_kernel.c",
            "zig/kernels/hexagon/swiglu_kernel.c",
            "zig/tests/hexagon/test_swiglu_kernel.c",
        },
        .flags = flags,
    });
    swiglu_host.linkSystemLibrary("m", .{});
    const swiglu_tests = b.addExecutable(.{ .name = "tf-hexagon-swiglu-host", .root_module = swiglu_host });
    b.step("test-hexagon-swiglu-host", "Check the SwiGLU feed-forward contract and planted faults without the SDK")
        .dependOn(&b.addRunArtifact(swiglu_tests).step);

    const gqa_host = b.createModule(.{ .target = b.graph.host, .optimize = .ReleaseFast, .link_libc = true });
    gqa_host.addIncludePath(b.path("zig/kernels/hexagon"));
    gqa_host.addIncludePath(b.path("zig/tests/hexagon/sdk"));
    gqa_host.addCSourceFiles(.{
        .files = &.{
            "zig/kernels/hexagon/exp32_kernel.c",
            "zig/kernels/hexagon/gqa_attn_kernel.c",
            "zig/tests/hexagon/test_gqa_attn_kernel.c",
        },
        .flags = flags,
    });
    gqa_host.linkSystemLibrary("m", .{});
    const gqa_tests = b.addExecutable(.{ .name = "tf-hexagon-gqa-attn-host", .root_module = gqa_host });
    b.step("test-hexagon-gqa-attn-host", "Check grouped-query causal attention and its planted faults without the SDK")
        .dependOn(&b.addRunArtifact(gqa_tests).step);

    const host_contract = contractModules(b, b.graph.host, .debug);
    host_contract.runner.addIncludePath(b.path("zig/kernels/hexagon"));
    host_contract.runner.addCSourceFiles(.{
        .files = &.{ "zig/kernels/hexagon/scale_kernel.c", "zig/tests/hexagon/sdk/contract_call.c" },
        .flags = flags,
    });
    host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host_contract.runner })).step);
    host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host_contract.embeddings })).step);
    host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host_contract.checkpoint })).step);
    const runner = b.addExecutable(.{ .name = "tf-hexagon-contract", .root_module = contractModules(b, target, .ReleaseSafe).runner });
    b.step("hexagon-kernel-contract", "Build the Hexagon contract runner without a board or SDK").dependOn(&b.addInstallArtifact(runner, .{}).step);
}

fn contractModules(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) struct { runner: *std.Build.Module, embeddings: *std.Build.Module, checkpoint: *std.Build.Module } {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize });
    const embeddings = b.createModule(.{
        .root_source_file = b.path("zig/src/families/gemma4/gguf_embeddings.zig"),
        .target = target,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    const runner = b.createModule(.{
        .root_source_file = b.path("zig/tests/hexagon/contract_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = core },
            .{ .name = "gemma_embeddings", .module = embeddings },
        },
    });
    const checkpoint = addCheckpoint(b, runner, target, optimize, core);
    return .{ .runner = runner, .embeddings = embeddings, .checkpoint = checkpoint };
}

pub fn addCheckpoint(b: *std.Build, dest: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module) *std.Build.Module {
    const checkpoint = b.createModule(.{
        .root_source_file = b.path("zig/src/families/gemma4/gguf_checkpoint.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    dest.addImport("gemma_gguf", checkpoint);
    return checkpoint;
}

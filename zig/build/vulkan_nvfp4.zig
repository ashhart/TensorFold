//! Build steps for Qwen4 exact indexed NVFP4 Vulkan experts (host contract, device probe, SPIR-V assets).
const std = @import("std");
const vulkan_build = @import("vulkan.zig");
const qwen4_order = @import("qwen4_projection_order.zig");

const ShaderImage = struct { name: []const u8, defines: []const []const u8 };

const nvfp4_shader_images = [_]ShaderImage{
    .{ .name = "qwen4_nvfp4_experts", .defines = &.{} },
    .{ .name = "qwen4_nvfp4_experts_skip_tail", .defines = &.{"-DQWEN4_CONTROL_SKIP_TAIL"} },
    .{ .name = "qwen4_nvfp4_experts_rev_tree", .defines = &.{"-DQWEN4_CONTROL_REV_TREE"} },
    .{ .name = "qwen4_nvfp4_experts_skip_gs", .defines = &.{"-DQWEN4_CONTROL_SKIP_GS"} },
    .{ .name = "qwen4_nvfp4_experts_skip_unmapped", .defines = &.{"-DQWEN4_CONTROL_SKIP_UNMAPPED"} },
};

/// SDK-free ABI, shader policy and CPU oracle checks, registered in the default host suite.
pub fn hostTests(b: *std.Build, test_step: *std.Build.Step) void {
    // Host-only contract: pure-Zig ABI/oracle vs weight_only.h (C++) and core.quant.nvfp4 (f64), zero GPU.
    const src_files = b.addWriteFiles();
    _ = src_files.addCopyFile(b.path("zig/kernels/vulkan/qwen4_nvfp4_experts.comp"), "qwen4_nvfp4_experts.comp");
    const src_mod = b.createModule(.{
        .root_source_file = src_files.add("qwen4_nvfp4_source.zig",
            \\pub const qwen4_nvfp4_experts = @embedFile("qwen4_nvfp4_experts.comp");
            \\
        ),
    });
    const abi_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/vulkan/qwen4_nvfp4_abi.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    });
    const host_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/vulkan/qwen4_nvfp4_host_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "qwen4_nvfp4_abi", .module = abi_mod },
            .{ .name = "qwen4_nvfp4_source", .module = src_mod },
            .{ .name = "core", .module = vulkan_build.coreModule(b, b.graph.host, .debug) },
        },
    });
    qwen4_order.wire(b, host_mod);
    const abi_tests = b.addTest(.{ .root_module = abi_mod });
    const host_tests = b.addTest(.{ .root_module = host_mod });
    const host_step = b.step(
        "vulkan-nvfp4-host-test",
        "Qwen4 Vulkan NVFP4 ABI, shader source pins, and unfused oracle vs weight_only.h decoders and core.quant",
    );
    host_step.dependOn(&b.addRunArtifact(abi_tests).step);
    host_step.dependOn(&b.addRunArtifact(host_tests).step);
    test_step.dependOn(host_step);
}

pub fn steps(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    test_step: *std.Build.Step,
    vulkan: *std.Build.Module,
    o: vulkan_build.Options,
) void {
    // Host-only tests for the Vulkan bounded NVFP4 expert pool (A7) and standalone admission/routing/CLI (A8).
    const pool_core = vulkan_build.coreModule(b, b.graph.host, .debug);
    const pool_fsr = b.createModule(.{ .root_source_file = b.path("zig/src/core/fsr/fsr.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    const pool_vk = vulkan_build.module(b, b.graph.host, .debug, o);
    const pool_spirv = @import("qwen4_shaders.zig").module(b, null, null);
    const pool_ngram = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = b.graph.host });
    const pool_graph = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = b.graph.host });
    const pool_host_mod = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_vulkan_nvfp4_pool_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "vulkan", .module = pool_vk },
            .{ .name = "qwen4_spirv", .module = pool_spirv },
            .{ .name = "core", .module = pool_core },
            .{ .name = "fsr", .module = pool_fsr },
            .{ .name = "tokenizer", .module = pool_core.import_table.get("tokenizer").? },
            .{ .name = "hybrid_ngram", .module = pool_ngram },
            .{ .name = "hybrid_graph", .module = pool_graph },
        },
    });
    const standalone_qwen4_mod = b.createModule(.{
        .root_source_file = b.path("zig/vulkan_qwen4_standalone.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "vulkan", .module = pool_vk },
            .{ .name = "qwen4_spirv", .module = pool_spirv },
            .{ .name = "core", .module = pool_core },
            .{ .name = "fsr", .module = pool_fsr },
            .{ .name = "tokenizer", .module = pool_core.import_table.get("tokenizer").? },
            .{ .name = "hybrid_ngram", .module = pool_ngram },
            .{ .name = "hybrid_graph", .module = pool_graph },
        },
    });
    const cli_host_mod = b.createModule(.{
        .root_source_file = b.path("engines/vulkan_tf/src/qwen4_generate_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "qwen4_ultra", .module = standalone_qwen4_mod }},
    });
    const shader_host_mod = b.createModule(.{
        .root_source_file = b.path("zig/build/qwen4_shaders.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    });
    const pool_host_step = b.step(
        "vulkan-nvfp4-pool-host-test",
        "Qwen4 Vulkan bounded NVFP4 expert pool sizing, Adreno 1 GiB cap, windowing, CLI, and read-failure safety",
    );
    pool_host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pool_host_mod, .filters = &.{"Vulkan NVFP4 pool"} })).step);
    pool_host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = standalone_qwen4_mod, .filters = &.{"Vulkan NVFP4 pool"} })).step);
    pool_host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cli_host_mod, .filters = &.{"Vulkan NVFP4 pool"} })).step);
    pool_host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = shader_host_mod, .filters = &.{"Vulkan NVFP4 pool"} })).step);
    test_step.dependOn(pool_host_step);

    // Model-free Vulkan device probe (loads SPIR-V directory at runtime; cross-compiles without glslang).
    const probe = b.addExecutable(.{
        .name = "tf-vulkan-nvfp4-probe",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/vulkan/qwen4_nvfp4_probe.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "vulkan", .module = vulkan }},
        }),
    });
    if (target.result.abi.isAndroid()) probe.root_module.linkSystemLibrary("dl", .{});
    b.step(
        "vulkan-nvfp4-probe-build",
        "Build the model-free Vulkan device probe for Qwen4 exact NVFP4 experts",
    ).dependOn(&b.addInstallArtifact(probe, .{}).step);

    // Optional SPIR-V compilation step for the reference shader and all four planted-fault controls.
    const glslang = o.glslang orelse "glslang";
    const kernel_dir = b.path("zig/kernels/vulkan");
    const shader_step = b.step(
        "vulkan-nvfp4-shaders",
        "Compile Qwen4 NVFP4 exact Vulkan shader and planted-fault controls to Vulkan 1.2 SPIR-V",
    );
    for (nvfp4_shader_images) |img| {
        const cmd = b.addSystemCommand(&.{ glslang, "-V", "--target-env", "vulkan1.2", "-S", "comp", "-I." });
        cmd.setCwd(kernel_dir);
        for (img.defines) |def| cmd.addArg(def);
        cmd.addArg("-o");
        const spv = cmd.addOutputFileArg(b.fmt("{s}.spv", .{img.name}));
        cmd.addFileArg(b.path("zig/kernels/vulkan/qwen4_nvfp4_experts.comp"));
        shader_step.dependOn(&b.addInstallFile(spv, b.fmt("share/qwen4-nvfp4-shaders/{s}.spv", .{img.name})).step);
    }
}

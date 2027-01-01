//! Host checks for native Hy4-flash tensor layouts, retained keys and draft inputs.
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const shards = b.createModule(.{ .root_source_file = b.path("zig/src/core/safetensors.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
    const shard_run = b.addRunArtifact(b.addTest(.{ .root_module = shards }));
    test_step.dependOn(&shard_run.step);
    b.step("test-safetensors-cache-host", "Safetensors parsing and checkpoint file-cache eviction").dependOn(&shard_run.step);
    const core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const cuda = @import("cuda_runtime.zig").runtime(b, b.graph.host, optimize, &.{});
    const hash = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/engram_hash.zig") });
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/hy4_flash/host_tests.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = core },
            .{ .name = "cuda", .module = cuda },
            .{ .name = "engram_hash_core", .module = hash },
        },
    });
    module.addImport("config_number", b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/config_number.zig") }));
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    test_step.dependOn(&run.step);
    b.step("test-hy4-flash-host", "Hy4-flash checkpoint layout, slot selection, Engram gathers and DFly2 inputs").dependOn(&run.step);
    const recording = b.createModule(.{ .root_source_file = b.path("zig/residency_recording_metal.zig"), .target = b.graph.host });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const draft_ids = b.createModule(.{ .root_source_file = b.addWriteFiles().add("hy4-lifecycle-draft-ids.zig", "pub const text = \"\";\n") });
    const engine = b.createModule(.{
        .root_source_file = b.path("zig/src/tensorfold.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = recording },
            .{ .name = "kernel_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") }) },
            .{ .name = "nemotron_draft_ids", .module = draft_ids },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "fabric", .module = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = b.graph.host }) },
            .{ .name = "living", .module = b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = b.graph.host }) },
        },
    });
    engine.addImport("engine_api", api);
    _ = @import("qwen27.zig").engineModules(b, b.graph.host, recording, engine.import_table.get("kernel_sources").?, engine);
    engine.addImport("engram_hash_core", hash);
    engine.addImport("config_number", b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/config_number.zig") }));
    engine.addImport("inkling2_small_ops_plan", b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/small_ops_plan.zig"), .target = b.graph.host, .optimize = .Debug }));
    const lifecycle = b.createModule(.{
        .root_source_file = b.path("zig/src/native/hy4_metal.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } },
    });
    const lifecycle_run = b.addRunArtifact(b.addTest(.{ .root_module = lifecycle, .filters = &.{ "hy4 lifecycle:", "hy4 startup:" } }));
    test_step.dependOn(&lifecycle_run.step);
    b.step("test-hy4-metal-lifecycle-host", "Hy4-flash reply snapshots and failure cleanup with recording Metal buffers").dependOn(&lifecycle_run.step);
    const fitq2_store = b.createModule(.{
        .root_source_file = b.path("zig/src/families/hy4_flash/metal_fitq2_store_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "core", .module = core } },
    });
    const fitq2_store_run = b.addRunArtifact(b.addTest(.{ .root_module = fitq2_store }));
    test_step.dependOn(&fitq2_store_run.step);
    b.step("test-hy4-fitq2-store-host", "Hy4-flash FITQ 2.0 verified container store and rogue shard refusal tests").dependOn(&fitq2_store_run.step);
}

/// The EXL3 routed experts on this Mac's GPU, from a test root holding only the core files they read.
pub fn metalTests(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module) void {
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/hy4_exl3_metal_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    root.addImport("core", root);
    root.addImport("bf16_round", b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_round.zig") }));
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{ "Hy4 EXL3", "Hy4 index:", "Hy4 lists:" } }));
    b.step("test-hy4-exl3-metal", "Hy4-flash's EXL3 experts and dense projections on the GPU against their float64 decode").dependOn(&run.step);
    const bf16_run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Hy4 BF16 metal:"} }));
    b.step("test-hy4-bf16-metal", "Hy4-flash lossless BF16 linear, embed, Engram, and routed experts GPU parity").dependOn(&bf16_run.step);
    const fitq2_run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Hy4 FITQ2 metal:"} }));
    b.step("test-hy4-fitq2-metal", "Hy4-flash FITQ 2.0 routed experts GPU parity, solo-vs-batched, and refusals").dependOn(&fitq2_run.step);
    const affine6_run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Hy4 affine6 metal:"} }));
    b.step("test-hy4-affine6-metal", "Hy4-flash 6-bit MLX affine tensor-unit and portable dense projection GPU parity").dependOn(&affine6_run.step);
}

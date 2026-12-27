//! Ling Metal module and tool targets shared by native, test, and release builds.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module) *std.Build.Module {
    const ling_sources = b.createModule(.{
        .root_source_file = b.path("zig/kernels/metal/ling_sources.zig"),
        .target = target,
        .optimize = optimize,
    });
    const tfq6 = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/core_tfq6.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "core", .module = engine }},
    });
    const ling = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/ling.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "ling_sources", .module = ling_sources },
            .{ .name = "safetensors", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/ling/core_safetensors.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "core", .module = engine }},
            }) },
            .{ .name = "tfq6", .module = tfq6 },
            .{ .name = "lanes", .module = lanes },
        },
    });
    if (engine.import_table.get("fabric")) |fab| ling.addImport("fabric", fab);
    return ling;
}

pub fn addTargets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, ling: *std.Build.Module, fabric: *std.Build.Module) void {
    const eval_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/ling/eval.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "ling", .module = ling } },
    });
    const eval_exe = b.addExecutable(.{ .name = "tf-ling-eval", .root_module = eval_mod });
    b.installArtifact(eval_exe);
    b.step("tf-ling-eval", "Ling-3.1/3.2/3.3 Metal evaluator (logits + greedy decode)").dependOn(&b.addInstallArtifact(eval_exe, .{}).step);

    const worker_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/ling/worker.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "ling", .module = ling }, .{ .name = "fabric", .module = fabric } },
    });
    const worker_exe = b.addExecutable(.{ .name = "tf-ling-worker", .root_module = worker_mod });
    b.installArtifact(worker_exe);
    b.step("tf-ling-worker", "Ling-3.3 Rank-1 Thunderbolt 5 RDMA EP=2 FP8 MoE worker").dependOn(&b.addInstallArtifact(worker_exe, .{}).step);

    const host_step = b.step("test-ling-metal-host", "Lossless Ling Metal host-side refusal, LRU, RDMA, and layout unit tests");
    host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ling })).step);

    const exact_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/ling/exactness_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "ling", .module = ling } },
    });
    b.step("test-ling-metal-exactness", "Live Metal GPU 0-ULP exactness suite for lossless Ling-3.3 (Metal 3 and Metal 4 NAX)").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = exact_mod })).step);
    // TFQ6 packs: shard views, expert descriptors and refusals on tiny files, through core's reader; no device
    const tfq6_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/native_tfq6.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tfq6", .module = ling.import_table.get("tfq6").? } },
    });
    host_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = tfq6_mod })).step);
    const tfq6_device_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/native_kernels_tfq6_device_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "ling_sources", .module = ling.import_table.get("ling_sources").? }, .{ .name = "tfq6", .module = ling.import_table.get("tfq6").? } },
    });
    b.step("test-ling-metal-tfq6", "Ling's TFQ6 kernels: rows together against rows alone and a float64 product (needs a Metal device)").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = tfq6_device_mod })).step);
    const draw_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/ling_dspark_draw_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "ling", .module = ling }, .{ .name = "lanes", .module = ling.import_table.get("lanes").? } },
    }) });
    const draw_run = b.addRunArtifact(draw_test);
    draw_run.has_side_effects = true;
    b.step("test-ling-dspark-draw-gpu", "Ling's drafter draws the target's tokens from the target's logits, on this GPU").dependOn(&draw_run.step);
}

//! Debug and ReleaseSafe host tests for CUDA and Metal SoloSpec Qwen3.8-27B runtimes.
const std = @import("std");

pub fn cudaTests(b: *std.Build, cuda: *std.Build.Module, mods: anytype, step: *std.Build.Step) void {
    const out = b.step("test-solospec-cuda-host", "SoloSpec Qwen3.8-27B hybrid parity, CUDA mock launches and OOM unwind");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const mod = b.createModule(.{
            .root_source_file = b.path("zig/src/families/qwen3_5/cuda_solospec_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{
                .{ .name = "cuda", .module = cuda },
                .{ .name = "core", .module = mods.core },
                .{ .name = "lanes", .module = mods.lanes },
            },
        });
        var dependencies = mods.qwen35.import_table.iterator();
        while (dependencies.next()) |entry| mod.addImport(entry.key_ptr.*, entry.value_ptr.*);
        const run = b.addRunArtifact(b.addTest(.{ .root_module = mod, .filters = &.{"SoloSpec"} }));
        out.dependOn(&run.step);
        const lane_regression = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        var lane_dependencies = mods.lanes.import_table.iterator();
        while (lane_dependencies.next()) |entry| lane_regression.addImport(entry.key_ptr.*, entry.value_ptr.*);
        out.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lane_regression, .filters = &.{ "SoloSpec R7", "recorded backend preserves" } })).step);
    }
    step.dependOn(out);
}

pub fn metalTests(b: *std.Build, test_step: *std.Build.Step) void {
    const target = b.graph.host;
    const out = b.step("test-solospec-metal-host", "SoloSpec Metal recording-device, native draftFn, FP32 parity and OOM");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const metal = b.createModule(.{ .root_source_file = b.path("zig/residency_recording_metal.zig"), .target = target, .optimize = mode });
        const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = mode, .link_libc = true });
        const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
        const fabric = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = target, .optimize = mode, .link_libc = true });
        fabric.addImport("verbs", @import("tp.zig").verbsModule(b, target, mode));
        const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
        const engine = b.createModule(.{ .root_source_file = b.path("zig/src/tensorfold.zig"), .target = target, .optimize = mode, .link_libc = true, .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "fabric", .module = fabric },
            .{ .name = "engine_api", .module = api },
            .{ .name = "kernel_sources", .module = sources },
        } });
        engine.addImport("core", engine);
        engine.addImport("exl3_proj", engine);
        engine.addImport("exl3_quant", @import("exl3_quant.zig").engineModule(b, target, mode, metal, sources, engine));
        engine.addImport("inkling2_small_ops_plan", b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/small_ops_plan.zig"), .target = target, .optimize = mode }));
        _ = @import("qwen27.zig").engineModules(b, target, metal, sources, engine);
        const run_rt = b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = &.{"SoloSpec Metal"} }));
        out.dependOn(&run_rt.step);
        const real_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target, .optimize = mode });
        const real_engine = b.createModule(.{ .root_source_file = b.path("zig/src/tensorfold.zig"), .target = target, .optimize = mode, .link_libc = true, .imports = &.{
            .{ .name = "metal", .module = real_metal },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "fabric", .module = fabric },
            .{ .name = "engine_api", .module = api },
            .{ .name = "kernel_sources", .module = sources },
        } });
        real_engine.addImport("core", real_engine);
        real_engine.addImport("exl3_proj", real_engine);
        real_engine.addImport("exl3_quant", @import("exl3_quant.zig").engineModule(b, target, mode, real_metal, sources, real_engine));
        real_engine.addImport("inkling2_small_ops_plan", b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/small_ops_plan.zig"), .target = target, .optimize = mode }));
        _ = @import("qwen27.zig").engineModules(b, target, real_metal, sources, real_engine);
        const native_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/native/qwen27_solospec_drafts_test.zig"),
            .target = target,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{
                .{ .name = "metal", .module = real_metal },
                .{ .name = "tensorfold", .module = real_engine },
                .{ .name = "engine_api", .module = api },
                .{ .name = "lanes", .module = lanes },
            },
        });
        const attach_mod = b.createModule(.{
            .root_source_file = b.path("zig/src/native/qwen27_solospec_attach_test.zig"),
            .target = target,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } },
        });
        out.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = attach_mod, .filters = &.{"SoloSpec Metal native"} })).step);
        const run_native = b.addRunArtifact(b.addTest(.{ .root_module = native_mod, .filters = &.{"SoloSpec Metal native"} }));
        out.dependOn(&run_native.step);
    }
    test_step.dependOn(out);
}

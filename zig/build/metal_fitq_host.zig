//! Isolated Metal FITQ storage, arithmetic and source contracts on hosts without a GPU.
const std = @import("std");
pub fn steps(b: *std.Build, all: *std.Build.Step) *std.Build.Step {
    const step = b.step("test-metal-fitq-host", "Metal FITQ 1.0 file tiles, FP32 oracle, dispatch and residency contracts");
    all.dependOn(step);
    for ([_]std.builtin.OptimizeMode{ .debug, .fast }) |mode| {
        const fitq = b.createModule(.{ .root_source_file = b.path("zig/src/core/fitq.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
        const records = b.createModule(.{ .root_source_file = b.path("zig/src/core/contract/fitq_metal_records.zig"), .target = b.graph.host });
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/metal/fitq_plan_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{ .{ .name = "fitq", .module = fitq }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "records", .module = records } },
        });
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Metal FITQ"} }));
        run.setCwd(b.path("."));
        step.dependOn(&run.step);
    }
    return step;
}

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const fitq = b.createModule(.{ .root_source_file = b.path("zig/src/core/fitq.zig"), .target = target, .optimize = optimize, .link_libc = true });
    return b.createModule(.{ .root_source_file = b.path("zig/src/metal/fitq_plan.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "fitq", .module = fitq }} });
}

pub fn compile(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, step: *std.Build.Step) void {
    const target = metal.resolved_target orelse b.graph.host;
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_fitq_compile.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{
        .{ .name = "metal", .module = metal },                         .{ .name = "kernel_sources", .module = sources },
        .{ .name = "fitq_plan", .module = module(b, target, .debug) },
    } });
    const object = b.addObject(.{ .name = "metal-fitq-contract", .root_module = root });
    _ = object.getEmittedBin();
    step.dependOn(&object.step);
}

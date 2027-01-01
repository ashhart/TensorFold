//! Isolated Qwen4 CUDA FITQ 1.0 host tests in both Debug and ReleaseSafe without a GPU driver.
const std = @import("std");
const qwen4 = @import("qwen4.zig");

pub fn steps(b: *std.Build, core_safe: *std.Build.Module, parent: *std.Build.Step) void {
    const cu = @import("cuda_runtime.zig").runtime(b, b.graph.host, .debug, &.{});
    const safe_mod = qwen4.module(b, b.graph.host, .ReleaseSafe, core_safe, core_safe.import_table.get("engine_api").?);
    safe_mod.root_source_file = b.path("zig/qwen4_cuda_fitq_host.zig");
    safe_mod.addImport("cuda", cu);

    const core_debug = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_core_host.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    core_debug.addImport("lanes", core_safe.import_table.get("lanes").?);
    core_debug.addImport("engine_api", core_safe.import_table.get("engine_api").?);
    const debug_mod = qwen4.module(b, b.graph.host, .Debug, core_debug, core_debug.import_table.get("engine_api").?);
    debug_mod.root_source_file = b.path("zig/qwen4_cuda_fitq_host.zig");
    debug_mod.addImport("cuda", cu);

    const fitq_step = b.step(
        "test-qwen4-cuda-fitq-host",
        "Qwen4 CUDA FITQ 1.0 contract, planner, residency budget, oracle parity, and corruption refusals",
    );
    fitq_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = safe_mod, .filters = &.{"Qwen4 CUDA FITQ:"} })).step);
    fitq_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = debug_mod, .filters = &.{"Qwen4 CUDA FITQ:"} })).step);
    parent.dependOn(fitq_step);
}

//! test-w4a16-gate-up-host: the NVFP4 W4A16 gate/up prefill contract (std only) and its CUDA cross-checks, no GPU.
const std = @import("std");

const name = "test-w4a16-gate-up-host";

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step(name, "NVFP4 W4A16 gate/up prefill: exact decode, K16 sums, tiled = scalar, packers and refusals");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/w4a16_gate_up.zig"), .target = b.graph.host, .optimize = mode });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
    test_step.dependOn(step);
}

/// Adds the cross-checks against the CUDA packers and admission once `tests` has made the step.
pub fn cross(b: *std.Build, cuda: *std.Build.Module, core: *std.Build.Module) void {
    const step = b.top_level_steps.get(name) orelse return;
    const m = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/w4a16_gate_up_cuda_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
    step.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"W4A16 gate/up:"} })).step);
}

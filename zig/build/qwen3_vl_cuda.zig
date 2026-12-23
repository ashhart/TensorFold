//! Qwen3-VL CUDA family module and host tests.
const std = @import("std");

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    dense: *std.Build.Module,
    qwen_vision: *std.Build.Module,
) *std.Build.Module {
    const qwen3_vl_cuda = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen3_vl/cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "cuda_dense", .module = dense },
            .{ .name = "qwen_vision", .module = qwen_vision },
        },
    });
    return qwen3_vl_cuda;
}

/// Bind `qwen3_vl_cuda` on `parent` in the file that owns its root path so static module graphs resolve it.
pub fn addTo(
    parent: *std.Build.Module,
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    dense: *std.Build.Module,
    qwen_vision: *std.Build.Module,
) void {
    const qwen3_vl_cuda = module(b, target, optimize, cuda, core, lanes, dense, qwen_vision);
    parent.addImport("qwen3_vl_cuda", qwen3_vl_cuda);
}

pub fn host(
    b: *std.Build,
    host_target: std.Build.ResolvedTarget,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    qwen_vision: *std.Build.Module,
    all: *std.Build.Step,
) void {
    const qwen4 = @import("qwen4.zig").module(b, host_target, .debug, core);
    const dense = @import("cuda_dense.zig").module(b, host_target, .debug, cuda, core, lanes, qwen4.import_table.get("qwen27_dflash").?);
    const m = module(b, host_target, .debug, cuda, core, lanes, dense, qwen_vision);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-qwen3-vl-cuda-host", "Qwen3-VL on CUDA: config, mRoPE, DeepStack and weight bytes without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}

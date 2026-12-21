//! The installable DeepSeek-V4.1 CUDA pair on real images: tensorfold-dsv41 (rank 0) and tf-dsv41 (the other ranks).
const std = @import("std");
const family = @import("dsv41_cuda.zig");
const images = @import("dsv41_images.zig");

/// `dsv41-serve` installs both over the CUDA runtime `cuda`; family images come from -Ddsv41-nvcc or -Ddsv41-fatbins.
pub fn install(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, runtime_images: bool) void {
    const step = b.step("dsv41-serve", "Install tensorfold-dsv41 and tf-dsv41 over the CUDA runtime and family images");
    if (!runtime_images) return step.dependOn(&b.addFail("dsv41-serve needs the CUDA runtime's images: -Dnvcc=PATH or -Dfatbins=DIR").step);
    const im = images.built orelse {
        step.dependOn(&b.addFail("dsv41-serve needs -Ddsv41-nvcc=PATH or -Ddsv41-fatbins=DIR").step);
        return;
    };
    const dk = images.module(b, target, optimize, cuda, im);
    const tool = b.addExecutable(.{ .name = "tf-dsv41", .root_module = family.assemble(b, target, optimize, "tool_main.zig", cuda, dk) });
    step.dependOn(&b.addInstallArtifact(tool, .{}).step);
    const engine = family.assemble(b, target, optimize, "serve_engine.zig", cuda, dk);
    step.dependOn(&b.addInstallArtifact(@import("dsv41_draft.zig").serverOn(b, target, optimize, engine), .{}).step);
}

/// Release root module for Linux CUDA tensorfold-dsv41 (`cuda_fatbins == null` omits images for compile checks).
pub fn distModuleAt(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    server_opt: std.builtin.OptimizeMode,
    engine_opt: std.builtin.OptimizeMode,
    build_options: *std.Build.Step.Options,
    cuda_fatbins: ?[]const u8,
    dsv41_images: ?*const images.Images,
) *std.Build.Module {
    const cuda_build = @import("cuda.zig");
    var rt_images: [cuda_build.kernels.len]?std.Build.LazyPath = @splat(null);
    const empty = b.addWriteFiles();
    if (cuda_fatbins) |dir| for (cuda_build.kernels, &rt_images) |k, *image| {
        image.* = @import("cuda_fatbin.zig").releaseImage(b, empty, dir, k, cuda_build.release_sms);
    };
    const cuda = @import("cuda_runtime.zig").runtimeWithTargets(b, target, engine_opt, if (cuda_fatbins != null) &rt_images else &.{}, null, cuda_build.release_sms);
    const dk = images.module(b, target, engine_opt, cuda, dsv41_images);
    const engine = family.assemble(b, target, engine_opt, "serve_engine.zig", cuda, dk);
    return @import("dsv41_draft.zig").serverModule(b, target, server_opt, engine, build_options, true);
}

/// Stripped release tensorfold-dsv41 executable for Linux CUDA dist archives.
pub fn distServer(b: *std.Build, target: std.Build.ResolvedTarget, build_options: *std.Build.Step.Options, cuda_fatbins: []const u8, dsv41_images: *const images.Images) *std.Build.Step.Compile {
    const exe = b.addExecutable(.{ .name = "tensorfold-dsv41", .root_module = distModuleAt(b, target, .ReleaseSafe, .ReleaseFast, build_options, cuda_fatbins, dsv41_images) });
    _ = exe.getEmittedBin();
    return exe;
}

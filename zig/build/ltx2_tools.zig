//! Standalone CUDA tool for LTX-2.5 audio-video generation (tf-ltx2-cuda).
const std = @import("std");

pub fn install(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: ?bool,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
) void {
    const tokenizer = core.import_table.get("tokenizer").?;
    const diff_mod = @import("diffusion_cuda.zig").module(b, target, optimize, cuda);
    const tfvideo = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tfvideo.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const ltx2_cuda = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ltx2/cuda_pipeline.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "tfvideo", .module = tfvideo },
            .{ .name = "diffusion_cuda", .module = diff_mod },
        },
    });
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/ltx2/cuda_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "tfvideo", .module = tfvideo },
            .{ .name = "ltx2_cuda", .module = ltx2_cuda },
            .{ .name = "diffusion_cuda", .module = diff_mod },
        },
    });
    const exe = b.addExecutable(.{ .name = "tf-ltx2-cuda", .root_module = exe_mod });
    const inst = b.addInstallArtifact(exe, .{});
    b.getInstallStep().dependOn(&inst.step);
    b.step("ltx2-cuda", "Build tf-ltx2-cuda native CUDA LTX-2.5 audio-video tool").dependOn(&inst.step);
}

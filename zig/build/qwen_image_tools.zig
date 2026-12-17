//! Standalone CUDA tools for Qwen-Image-2.1 (tf-qwen-image).
const std = @import("std");

pub fn install(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: ?bool, cuda: *std.Build.Module, core: *std.Build.Module) void {
    const tokenizer = core.import_table.get("tokenizer").?;
    const diff_mod = @import("diffusion_cuda.zig").module(b, target, optimize, cuda);
    const qi = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen_image/cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "diffusion_cuda", .module = diff_mod },
        },
    });
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/qwen_image_cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "qwen_image", .module = qi },
            .{ .name = "diffusion_cuda", .module = diff_mod },
        },
    });
    const exe = b.addExecutable(.{ .name = "tf-qwen-image", .root_module = exe_mod });
    const inst = b.addInstallArtifact(exe, .{});
    b.getInstallStep().dependOn(&inst.step);
    b.step("qwen-image-cuda", "Build tf-qwen-image native CUDA Qwen-Image-2.1 tool").dependOn(&inst.step);
}

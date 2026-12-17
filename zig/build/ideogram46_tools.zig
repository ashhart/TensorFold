//! Standalone CUDA tools for Ideogram 4.6 dev (tf-ideogram46).
const std = @import("std");

pub fn install(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: ?bool, cuda: *std.Build.Module, core: *std.Build.Module) void {
    const tokenizer = core.import_table.get("tokenizer").?;
    const diff_mod = @import("diffusion_cuda.zig").module(b, target, optimize, cuda);
    const id46 = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ideogram46/cuda.zig"),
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
        .root_source_file = b.path("zig/tests/ideogram46_cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "ideogram46", .module = id46 },
            .{ .name = "diffusion_cuda", .module = diff_mod },
        },
    });
    const exe = b.addExecutable(.{ .name = "tf-ideogram46", .root_module = exe_mod });
    const inst = b.addInstallArtifact(exe, .{});
    b.getInstallStep().dependOn(&inst.step);
    b.step("ideogram46-cuda", "Build tf-ideogram46 native CUDA Ideogram 4.6 dev tool").dependOn(&inst.step);
}

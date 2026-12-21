//! Muse Glimmer 1.5 (30B NVFP4) CUDA family over the runtime, core, lanes and dense engine.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, dense: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer_nvfp4/cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "cuda_dense", .module = dense },
            .{ .name = "dflash", .module = dense.import_table.get("dflash").? },
        },
    });
}

//! Hy4-flash FP8 (W8A16) served CUDA family module and GPU-free host tests.
const std = @import("std");
const tp_build = @import("tp.zig");

pub fn moduleShared(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    tp_mod: *std.Build.Module,
    api: *std.Build.Module,
) *std.Build.Module {
    const hash = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/engram_hash.zig"), .target = target, .optimize = optimize });
    const cfg_num = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/config_number.zig"), .target = target, .optimize = optimize });
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/hy4_flash/fp8_serve.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "tp", .module = tp_mod },
            .{ .name = "tp_kernel", .module = tp_build.mailboxModule(b) },
            .{ .name = "engine_api", .module = api },
            .{ .name = "engram_hash_core", .module = hash },
            .{ .name = "config_number", .module = cfg_num },
        },
    });
}

pub fn host(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    run.has_side_effects = true;
    b.step("test-hy4-flash-fp8-host", "Hy4-flash FP8 CUDA runtime host tests without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}

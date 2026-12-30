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
    const m = b.createModule(.{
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
    m.addImport("kernel_options", cuda.import_table.get("kernel_options").?);
    if (cuda.import_table.get("fatbin_hy4_fitq2")) |img| m.addImport("fatbin_hy4_fitq2", img);
    return m;
}

pub fn host(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const draft = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"DFly2 metadata"} }));
    b.step("test-hy4-dfly-config-host", "Hy4-flash DFly2 metadata matches the loaded CUDA draft graph").dependOn(&draft.step);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    run.has_side_effects = true;
    b.step("test-hy4-flash-fp8-host", "Hy4-flash FP8 CUDA runtime host tests without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
    packTool(b);
}

fn packTool(b: *std.Build) void {
    const host_target = b.graph.host;
    const tok = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = host_target, .optimize = .ReleaseSafe, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host_target, .optimize = .ReleaseSafe, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host_target));
    core.addImport("tokenizer", tok);
    const hash = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/engram_hash.zig"), .target = host_target, .optimize = .ReleaseSafe });
    const cfg_num = b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/config_number.zig"), .target = host_target, .optimize = .ReleaseSafe });
    const pack_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/hy4_flash/fp8_engram_pack.zig"),
        .target = host_target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = core },
            .{ .name = "engram_hash_core", .module = hash },
            .{ .name = "config_number", .module = cfg_num },
        },
    });
    const exe = b.addExecutable(.{
        .name = "tf-hy4-engram-pack",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tools/hy4_engram_pack.zig"),
            .target = host_target,
            .optimize = .ReleaseSafe,
            .link_libc = true,
            .imports = &.{.{ .name = "hy4_engram_pack", .module = pack_mod }},
        }),
    });
    b.step("hy4-engram-pack", "Build and install tf-hy4-engram-pack (offline fp64 Engram row packer)").dependOn(&b.addInstallArtifact(exe, .{}).step);
}

//! The common HIP runtime module wiring for host fixtures and device engines.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, kernels: *std.Build.Module, core: *std.Build.Module, hip_include: ?[]const u8) *std.Build.Module {
    const hip = b.createModule(.{ .root_source_file = b.path("zig/src/hip/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    hip.addImport("core", core);
    hip.addImport("hip_kernels", kernels);
    hip.addImport("cuda_memory", b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_memory.zig"), .target = target, .optimize = optimize }));
    if (hip_include) |dir| {
        hip.addIncludePath(.{ .cwd_relative = dir });
        hip.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch.c"), .flags = &.{"-D__HIP_PLATFORM_AMD__"} });
    } else {
        hip.addCSourceFile(.{ .file = b.path("zig/src/hip/device_arch_stub.c"), .flags = &.{} });
    }
    return hip;
}

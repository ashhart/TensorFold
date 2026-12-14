//! Portable Mistral embedding admission and preprocessing checks; no Metal execution.
const std = @import("std");
pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const target = b.graph.host;
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const host_core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    const root = b.createModule(.{ .root_source_file = b.path("zig/mistral_contrastive_host.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "core", .module = host_core } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{ "mistral_contrastive", "keepRatioSize", "video frame sampling" } }));
    b.step("test-mistral-contrastive-host", "Mistral config, processor transforms and frame admission without devices").dependOn(&run.step);
    all.dependOn(&run.step);
    const mac = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = mac, .optimize = .Debug, .link_libc = true });
    const mac_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = mac, .optimize = .Debug, .link_libc = true });
    const mac_api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = mac, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = mac_lanes }} });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = mac, .optimize = .Debug, .link_libc = true });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = mac });
    const imports = [_]std.Build.Module.Import{ .{ .name = "metal", .module = metal }, .{ .name = "engine_api", .module = mac_api }, .{ .name = "lanes", .module = mac_lanes }, .{ .name = "core", .module = core }, .{ .name = "kernel_sources", .module = sources } };
    const family = b.createModule(.{ .root_source_file = b.path("zig/mistral_contrastive_compile_api.zig"), .target = mac, .optimize = .Debug, .link_libc = true, .imports = &imports });
    const compile_root = b.createModule(.{ .root_source_file = b.path("zig/mistral_contrastive_compile.zig"), .target = mac, .optimize = .Debug, .link_libc = true, .imports = &imports });
    compile_root.addImport("tensorfold", family);
    const object = b.addObject(.{ .name = "mistral-contrastive-native", .root_module = compile_root });
    _ = object.getEmittedBin();
    b.step("compile-mistral-contrastive-host", "Type-check the production Metal opener and family for macOS without linking or devices").dependOn(&object.step);
}

//! Cross-compile the real Qwen4 Metal library adapters and native owner without an Apple SDK link or execution.
const std = @import("std");
pub fn steps(b: *std.Build) void {
    const target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = target, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } } });
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target });
    const cuda = @import("cuda_runtime.zig").runtime(b, target, .Debug, &.{});
    const cp = b.createModule(.{ .root_source_file = b.path("zig/src/core/weight_only_cuda.zig"), .target = target, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cuda } } });
    const mp = b.createModule(.{ .root_source_file = b.path("zig/src/core/weight_only_metal.zig"), .target = target, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = metal } } });
    const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_projection_bodies.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cuda }, .{ .name = "metal", .module = metal }, .{ .name = "cuda_projection", .module = cp }, .{ .name = "metal_projection", .module = mp }, .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "tensorfold", .module = core } } });
    root.addImport("qwen4", @import("qwen4.zig").module(b, target, .Debug, core));
    root.addImport("kernel_sources", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = target }));
    root.addImport("contract", b.createModule(.{ .root_source_file = b.path("zig/qwen4_contract_facade.zig"), .target = target, .imports = &.{.{ .name = "core", .module = core }} }));
    const object = b.addObject(.{ .name = "qwen4-metal-library-bodies", .root_module = root });
    _ = object.getEmittedBin();
    b.step("test-qwen4-metal-library-bodies", "aarch64-macos Qwen4 library, launch and native owner bodies without shaders").dependOn(&object.step);
}

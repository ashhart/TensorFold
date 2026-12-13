//! Check the enabled draft head against actual Metal and lane-projection types without linking an SDK.
const std = @import("std");
pub fn steps(b: *std.Build) void {
    const target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_fast_core_metal.zig"), .target = target });
    core.addImport("metal", metal);
    core.addImport("core", core);
    core.addImport("kernel_sources", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = target }));
    const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_dflash2_fast_metal_bodies.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = metal } } });
    const object = b.addObject(.{ .name = "qwen4-draft-fast-metal", .root_module = root });
    _ = object.getEmittedBin();
    b.step("test-qwen4-dflash2-fast-metal-bodies", "Emit the enabled Q4 draft-head bodies without shaders or execution").dependOn(&object.step);
}

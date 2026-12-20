//! Opt-in macOS Metal device parity gate for HC-Cascade v4.0 kernels against the strict-FP32 host reference.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    if (b.graph.host.result.os.tag != .macos) return;
    const target = b.graph.host;
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .ReleaseSafe });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = .ReleaseSafe, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = target, .optimize = .ReleaseSafe, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } } });
    const device = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    device.linkFramework("Metal", .{});
    device.linkFramework("Foundation", .{});
    device.linkSystemLibrary("objc", .{});
    const root = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_hc_cascade_metal_device.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "qwen4", .module = @import("qwen4.zig").module(b, target, .ReleaseSafe, core, api) },
            .{ .name = "metal", .module = device },
        },
    });
    const exe = b.addExecutable(.{ .name = "qwen4-hc-cascade-metal-device", .root_module = root });
    b.step("compile-qwen4-hc-cascade-metal", "Compile the HC-Cascade v4.0 Metal GPU parity binary without executing it").dependOn(&exe.step);
    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    run.has_side_effects = true;
    b.step("test-qwen4-hc-cascade-metal", "Run HC-Cascade v4.0 Metal GPU parity against strict-FP32 host reference").dependOn(&run.step);
}

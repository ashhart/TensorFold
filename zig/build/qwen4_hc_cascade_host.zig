//! Host checks for the HC-Cascade v4.0 Qwen4-35B-A3B sidecar contract, phase tracker, reference, and runtime.
const std = @import("std");

pub fn steps(b: *std.Build, parent: *std.Build.Step) void {
    const host = b.graph.host;
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen4/hc_cascade_test.zig"),
        .target = host,
        .optimize = .ReleaseSafe,
    });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = .ReleaseSafe });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = host, .optimize = .ReleaseSafe, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = host, .optimize = .ReleaseSafe, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } } });
    const graph = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = host, .optimize = .ReleaseSafe });
    const ngram = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = host, .optimize = .ReleaseSafe });
    const kernel_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = host });
    const runtime_mod = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_hc_cascade_runtime_host.zig"),
        .target = host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = core },
            .{ .name = "hybrid_graph", .module = graph },
            .{ .name = "hybrid_ngram", .module = ngram },
            .{ .name = "kernel_sources", .module = kernel_sources },
        },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    const run_rt = b.addRunArtifact(b.addTest(.{ .root_module = runtime_mod }));
    const step = b.step("test-qwen4-hc-cascade-host", "HC-Cascade v4.0 Qwen4-35B-A3B config, manifest, phase-gating, reference, and runtime");
    step.dependOn(&run.step);
    step.dependOn(&run_rt.step);
    parent.dependOn(step);
}

//! Dedicated host test step for MTP chains and adaptive QSA supporting both Debug and ReleaseSafe modes.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, parent: *std.Build.Step) void {
    const host = b.graph.host;
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = optimize });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = host, .optimize = optimize, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = host, .optimize = optimize, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } } });
    const graph = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = host, .optimize = optimize });
    const ngram = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = host, .optimize = optimize });
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_mtp_qsa_host.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = core },
            .{ .name = "engine_api", .module = api },
            .{ .name = "flashnext_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/qwen4_flashnext_sources.zig"), .target = host, .optimize = optimize }) },
            .{ .name = "hybrid_graph", .module = graph },
            .{ .name = "hybrid_ngram", .module = ngram },
        },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    const step = b.step("test-qwen4-mtp-qsa-host", "zero-sync GPU MTP7 chain and adaptive BF16 QSA split-K host tests");
    step.dependOn(&run.step);
    parent.dependOn(step);
}

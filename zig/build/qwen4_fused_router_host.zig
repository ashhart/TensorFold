//! Host verification step for fused router and zero-TG-memory lm_head argmax kernels.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, parent: *std.Build.Step) void {
    const host = b.graph.host;
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = optimize });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = host, .optimize = optimize, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const core = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_core_host.zig"),
        .target = host,
        .optimize = optimize,
        .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api } },
    });
    const graph = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = host, .optimize = optimize });
    const ngram = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = host, .optimize = optimize });
    const unit = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/qwen4_fused_router_host.zig"),
            .target = host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "hybrid_graph", .module = graph }, .{ .name = "hybrid_ngram", .module = ngram } },
        }),
    });
    @import("qwen4_fused_router_metal_host.zig").wire(b, unit.root_module);
    @import("qwen4_projection_order.zig").wire(b, unit.root_module);
    const run = b.addRunArtifact(unit);
    const step = b.step(
        "test-qwen4-fused-router-host",
        "fused router and zero-TG-memory pipelined lm_head argmax host contracts",
    );
    step.dependOn(&run.step);
    parent.dependOn(step);
    const fused = b.step("test-qwen4-fused-closure-host", "Fused router projection order, serving argmax selection, and expert loader failure ownership");
    fused.dependOn(step);
}

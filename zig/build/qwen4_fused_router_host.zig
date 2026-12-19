//! Host verification step for fused router and zero-TG-memory lm_head argmax kernels.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, parent: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = b.graph.host, .optimize = optimize });
    const ngram = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = b.graph.host, .optimize = optimize });
    const unit = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/qwen4_fused_router_host.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "core", .module = core },
                .{ .name = "hybrid_ngram", .module = ngram },
                .{ .name = "flashnext_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/qwen4_flashnext_sources.zig"), .target = b.graph.host, .optimize = optimize }) },
            },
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

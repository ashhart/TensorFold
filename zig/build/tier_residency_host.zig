//! Tiered residency, NVMe Engram offload, hardware probe, hetero GPU, and health hook host tests.

const std = @import("std");

/// Registers `test-tier-residency-host` respecting `optimize` and hooks it into `all`.
pub fn wire(b: *std.Build, optimize: std.builtin.OptimizeMode, all: *std.Build.Step) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tier_residency/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const json = b.createModule(.{
        .root_source_file = b.path("zig/src/server/json.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const health = b.createModule(.{
        .root_source_file = b.path("zig/src/server/tier_residency_health.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{.{ .name = "json", .module = json }},
    });
    const step = b.step(
        "test-tier-residency-host",
        "Tiered expert residency, NVMe Engram offload, hardware micro-probe, hetero GPU split, and /health hook",
    );
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = health })).step);
    all.dependOn(step);
}

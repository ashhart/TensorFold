//! Host unit checks for split TTFT telemetry and 3-tier residency HUD formatting without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tier_hud/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-tier-hud-host", "Split TTFT telemetry, 3-tier residency snapshot, and JSON/HUD formatters").dependOn(&run.step);
}

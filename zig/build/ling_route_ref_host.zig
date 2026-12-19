const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/ling_route_ref/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step(
        "test-ling-route-ref-host",
        "Ling-3.2-Flash config admission, 1M YaRN/NTK RoPE, and sigmoid+bias MoE tests without a GPU",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/moe_hetero/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const step = b.step("test-moe-hetero-host", "Cold-expert partition budgets and fixed-order FP32 completion merges");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    all.dependOn(step);
}

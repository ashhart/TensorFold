const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/gdn_fast_wy/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-gdn-fast-wy-host", "Chunkwise WY GatedDeltaNet exact reference, TF32 parity, and tile planner")
        .dependOn(&run.step);
}

const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/slot_compactor/slot_compactor_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const step = b.step("test-slot-compactor-host", "Decode priority, sealed preemption and dense slot compaction");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);
}

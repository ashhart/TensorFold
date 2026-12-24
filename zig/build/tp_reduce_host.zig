//! test-tp-reduce-host: chunk-pipelined TP=2/4/8 reduce plan and its rank-ordered, arrival-order-invariant sum.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tp_reduce/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step("test-tp-reduce-host", "Deterministic TP reduce: chunk plan, rank-order sums for any arrival order");
    step.dependOn(&b.addRunArtifact(tests).step);
}

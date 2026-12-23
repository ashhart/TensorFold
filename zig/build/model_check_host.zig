//! `test-model-check-host`: the finite-state model checker and its concurrency models, in Debug and ReleaseSafe.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-model-check-host", "Exhaustive state models of KV pages, the CPU pool and radix eviction");
    for ([_]std.builtin.OptimizeMode{ optimize, .safe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) continue;
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/core/model_check/root.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

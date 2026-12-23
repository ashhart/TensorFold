//! `test-scope-host`: the structured concurrency Scope and its deterministic tests, in Debug and ReleaseSafe.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-scope-host", "Scope: cancel propagation, guaranteed joins and LIFO cleanups");
    for ([_]std.builtin.OptimizeMode{ optimize, .safe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) continue;
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/core/scope/root.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

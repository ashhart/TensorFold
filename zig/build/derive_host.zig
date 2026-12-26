//! `test-derive-host`: comptime struct reflection (flags, env, Markdown, JSON Schema) in Debug and ReleaseSafe.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-derive-host", "Derive: one struct yields its CLI flags, env table, docs and schema");
    for ([_]std.builtin.OptimizeMode{ optimize, .safe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) continue;
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/core/derive/root.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

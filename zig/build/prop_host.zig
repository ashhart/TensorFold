//! Seeded property tests with shrinking over lossless KV codec and numeric contracts, in Debug and ReleaseSafe.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-prop-host", "Seeded property tests and shrinking over KV codec and numeric invariants");
    for ([_]std.builtin.OptimizeMode{ optimize, .ReleaseSafe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) break;
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/core/prop/root.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

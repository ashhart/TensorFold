const std = @import("std");

/// Build and run the isolated two-stage Cauchy-Schwarz pruned LM-head host test suite.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exact_lm_prune/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-exact-lm-prune-host", "Bit-exact two-stage Cauchy-Schwarz pruned LM-head argmax and top-k")
        .dependOn(&run.step);
}

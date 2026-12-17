const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/csa2_prune/csa2_prune.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    b.step("test-csa2-prune-host", "Certified CSA2 sub-page bounds and bit-exact exhaustive Top-K parity").dependOn(&run.step);
}

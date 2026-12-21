//! Build step for bounded finite-state pure-Zig rollback, seqlock, and verify-retransmit BFS checkers.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const files = b.addWriteFiles();
    _ = files.addCopyFile(b.path("formal/gdn_rollback_ring.tla"), "gdn_rollback_ring.tla");
    _ = files.addCopyFile(b.path("formal/seqlock_advisor.tla"), "seqlock_advisor.tla");
    const tla_mod = b.createModule(.{
        .root_source_file = files.add("formal_tla_specs.zig",
            \\pub const gdn_rollback_ring = @embedFile("gdn_rollback_ring.tla");
            \\pub const seqlock_advisor = @embedFile("seqlock_advisor.tla");
            \\
        ),
    });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/formal_rollback_verify_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{.{ .name = "formal_tla_specs", .module = tla_mod }},
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const step = b.step(
        "test-formal-rollback-verify-host",
        "Bounded finite-state BFS checkers for GDN rollback ring, seqlock, and verify retransmission",
    );
    step.dependOn(&run.step);
    test_step.dependOn(step);
}

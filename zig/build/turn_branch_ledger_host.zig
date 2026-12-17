const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/turn_branch_ledger/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const tests = b.addTest(.{ .root_module = module });
    const step = b.step(
        "test-turn-branch-ledger-host",
        "Zero-copy multi-turn KV branch ledger tests without a GPU",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}

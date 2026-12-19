//! Isolated graph TP control and C1 planner tests, defaulting to Debug.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/graph_tp/root.zig"),
        .target = b.graph.host,
        .optimize = if (b.user_input_options.contains("optimize")) optimize else .debug,
    });
    const tests = b.addTest(.{ .root_module = module });
    b.step("test-graph-tp-host", "Fixed-rank TP sequences, C1 row budgets and 2:1 KV rollback without a GPU")
        .dependOn(&b.addRunArtifact(tests).step);
    const windows = b.createModule(.{
        .root_source_file = b.path("zig/src/core/graph_tp/root.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu }),
        .optimize = .safe,
    });
    b.step("check-graph-tp-windows", "Type-check every graph TP host test for Windows without execution")
        .dependOn(&b.addTest(.{ .root_module = windows }).step);
}

//! `test-chunked-batch-host`: rounds of one row budget against solo passes on a toy hybrid, Debug and ReleaseSafe.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-chunked-batch-host", "Prompt chunks and decode rows in one budget: cuts, debt, plans and a toy hybrid, no device");
    const host = b.graph.host;
    for ([_]std.builtin.OptimizeMode{ optimize, .safe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) continue;
        const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/chunked_batch_host_test.zig"), .target = host, .optimize = mode });
        root.addImport("lanes", b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = mode, .link_libc = true }));
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

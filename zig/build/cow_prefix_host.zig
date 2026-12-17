const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/cow_prefix/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    const step = b.step("test-cow-prefix-host", "Exact shared prefix pages, partial-tail copies and safe reclamation");
    step.dependOn(&b.addRunArtifact(tests).step);
}

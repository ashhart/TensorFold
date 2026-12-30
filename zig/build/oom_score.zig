//! The platform policy and actual serving CLI share one focused host gate.
const std = @import("std");

pub fn tests(b: *std.Build, server: *std.Build.Module, cli_step: *std.Build.Step) void {
    const platform = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/oom_score.zig"),
        .target = b.graph.host,
        .optimize = server.optimize,
        .link_libc = true,
    });
    const step = b.step("test-oom-score-host", "Strict OOM score parsing, isolated writes and serving startup");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = platform })).step);
    const cli = b.addTest(.{ .root_module = server, .filters = &.{"OOM score startup:"} });
    step.dependOn(&b.addRunArtifact(cli).step);
    cli_step.dependOn(step);
}

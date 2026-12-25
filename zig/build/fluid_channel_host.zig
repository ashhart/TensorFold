//! test-fluid-channel-host: the channel mixer's rows alone and in batches, its routes and its NaN rows. No GPU.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const step = b.step("test-fluid-channel-host", "Channel mixer: rows alone against batches, NaN rows, routes, expert groups and hints");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/fluid/channel_mixer.zig"), .target = b.graph.host, .optimize = mode });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
    all.dependOn(step);
}

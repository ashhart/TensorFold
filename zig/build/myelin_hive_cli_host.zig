const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, all: *std.Build.Step) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/myelin/hive_cli_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    const step = b.step("test-myelin-hive-cli-host", "Pure-Zig Hive CLI argument bounds, redaction and human/JSON status formatting");
    step.dependOn(&run.step);
    all.dependOn(step);
}

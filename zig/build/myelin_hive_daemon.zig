const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, all: *std.Build.Step) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/myelin/hive_daemon_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    const step = b.step("test-hive-daemon-host", "Hive config URL guard, thermal-budget idle daemon and retry state");
    step.dependOn(&run.step);
    all.dependOn(step);
}

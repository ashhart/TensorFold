//! The boot phase recorder's tests; cuda_server_host.zig adds the server's --trace-boot tests to the same step.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/boot_profile.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-boot-profile-host", "Boot phase times, their line and JSON record, and --trace-boot without a GPU").dependOn(&run.step);
}

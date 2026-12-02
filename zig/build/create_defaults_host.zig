//! create(T) sites that must apply T's field defaults (D1314), checked from their source on any host.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/create_defaults_host.zig"), .target = b.graph.host, .optimize = .debug });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-create-defaults-host", "Every listed engine init applies each field default create leaves unset").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

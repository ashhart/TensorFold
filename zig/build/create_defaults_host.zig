//! create(T) sites that must apply T's field defaults (D1314), checked from their source on any host.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/create_defaults_host.zig"), .target = b.graph.host, .optimize = .debug });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.setCwd(b.path(".")); // the walk reads zig/src from the repository root
    run.has_side_effects = true; // it walks the tree, and a reused pass can't see a create added since
    b.step("test-create-defaults-host", "Every engine init and every create of a struct with defaults applies them").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

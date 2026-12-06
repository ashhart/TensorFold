//! Host contract for an explicitly mapped Maxwell component graph; no checkpoint schema is inferred.
const std = @import("std");

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, all: *std.Build.Step) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/families/maxwell/host_test.zig"),
        .target = target,
        .link_libc = true,
    });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .link_libc = true });
    root.addImport("core", core);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-maxwell-host", "Maxwell explicit component geometry, checkpoint bindings and host references").dependOn(&run.step);
    all.dependOn(&run.step);
}

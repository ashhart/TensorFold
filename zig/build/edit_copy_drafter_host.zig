const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/edit_copy_drafter/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    }) });
    b.step("test-edit-copy-drafter-host", "Edit-aware rolling suffix-copy index and neural speculative arbiter")
        .dependOn(&b.addRunArtifact(tests).step);
}

const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/page_skip/page_skip.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    b.step("test-page-skip-host", "KV pages left unread without changing a bit of the attention, 131,072 keys included").dependOn(&run.step);
}

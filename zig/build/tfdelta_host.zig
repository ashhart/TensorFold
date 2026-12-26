//! `test-tfdelta-host`: model delta packs from diff to verified apply, and every refusal, without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const host = b.graph.host;
    const step = b.step("test-tfdelta-host", "Model delta packs: byte-exact diff and apply, damaged packs and wrong bases refused");
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host, .link_libc = true });
    for ([_]std.builtin.OptimizeMode{ optimize, .safe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) continue;
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/formats/tfdelta/root.zig"),
            .target = host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{.{ .name = "core", .module = core }},
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

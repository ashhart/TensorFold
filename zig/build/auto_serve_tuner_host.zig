const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/auto_serve_tuner/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const step = b.step("test-auto-serve-tuner-host", "Closed-loop pure-integer auto-serving self-tuner and A-B-B-A controller");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{ "auto_serve_tuner", "core/autotune governor", "edit_copy_drafter" } })).step);
        const ecd = b.createModule(.{ .root_source_file = b.path("zig/src/core/edit_copy_drafter/root.zig"), .target = b.graph.host, .optimize = mode });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ecd })).step);
    }
}

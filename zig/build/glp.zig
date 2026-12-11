//! The GLP control vector reader's host checks need no GPU, no model download and no checkpoint.
const std = @import("std");

pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const target = b.graph.host;
    const step = b.step("test-glp", "Control vector container, metadata rules and refusals");
    all.dependOn(step);
    const test_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/glp.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
    });
    const host = b.addRunArtifact(b.addTest(.{ .root_module = test_mod }));
    host.setCwd(b.path("."));
    step.dependOn(&host.step);

    const check_test = b.createModule(.{ .root_source_file = b.path("zig/tests/glp_check.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "glp", .module = test_mod }} });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = check_test })).step);

    // The checker CLI stays ReleaseSafe for standalone file inspection.
    const cli_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/glp.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const check_cli = b.createModule(.{ .root_source_file = b.path("zig/tests/glp_check.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "glp", .module = cli_mod }} });
    const tool = b.addExecutable(.{ .name = "tf-glp-check", .root_module = check_cli });
    b.step("tf-glp-check", "Show a control vector file as this reader sees it").dependOn(&b.addInstallArtifact(tool, .{}).step);
}

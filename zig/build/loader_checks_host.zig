//! Loader refusal tests in Debug, ReleaseSafe and ReleaseFast: wrapping counts and unchecked casts differ by mode.
const std = @import("std");

pub fn tests(b: *std.Build, parent: *std.Build.Step) void {
    const step = b.step("test-loader-checks-host", "Config, manifest, shard-name and image loader refusals in Debug, ReleaseSafe and ReleaseFast");
    for ([_]std.builtin.OptimizeMode{ .debug, .safe, .fast }) |mode| {
        const host = b.graph.host;
        const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = host, .optimize = mode, .link_libc = true });
        const fields = b.createModule(.{ .root_source_file = b.path("zig/src/core/config_fields.zig"), .target = host, .optimize = mode });
        const names = b.createModule(.{ .root_source_file = b.path("zig/src/core/checkpoint_config.zig"), .target = host, .optimize = mode });
        const root = b.createModule(.{
            .root_source_file = b.path("zig/loader_checks_test.zig"),
            .target = host,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{ .{ .name = "sys", .module = sys }, .{ .name = "config_fields", .module = fields }, .{ .name = "checkpoint_config", .module = names } },
        });
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .name = b.fmt("loader-checks-{s}", .{@tagName(mode)}) }));
        step.dependOn(&run.step);
    }
    parent.dependOn(step);
}

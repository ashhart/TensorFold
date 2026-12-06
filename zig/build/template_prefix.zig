//! Device-free byte-prefix regressions using the production template and native chat renderers.
const std = @import("std");

pub fn add(b: *std.Build, all: *std.Build.Step) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/template_prefix_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "json", .module = @import("server.zig").json(b, b.graph.host, .debug) }},
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module, .filters = &.{"prefix stability:"} }));
    b.step("test-template-prefix-host", "Chat history byte stability, exact thinking edits and repeat renders; no models or GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}

//! The lens planes' host checks: the layer fit, the directions and the reduction, with no GPU.
const std = @import("std");

pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const target = b.graph.host;
    const step = b.step("test-lens-host", "The Qwen27 lens planes: layer fit, directions and the host reduction");
    all.dependOn(step);
    // the recording device stands in for Metal: the planes live in host memory
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_metal.zig"), .target = target });
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen27/lens.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "metal", .module = metal }},
    });
    const host = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    host.setCwd(b.path("."));
    step.dependOn(&host.step);
}

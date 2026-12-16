//! Host tests for the dormant Day-0 image contracts: config parsing, validation, detection and unchanged routes.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step("test-day0-image-contract-host", "Dormant FLUX.3 [klein] and Qwen-Image-2.1 config, schedule and detection contracts; routes unchanged");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const root = b.createModule(.{ .root_source_file = b.path("zig/src/day0_image_host_test.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Day-0"} })).step);
    }
    const sources = [_][]const u8{ "zig/build/day0_image.zig", "zig/src/day0_image_host_test.zig", "zig/src/families/day0_image" };
    var paths: [sources.len]std.Build.LazyPath = undefined;
    for (sources, &paths) |s, *p| p.* = b.path(s);
    step.dependOn(&b.addFmt(.{ .paths = &paths, .check = true }).step);
    test_step.dependOn(step);
}

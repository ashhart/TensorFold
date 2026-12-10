//! GLM-5.3's precision and kernel settings on any host (no Metal, no device).
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm_dsa/precision.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "sys", .module = sys }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-glm-dsa-precision-host", "GLM-5.3 FP8 KV, core requantization and M5 kernels off by default, and strict values").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

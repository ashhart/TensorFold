//! The shared strict environment parser host step, without a driver or GPU.
const std = @import("std");

pub fn tests(b: *std.Build, parent: *std.Build.Step) void {
    const environment = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/platform/environment.zig"), .target = b.graph.host, .link_libc = true }) });
    const environment_step = b.step("test-environment-host", "Strict startup parsers, unchanged valid settings and named refusals without a driver");
    environment_step.dependOn(&b.addRunArtifact(environment).step);
    const wire = b.createModule(.{ .root_source_file = b.path("zig/src/core/pair_wire.zig"), .target = b.graph.host, .link_libc = true });
    b.step("test-pair-wire-host", "Mesh wire transport stays FP32 unless reduced precision is explicitly selected").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = wire })).step);
    const precision = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm_dsa/precision.zig"), .target = b.graph.host, .link_libc = true });
    b.step("test-glm-dsa-precision-host", "Draft weights retain their checkpoint precision unless explicitly opted in").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = precision })).step);
    const fabric = b.createModule(.{
        .root_source_file = b.path("zig/src/fabric/fabric.zig"),
        .target = b.graph.host,
        .link_libc = true,
    });
    fabric.addImport("verbs", @import("tp.zig").verbsModule(b, b.graph.host, .debug));
    const glm_dsa = b.createModule(.{
        .root_source_file = b.path("zig/glm_dsa_host_tests.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "fabric", .module = fabric }},
    });
    const glm_dsa_run = b.addRunArtifact(b.addTest(.{ .root_module = glm_dsa }));
    const glm_dsa_why = "GLM DSA prompt kernel choice, E4M3 decode, loader cleanup, load limits and ANE fallback";
    b.step("test-glm-dsa-host", glm_dsa_why ++ " without a device").dependOn(&glm_dsa_run.step);
    parent.dependOn(environment_step);
}

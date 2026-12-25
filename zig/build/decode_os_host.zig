//! `test-decode-os-host`: GPU-resident decode bursts held to the serial host loop, in Debug and ReleaseSafe.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-decode-os-host", "GPU-resident decode bursts against serial steps on a toy model, no device");
    const host = b.graph.host;
    for ([_]std.builtin.OptimizeMode{ optimize, .safe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) continue;
        const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/decode_os_host_test.zig"), .target = host, .optimize = mode, .link_libc = true });
        root.addImport("model_check", b.createModule(.{ .root_source_file = b.path("zig/src/core/model_check/root.zig"), .target = host, .optimize = mode }));
        root.addImport("prop", b.createModule(.{ .root_source_file = b.path("zig/src/core/prop/root.zig"), .target = host, .optimize = mode }));
        root.addImport("sampling", b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/sampling.zig"), .target = host, .optimize = mode, .link_libc = true }));
        root.addCSourceFile(.{ .file = b.path("zig/src/core/decode_os/control_block_abi.c"), .flags = &.{"-std=c11"} });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

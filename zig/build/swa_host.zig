//! Hybrid sliding-window plans from config.json and GGUF, their refusals and the exact GGUF CPU forward over them.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const step = b.step("test-swa-layers-host", "Hybrid sliding windows: config.json and GGUF plans, refusals by name, exact CPU forward");
    const host = b.graph.host;
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const admission = b.createModule(.{ .root_source_file = b.path("zig/src/swa_host_test.zig"), .target = host, .optimize = mode, .link_libc = true });
        admission.addImport("config_fields", b.createModule(.{ .root_source_file = b.path("zig/src/core/config_fields.zig"), .target = host, .optimize = mode }));
        admission.addImport("rope_freq", b.createModule(.{ .root_source_file = b.path("zig/src/core/rope_freq.zig"), .target = host, .optimize = mode }));
        const filters = &.{ "swa:", "llama window:", "nanbeige window:" };
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = admission, .filters = filters })).step);
        const gguf = b.createModule(.{ .root_source_file = b.path("zig/src/core/gguf.zig"), .target = host, .optimize = mode, .link_libc = true });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gguf, .filters = &.{"GGUF hybrid window:"} })).step);
        const cpu = @import("cpu.zig").modules(b, host, mode).engines;
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cpu, .filters = &.{"GGUF CPU hybrid window:"} })).step);
    }
    all.dependOn(step);
}

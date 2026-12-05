//! Host checks for the Loop4-HC v3.0 zero-LoRA Qwen4-35B-A3B sidecar contract and serial reference.
const std = @import("std");

pub fn steps(b: *std.Build, parent: *std.Build.Step) void {
    const host = b.graph.host;
    const st = b.createModule(.{ .root_source_file = b.path("zig/src/core/safetensors.zig"), .target = host });
    const bf = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_round.zig"), .target = host });
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen4/loop4hc_test.zig"),
        .target = host,
        .optimize = .ReleaseSafe,
        .imports = &.{
            .{ .name = "safetensors", .module = st },
            .{ .name = "bf16_round", .module = bf },
        },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    const step = b.step("test-qwen4-loop4hc-host", "Loop4-HC v3.0 Qwen4-35B-A3B sidecar config, 76-tensor header and serial reference");
    step.dependOn(&run.step);
    parent.dependOn(step);
}

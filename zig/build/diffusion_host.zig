//! Diffusion host primitives: the promoted PyTorch latents, the FP32 schedulers and the CFG combiners.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = b.graph.host, .link_libc = true });
    const diffusion = b.createModule(.{ .root_source_file = b.path("zig/src/core/diffusion/root.zig"), .target = b.graph.host, .optimize = .Debug });
    const step = b.step("test-diffusion-host", "Diffusion host primitives: seeded latents, FP32 FlowMatch/UniPC schedules and CFG");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = diffusion })).step);
    // The family wrapper is a re-export: compiling it here proves the promoted module kept every name its callers use.
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/moss_image/noise.zig"),
        .target = b.graph.host,
        .imports = &.{.{ .name = "core", .module = core }},
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family })).step);
    all.dependOn(step);
}

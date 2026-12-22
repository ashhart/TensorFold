//! Checkpoint security regressions run without a GPU or model download.
const std = @import("std");

pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const target = b.graph.host;
    const step = b.step("test-checkpoint-security", "Host checkpoint index, write containment and parser regressions");
    all.dependOn(step);
    const config_fields = b.createModule(.{
        .root_source_file = b.path("zig/src/core/config_fields.zig"),
        .target = target,
        .optimize = .debug,
    });
    const k3_config = b.createModule(.{
        .root_source_file = b.path("zig/src/families/kimi_k3/config.zig"),
        .target = target,
        .optimize = .debug,
        .imports = &.{.{ .name = "config_fields", .module = config_fields }},
    });
    const config_run = b.addRunArtifact(b.addTest(.{ .root_module = k3_config }));
    step.dependOn(&config_run.step);
    b.step("test-k3-config", "K3.1 config identity, shape refusals and all-visible limit without Metal").dependOn(&config_run.step);
    const checkpoint = b.createModule(.{
        .root_source_file = b.path("zig/src/core/checkpoint_security_test.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
    });
    const host = b.addRunArtifact(b.addTest(.{ .root_module = checkpoint }));
    host.setCwd(b.path("."));
    step.dependOn(&host.step);
    const safetensors = b.createModule(.{
        .root_source_file = b.path("zig/src/core/safetensors.zig"),
        .target = target,
        .optimize = .debug,
    });
    const kimi = b.createModule(.{
        .root_source_file = b.path("zig/src/families/kimi_k3/shard_header.zig"),
        .target = target,
        .optimize = .debug,
        .imports = &.{.{ .name = "safetensors", .module = safetensors }},
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = kimi })).step);
    const npy = b.createModule(.{
        .root_source_file = b.path("zig/src/core/npy.zig"),
        .target = target,
        .optimize = .debug,
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = npy })).step);
}

//! Host test step for strict draft-vs-target metadata validation across backends.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step, draft_ids: *std.Build.Module) void {
    const suite = b.createModule(.{
        .root_source_file = b.path("zig/src/core/draft_metadata_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = suite }));
    const step = b.step("test-draft-metadata-host", "Strict draft-vs-target metadata validation corpus and planted faults");
    step.dependOn(&run.step);
    test_step.dependOn(&run.step);
    const mac = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const mods = @import("metal_targets.zig").metalEngineModules(b, mac, .Debug, draft_ids);
    mods.metal.frameworks.clearRetainingCapacity();
    mods.metal.link_objects.clearRetainingCapacity();
    const idle_root = b.createModule(.{ .root_source_file = b.path("zig/metal_idle_buffers_compile.zig"), .target = mac, .optimize = .Debug, .imports = &.{.{ .name = "tensorfold", .module = mods.engine }} });
    const idle = b.addObject(.{ .name = "metal-idle-buffers-owner", .root_module = idle_root });
    _ = idle.getEmittedBin();
    b.step("compile-metal-idle-buffers-host", "Code-generate the native Metal idle buffer lifecycle without SDK links").dependOn(&idle.step);
    const family_core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_metal.zig"), .target = mac, .imports = &.{.{ .name = "owner", .module = mods.engine }} });
    const root = b.createModule(.{ .root_source_file = b.path("zig/metal_draft_metadata_compile.zig"), .target = mac, .optimize = .Debug, .imports = &.{ .{ .name = "tensorfold", .module = mods.engine }, .{ .name = "family_core", .module = family_core } } });
    const object = b.addObject(.{ .name = "metal-draft-metadata-owner", .root_module = root });
    _ = object.getEmittedBin();
    const owner = b.step("compile-draft-metadata-metal-host", "Check the actual Metal engine and family metadata owner without SDK links");
    owner.dependOn(&object.step);
    step.dependOn(owner);
    test_step.dependOn(owner);
}

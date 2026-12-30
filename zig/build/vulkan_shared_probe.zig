//! Build steps for the Vulkan `.shared` buffer direct write-dispatch-read probe.
const std = @import("std");
const vulkan_build = @import("vulkan.zig");

pub fn steps(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    vulkan: *std.Build.Module,
    o: vulkan_build.Options,
) void {
    const probe = b.addExecutable(.{
        .name = "tf-vulkan-shared-buffer-probe",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/vulkan/shared_buffer_probe.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "vulkan", .module = vulkan }},
        }),
    });
    if (target.result.abi.isAndroid()) probe.root_module.linkSystemLibrary("dl", .{});
    b.step(
        "vulkan-shared-buffer-probe-build",
        "Build the live Vulkan probe for host-visible device-local (.shared) buffers",
    ).dependOn(&b.addInstallArtifact(probe, .{}).step);

    const glslang = o.glslang orelse "glslang";
    const cmd = b.addSystemCommand(&.{ glslang, "-V", "--target-env", "vulkan1.2", "-S", "comp", "-I.", "-o" });
    cmd.setCwd(b.path("zig/kernels/vulkan"));
    const spv = cmd.addOutputFileArg("shared_buffer_probe.spv");
    cmd.addFileArg(b.path("zig/kernels/vulkan/shared_buffer_probe.comp"));
    b.step(
        "vulkan-shared-buffer-shader",
        "Compile the Vulkan .shared buffer probe shader to SPIR-V",
    ).dependOn(&b.addInstallFile(spv, "share/vulkan-shared-buffer-probe/shared_buffer_probe.spv").step);
}

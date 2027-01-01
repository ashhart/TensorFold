//! Build steps for the Vulkan subgroup lane-order probe (32, 128, 256, 512 workgroup sizes).
const std = @import("std");
const vulkan_build = @import("vulkan.zig");

const ProbeImage = struct { name: []const u8, defines: []const []const u8 };
const probe_images = [_]ProbeImage{
    .{ .name = "subgroup_lane_probe_32", .defines = &.{"-DLOCAL_X=32"} },
    .{ .name = "subgroup_lane_probe_128", .defines = &.{"-DLOCAL_X=128"} },
    .{ .name = "subgroup_lane_probe_256", .defines = &.{"-DLOCAL_X=256"} },
    .{ .name = "subgroup_lane_probe_512", .defines = &.{"-DLOCAL_X=512"} },
    .{ .name = "subgroup_lane_probe_wrong_order", .defines = &.{ "-DLOCAL_X=128", "-DCONTROL_WRONG_ORDER" } },
};

pub fn steps(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    vulkan: *std.Build.Module,
    o: vulkan_build.Options,
) void {
    const probe = b.addExecutable(.{
        .name = "tf-vulkan-subgroup-lane-probe",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/vulkan/subgroup_lane_probe.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "vulkan", .module = vulkan }},
        }),
    });
    if (target.result.abi.isAndroid()) probe.root_module.linkSystemLibrary("dl", .{});
    b.step(
        "vulkan-subgroup-lane-probe-build",
        "Build the model-free Vulkan subgroup lane-order probe (32, 128, 256, 512)",
    ).dependOn(&b.addInstallArtifact(probe, .{}).step);

    const glslang = o.glslang orelse "glslang";
    const kernel_dir = b.path("zig/kernels/vulkan");
    const shader_step = b.step(
        "vulkan-subgroup-lane-shaders",
        "Compile Vulkan subgroup lane-order probe shaders (32, 128, 256, 512) to SPIR-V",
    );
    for (probe_images) |img| {
        const cmd = b.addSystemCommand(&.{ glslang, "-V", "--target-env", "vulkan1.2", "-S", "comp", "-I." });
        cmd.setCwd(kernel_dir);
        for (img.defines) |def| cmd.addArg(def);
        cmd.addArg("-o");
        const spv = cmd.addOutputFileArg(b.fmt("{s}.spv", .{img.name}));
        cmd.addFileArg(b.path("zig/kernels/vulkan/subgroup_lane_probe.comp"));
        shader_step.dependOn(&b.addInstallFile(spv, b.fmt("share/vulkan-subgroup-lane-shaders/{s}.spv", .{img.name})).step);
    }
}

//! Muse Glimmer 1.5's HIP image tower module (`hip_vision.zig`: tower, processor, splice), its host tests and its tool.
const std = @import("std");

/// The tower over the HIP runtime and the core, with media.zig's processor through core_bridge.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, hip: *std.Build.Module) *std.Build.Module {
    const core = hip.import_table.get("core").?;
    const bridge = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/core_bridge.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} });
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/hip_vision.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "hip", .module = hip }, .{ .name = "core", .module = core }, .{ .name = "core_bridge", .module = bridge } } });
}

/// test-muse-glimmer-vision-hip-host (part of `test`), check-muse-glimmer-vision-hip-host and the GPU tool step.
pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, host_hip: *std.Build.Module, gpu_hip: *std.Build.Module, test_step: *std.Build.Step) void {
    const host = module(b, b.graph.host, optimize, host_hip);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = host }));
    b.step("test-muse-glimmer-vision-hip-host", "Muse Glimmer HIP vision sizes, scratch layout and plan without devices").dependOn(&run.step);
    test_step.dependOn(&run.step);
    const check = tool(b, b.graph.host, optimize, host);
    b.step("check-muse-glimmer-vision-hip-host", "Compile tf-muse-glimmer-vision-hip with inert kernels, without GPU execution").dependOn(&check.step);
    test_step.dependOn(&check.step);
    const contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_muse_glimmer_vision.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = host_hip }, .{ .name = "core", .module = host_hip.import_table.get("core").? }, .{ .name = "muse_glimmer_hip_vision", .module = host } },
    }) }));
    b.step("test-muse-glimmer-vision-contract-host", "Muse Glimmer HIP vision contract references, allowances and launch guards without a device").dependOn(&contract.step);
    test_step.dependOn(&contract.step);
    const exe = b.addInstallArtifact(tool(b, target, optimize, module(b, target, optimize, gpu_hip)), .{});
    b.step("muse-glimmer-vision-hip", "tf-muse-glimmer-vision-hip: Muse Glimmer 1.5's HIP image tower rows and encode time on one image (-Dhip-arch)").dependOn(&exe.step);
}

fn tool(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, vision: *std.Build.Module) *std.Build.Step.Compile {
    return b.addExecutable(.{ .name = "tf-muse-glimmer-vision-hip", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/muse_glimmer_vision_hip.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "hip", .module = vision.import_table.get("hip").? }, .{ .name = "muse_glimmer_hip_vision", .module = vision } },
    }) });
}

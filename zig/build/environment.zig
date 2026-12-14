//! The shared strict environment parser host step, without a driver or GPU.
const std = @import("std");

pub fn tests(b: *std.Build, parent: *std.Build.Step) void {
    const environment = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/platform/environment.zig"), .target = b.graph.host, .link_libc = true }) });
    const environment_step = b.step("test-environment-host", "Strict startup parsers, unchanged valid settings and named refusals without a driver");
    environment_step.dependOn(&b.addRunArtifact(environment).step);
    // TF_ERNIE55_L2PF's strict default-off row, beside the pinned registry rather than inside it
    const ernie_l2pf = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/platform/environment_ernie5_5_l2pf_test.zig"), .target = b.graph.host, .link_libc = true }) });
    environment_step.dependOn(&b.addRunArtifact(ernie_l2pf).step);
    // TF_VULKAN_BF16_ADD_FIX's parse and add-image choice: zig/src/vulkan/add_fix.zig needs no Vulkan headers.
    const add_fix = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/add_fix.zig"), .target = b.graph.host, .link_libc = true }) });
    environment_step.dependOn(&b.addRunArtifact(add_fix).step);
    const matvec = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_matvec.zig"), .target = b.graph.host, .link_libc = true }) });
    const matvec_step = b.step("test-bf16-matvec-host", "BF16 one-row multi-output count parsing and launch grids");
    matvec_step.dependOn(&b.addRunArtifact(matvec).step);
    parent.dependOn(matvec_step);
    parent.dependOn(environment_step);
    const glm_startup = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/native/glm_host.zig"), .target = b.graph.host, .link_libc = true }), .filters = &.{"GLM startup warm-up:"} });
    b.step("test-glm-startup-warmup-host", "Actual GLM Metal startup opt-in reader without devices").dependOn(&b.addRunArtifact(glm_startup).step);
}

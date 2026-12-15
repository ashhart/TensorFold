//! The shared strict environment parser host step, without a driver or GPU.
const std = @import("std");

pub fn tests(b: *std.Build, parent: *std.Build.Step) void {
    const environment = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/platform/environment.zig"), .target = b.graph.host, .link_libc = true }) });
    const environment_step = b.step("test-environment-host", "Strict startup parsers, unchanged valid settings and named refusals without a driver");
    environment_step.dependOn(&b.addRunArtifact(environment).step);
    // TF_VULKAN_BF16_ADD_FIX's parse and add-image choice: zig/src/vulkan/add_fix.zig needs no Vulkan headers.
    const add_fix = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/add_fix.zig"), .target = b.graph.host, .link_libc = true }) });
    environment_step.dependOn(&b.addRunArtifact(add_fix).step);
    const scan_policy = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/greedy.zig"), .target = b.graph.host, .link_libc = true });
    scan_policy.addImport("stage1_params", b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/params.zig"), .target = b.graph.host }));
    const scan = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/vulkan/scan_policy_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "scan_policy", .module = scan_policy }} }), .filters = &.{"finite scan bundle policy:"} }));
    scan.has_side_effects = true;
    scan.setCwd(b.path("."));
    environment_step.dependOn(&scan.step);
    b.step("test-vulkan-scan-optin-host", "Actual finite-scan bundle policy and receipt/native wiring without SDK or driver").dependOn(&scan.step);
    // TF_VULKAN_PLE_SHUFFLE's parse, admission and gate-image choice, with qwen4_ple.comp for its source checks.
    const ple_comp = b.addWriteFiles();
    _ = ple_comp.addCopyFile(b.path("zig/kernels/vulkan/qwen4_ple.comp"), "qwen4_ple.comp");
    const ple_sources = b.createModule(.{ .root_source_file = ple_comp.add("comp_sources.zig", "pub const qwen4_ple = @embedFile(\"qwen4_ple.comp\");\n") });
    const ple_path = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/ple_path.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "vulkan_comp_sources", .module = ple_sources }} }) });
    const ple_run = b.addRunArtifact(ple_path);
    environment_step.dependOn(&ple_run.step);
    b.step("test-vulkan-ple-host", "Vulkan PLE default image, opt-in capabilities and ordered-sum source without a driver").dependOn(&ple_run.step);
    const argreduce_comp = b.addWriteFiles();
    _ = argreduce_comp.addCopyFile(b.path("zig/kernels/vulkan/argreduce_chunk.comp"), "argreduce_chunk.comp");
    _ = argreduce_comp.addCopyFile(b.path("zig/kernels/vulkan/argreduce_combine.comp"), "argreduce_combine.comp");
    const argreduce_sources = b.createModule(.{ .root_source_file = argreduce_comp.add("comp_sources.zig", "pub const argreduce_chunk = @embedFile(\"argreduce_chunk.comp\");\npub const argreduce_combine = @embedFile(\"argreduce_combine.comp\");\n") });
    const argreduce_sg = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/argreduce_sg.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "vulkan_comp_sources", .module = argreduce_sources }} }) });
    const argreduce_run = b.addRunArtifact(argreduce_sg);
    environment_step.dependOn(&argreduce_run.step);
    b.step("test-vulkan-argreduce-sg-host", "Vulkan argreduce subgroup fold contract, tie/NaN parity and source checks without a driver").dependOn(&argreduce_run.step);
    const tfq6_comp = b.addWriteFiles();
    _ = tfq6_comp.addCopyFile(b.path("zig/kernels/vulkan/tfq6_a8_prepare.comp"), "tfq6_a8_prepare.comp");
    const tfq6_sources = b.createModule(.{ .root_source_file = tfq6_comp.add("comp_sources.zig", "pub const tfq6_a8_prepare = @embedFile(\"tfq6_a8_prepare.comp\");\n") });
    const tfq6_sg = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/tfq6_prepare_sg.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "vulkan_comp_sources", .module = tfq6_sources }} }) });
    const tfq6_run = b.addRunArtifact(tfq6_sg);
    environment_step.dependOn(&tfq6_run.step);
    b.step("test-vulkan-tfq6-prepare-sg-host", "Vulkan tfq6_a8_prepare subgroup max parity, NaN/subnormal controls and source checks without a driver").dependOn(&tfq6_run.step);
    const tfq6_bundle = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/vulkan/tfq6_bundle_host.zig"), .target = b.graph.host, .imports = &.{
        .{ .name = "tfq6_images", .module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/tfq6_images.zig"), .target = b.graph.host }) },
        .{ .name = "tfq6_prepare_sg", .module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/tfq6_prepare_sg.zig"), .target = b.graph.host }) },
    } }) }));
    tfq6_bundle.has_side_effects = true;
    tfq6_bundle.setCwd(b.path("."));
    environment_step.dependOn(&tfq6_bundle.step);
    b.step("test-vulkan-tfq6-bundle-host", "Actual TFP6 bundle constructor, subgroup prepare selection and served/probe wiring without SDK or driver").dependOn(&tfq6_bundle.step);
    const matvec = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_matvec.zig"), .target = b.graph.host, .link_libc = true }) });
    const matvec_step = b.step("test-bf16-matvec-host", "BF16 one-row multi-output count parsing and launch grids");
    matvec_step.dependOn(&b.addRunArtifact(matvec).step);
    parent.dependOn(matvec_step);
    parent.dependOn(environment_step);
    const glm_startup = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/native/glm_host.zig"), .target = b.graph.host, .link_libc = true }), .filters = &.{"GLM startup warm-up:"} });
    b.step("test-glm-startup-warmup-host", "Actual GLM Metal startup opt-in reader without devices").dependOn(&b.addRunArtifact(glm_startup).step);
}

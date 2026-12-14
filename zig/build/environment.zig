//! The shared strict environment parser host step, without a driver or GPU.
const std = @import("std");

pub fn tests(b: *std.Build, parent: *std.Build.Step) void {
    const environment = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/platform/environment.zig"), .target = b.graph.host, .link_libc = true }) });
    const environment_run = b.addRunArtifact(environment);
    environment_run.setCwd(b.path("."));
    const environment_step = b.step("test-environment-host", "Strict startup parsers, unchanged valid settings and named refusals without a driver");
    environment_step.dependOn(&environment_run.step);
    const nemochonk_doc = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/environment_nemochonk.zig"),
        .target = b.graph.host,
        .link_libc = true,
    });
    const nemochonk_doc_test = b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/platform/environment_nemochonk_doc_host.zig"),
            .target = b.graph.host,
            .link_libc = true,
            .imports = &.{.{ .name = "environment_nemochonk", .module = nemochonk_doc }},
        }),
        .filters = &.{"docs/environment.md lists every NemoChonk registry flag"},
    }));
    nemochonk_doc_test.has_side_effects = true;
    nemochonk_doc_test.setCwd(b.path("."));
    environment_step.dependOn(&nemochonk_doc_test.step);
        // TF_ERNIE55_L2PF's strict default-off row, beside the pinned registry rather than inside it
    const ernie_l2pf = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/platform/environment_ernie5_5_l2pf_test.zig"), .target = b.graph.host, .link_libc = true }) });
    environment_step.dependOn(&b.addRunArtifact(ernie_l2pf).step);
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
    // TF_VULKAN_GDN_SPLIT_SG's parse and fold-image choice: the same policy shape as the finite scan.
    const split_policy = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/gdn.zig"), .target = b.graph.host, .link_libc = true });
    split_policy.addImport("stage1_params", b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/params.zig"), .target = b.graph.host }));
    const split = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/vulkan/split_policy_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "split_policy", .module = split_policy }} }), .filters = &.{"gdn split fold policy:"} }));
    split.has_side_effects = true;
    split.setCwd(b.path("."));
    environment_step.dependOn(&split.step);
    b.step("test-vulkan-split-optin-host", "Actual gdn_split fold bundle policy and native/forced-path wiring without SDK or driver").dependOn(&split.step);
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
    const fl_comp = b.addWriteFiles();
    _ = fl_comp.addCopyFile(b.path("zig/kernels/vulkan/finite_logits.comp"), "finite_logits.comp");
    _ = fl_comp.addCopyFile(b.path("zig/kernels/vulkan/contract_controls_greedy.comp"), "contract_controls_greedy.comp");
    const fl_sources = b.createModule(.{ .root_source_file = fl_comp.add("comp_sources.zig", "pub const finite_logits = @embedFile(\"finite_logits.comp\");\npub const contract_controls_greedy = @embedFile(\"contract_controls_greedy.comp\");\n") });
    const fl_sg = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/finite_control_sg.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "vulkan_comp_sources", .module = fl_sources }} }) });
    const fl_run = b.addRunArtifact(fl_sg);
    environment_step.dependOn(&fl_run.step);
    b.step("test-vulkan-finite-logits-sg-host", "Vulkan finite_logits and greedy control subgroup fold parity and source checks without a driver").dependOn(&fl_run.step);
    // TF_VULKAN_NORM_SUBGROUP's parse and the image at all six norm sites, also without Vulkan headers.
    const norm_select = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/norm_select_test.zig"), .target = b.graph.host, .link_libc = true }) });
    environment_step.dependOn(&b.addRunArtifact(norm_select).step);
    // TF_ERNIE55_CONFIDENCE's strict default-on row, beside the pinned registry rather than inside it
    const ernie = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/platform/environment_ernie5_5_test.zig"), .target = b.graph.host, .link_libc = true }) });
    environment_step.dependOn(&b.addRunArtifact(ernie).step);
    const matvec = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_matvec.zig"), .target = b.graph.host, .link_libc = true }) });
    const matvec_step = b.step("test-bf16-matvec-host", "BF16 one-row multi-output count parsing and launch grids");
    matvec_step.dependOn(&b.addRunArtifact(matvec).step);
    parent.dependOn(matvec_step);
    parent.dependOn(environment_step);
    const glm_startup = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/native/glm_host.zig"), .target = b.graph.host, .link_libc = true }), .filters = &.{"GLM startup warm-up:"} });
    b.step("test-glm-startup-warmup-host", "Actual GLM Metal startup opt-in reader without devices").dependOn(&b.addRunArtifact(glm_startup).step);
}

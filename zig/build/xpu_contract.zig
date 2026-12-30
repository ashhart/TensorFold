//! The XPU kernel contract's limits audit: the compiled images' .ze_info and gate 5, with no GPU.
const std = @import("std");
const kernel_contract = @import("kernel_contract.zig");

/// `-Dxpu-contract=true`: tf-xpu-kernel-contract, the objects it reads, and the no-GPU audit.
pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, ocloc: []const u8, device: []const u8, prebuilt: ?[]const u8, ngen_include: []const u8) void {
    const core = kernel_contract.module(b, target, optimize);
    const exe = b.addExecutable(.{ .name = "tf-xpu-kernel-contract", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/contract_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    }) });
    b.step("tf-xpu-kernel-contract", "Build the XPU limits audit (no GPU, no ocloc)").dependOn(&b.addInstallArtifact(exe, .{}).step);

    // ocloc writes a native zebin beside the SPIR-V; the audit reads the zebin's .ze_info
    const files = b.addWriteFiles();
    const opts = "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread";
    const glue = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    glue.addFileArg(b.path("zig/kernels/xpu/qwen27/glue.cl"));
    glue.addArgs(&.{ "-device", device, "-options", b.fmt("{s} -I zig/kernels/xpu/qwen27", .{opts}), "-output_no_suffix", "-output", "glue", "-out_dir" });
    glue.setCwd(b.path("."));
    for ([_][]const u8{ "glue_attn.cl", "glue_quant.cl" }) |part| glue.addFileInput(b.path(b.fmt("zig/kernels/xpu/qwen27/{s}", .{part})));
    const glue_dir = glue.addOutputDirectoryArg("ocloc-glue");
    _ = files.addCopyFile(glue_dir.path(b, "glue.bin"), b.fmt("{s}/glue.bin", .{device}));
    const tp_obj = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    tp_obj.addFileArg(b.path("zig/kernels/xpu/tp.cl"));
    tp_obj.addArgs(&.{ "-device", device, "-options", opts, "-output_no_suffix", "-output", "tp", "-out_dir" });
    tp_obj.setCwd(b.path("."));
    const tp_dir = tp_obj.addOutputDirectoryArg("ocloc-tp");
    _ = files.addCopyFile(tp_dir.path(b, "tp.bin"), b.fmt("{s}/tp.bin", .{device}));
    const ctl = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    ctl.addFileArg(b.path("zig/kernels/xpu/contract_controls.cl"));
    ctl.addArgs(&.{ "-device", device, "-options", opts, "-output_no_suffix", "-output", "contract_controls", "-out_dir" });
    ctl.setCwd(b.path("."));
    const ctl_dir = ctl.addOutputDirectoryArg("ocloc-controls");
    _ = files.addCopyFile(ctl_dir.path(b, "contract_controls.bin"), b.fmt("{s}/contract_controls.bin", .{device}));
    _ = files.addCopyFile(flashnextFp8(b, ocloc, device), b.fmt("{s}/flashnext_fp8.bin", .{device}));
    _ = files.addCopyFile(tfq6Image(b, ocloc, device), b.fmt("{s}/tfq6.bin", .{device}));
    _ = files.addCopyFile(qwen4Image(b, ocloc, device, true), b.fmt("{s}/flashnext_ultra.bin", .{device}));
    for (contract_images) |src| {
        _ = files.addCopyFile(object(b, ocloc, device, src), b.fmt("{s}/{s}.bin", .{ device, src.name }));
    }
    projNgen(b, files, ngen_include, device, false);
    const install = b.addInstallDirectory(.{
        .source_dir = files.getDirectory(),
        .install_dir = .prefix,
        .install_subdir = "xpu-contract",
    });
    b.step("xpu-kernel-contract-objects", "Compile every registered XPU image and the controls to zebins (needs ocloc, no GPU)").dependOn(&install.step);

    const audit = b.addRunArtifact(exe);
    audit.addArg("limits");
    audit.addDirectoryArg(files.getDirectory());
    b.step("xpu-kernel-contract-limits", "Every registered XPU launch against the BMG card and its compiled images (no GPU)").dependOn(&audit.step);
    expNgen(b, files, ngen_include, device, false);
    runner(b, target, optimize, ocloc, device, prebuilt, ngen_include);
    @import("xe2_dpas.zig").steps(b, target, optimize, ocloc, device);
}

/// The device runner: gates 1 to 4 and gate 5 live on a card, with the images linked in; `prebuilt` is -Dxpu-images.
pub fn runner(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, ocloc: []const u8, device: []const u8, prebuilt: ?[]const u8, ngen_include: []const u8) void {
    const core = kernel_contract.module(b, target, optimize);
    const ze = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/ze.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const options = b.addOptions();
    options.addOption(bool, "with_kernels", false); // the runner links its own images
    options.addOption(bool, "dpas", true);
    const xpu = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    xpu.addOptions("kernel_options", options);
    xpu.addImport("ze", ze);
    xpu.addImport("core", core);

    const files = b.addWriteFiles();
    // one inventory for generation, the prebuilt copy and the embedded module: a mismatch fails a host test
    const embedded = [_][]const u8{ "glue", "tp", "decode", "drafter128", "contract_attn_upstream", "contract_merge_upstream", "contract_controls", "contract_gate_controls", "flashnext_fp8", "flashnext35_gdnexact", "flashnext35_ctrlfast", "flashnext_ultra", "tfq6", "inkling2_attention", "contract_inkling2_upstream", "contract_inkling2_controls", "contract_probe", "contract_inkling2_prep_rsqrt", "contract_inkling2_prep_sqrt", "inkling2_glue", "inkling2_glue_tiny", "contract_inkling2_glue_upstream", "contract_inkling2_glue_c_sum", "contract_inkling2_glue_c_round", "contract_inkling2_glue_c_recip", "contract_inkling2_glue_c_tie", "contract_inkling2_glue_c_slice", "contract_probe_glue", "contract_inkling2_glue_c_fold", "contract_inkling2_glue_c_math", "inkling2_experts", "contract_inkling2_experts_upstream", "contract_inkling2_experts_controls", "contract_inkling2_experts_probe", "contract_inkling2_experts_act_round", "contract_inkling2_experts_act_trunc", "contract_inkling2_experts_act_mid", "contract_inkling2_experts_combine", "contract_inkling2_experts_scatter", "inkling2_loop", "contract_inkling2_loop_upstream", "contract_probe_loop", "contract_inkling2_loop_c_sum", "contract_inkling2_loop_c_part", "contract_inkling2_loop_c_block", "contract_inkling2_loop_c_round", "contract_inkling2_loop_c_recip", "contract_inkling2_loop_c_score", "contract_inkling2_loop_c_state", "contract_inkling2_loop_c_term", "contract_inkling2_loop_c_math", "contract_inkling2_loop_c_cr0", "inkling2_dspark", "contract_inkling2_dspark_upstream", "contract_probe_dspark", "contract_inkling2_dspark_c_sum", "contract_inkling2_dspark_c_add", "contract_inkling2_dspark_c_silu", "contract_inkling2_dspark_c_gate", "contract_inkling2_dspark_c_tie", "contract_inkling2_dspark_c_merge", "contract_inkling2_dspark_c_math", "inkling2_vision", "contract_inkling2_vision_c_kblock", "contract_inkling2_vision_c_round", "contract_inkling2_vision_c_sum", "contract_inkling2_vision_c_score", "contract_inkling2_vision_c_sign", "contract_inkling2_vision_c_merge", "contract_inkling2_vision_c_pos", "contract_probe_vision", "inkling2_attention_tiny_sliding", "inkling2_attention_tiny_global", "contract_inkling2_upstream_tiny_sliding", "contract_inkling2_upstream_tiny_global", "contract_inkling2_controls_tiny_global" };
    if (prebuilt) |dir| {
        for (embedded) |name| {
            _ = files.addCopyFile(.{ .cwd_relative = b.fmt("{s}/{s}.bin", .{ dir, name }) }, b.fmt("{s}.bin", .{name}));
        }
        for (proj_p_images) |z| _ = files.addCopyFile(.{ .cwd_relative = b.fmt("{s}/{s}.bin", .{ dir, z[0] }) }, b.fmt("{s}.bin", .{z[0]}));
    } else {
        _ = files.addCopyFile(flashnextFp8(b, ocloc, device), "flashnext_fp8.bin");
        _ = files.addCopyFile(flashnextGdnExact35(b, ocloc, device), "flashnext35_gdnexact.bin");
        _ = files.addCopyFile(flashnextCtrlFast35(b, ocloc, device), "flashnext35_ctrlfast.bin");
        _ = files.addCopyFile(tfq6Image(b, ocloc, device), "tfq6.bin");
        _ = files.addCopyFile(qwen4Image(b, ocloc, device, true), "flashnext_ultra.bin");
        const opts = "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread";
        const glue = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
        glue.addFileArg(b.path("zig/kernels/xpu/qwen27/glue.cl"));
        glue.addArgs(&.{ "-device", device, "-options", b.fmt("{s} -I zig/kernels/xpu/qwen27", .{opts}), "-output_no_suffix", "-output", "glue", "-out_dir" });
        glue.setCwd(b.path("."));
        for ([_][]const u8{ "glue_attn.cl", "glue_quant.cl" }) |part| glue.addFileInput(b.path(b.fmt("zig/kernels/xpu/qwen27/{s}", .{part})));
        const glue_dir = glue.addOutputDirectoryArg("ocloc-glue-run");
        _ = files.addCopyFile(glue_dir.path(b, "glue.bin"), "glue.bin");
        for ([_][2][]const u8{
            .{ "tp", "zig/kernels/xpu/tp.cl" },
            .{ "contract_controls", "zig/kernels/xpu/contract_controls.cl" },
            .{ "contract_gate_controls", "zig/kernels/xpu/contract_gate_controls.cl" },
        }) |pair| {
            const run = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
            run.addFileArg(b.path(pair[1]));
            run.addArgs(&.{ "-device", device, "-options", opts, "-output_no_suffix", "-output", pair[0], "-out_dir" });
            run.setCwd(b.path("."));
            const dir = run.addOutputDirectoryArg(b.fmt("ocloc-{s}-run", .{pair[0]}));
            _ = files.addCopyFile(dir.path(b, b.fmt("{s}.bin", .{pair[0]})), b.fmt("{s}.bin", .{pair[0]}));
        }
        for (contract_images) |src| {
            if (std.mem.eql(u8, src.name, "contract_gate_controls")) continue; // built with the other controls above
            _ = files.addCopyFile(object(b, ocloc, device, src), b.fmt("{s}.bin", .{src.name}));
        }
        projNgen(b, files, ngen_include, "", false);
    }
    expNgen(b, files, ngen_include, "", false);
    const images = b.createModule(.{ .root_source_file = files.add("xpu_contract_images.zig", b.fmt("{s}{s}", .{
        \\pub const glue align(8) = @embedFile("glue.bin").*;
        \\pub const tp align(8) = @embedFile("tp.bin").*;
        \\pub const decode align(8) = @embedFile("decode.bin").*;
        \\pub const drafter128 align(8) = @embedFile("drafter128.bin").*;
        \\pub const attn_upstream align(8) = @embedFile("contract_attn_upstream.bin").*;
        \\pub const merge_upstream align(8) = @embedFile("contract_merge_upstream.bin").*;
        \\pub const controls align(8) = @embedFile("contract_controls.bin").*;
        \\pub const gate_controls align(8) = @embedFile("contract_gate_controls.bin").*;
        \\pub const flashnext_fp8 align(8) = @embedFile("flashnext_fp8.bin").*;
        \\pub const flashnext35_gdnexact align(8) = @embedFile("flashnext35_gdnexact.bin").*;
        \\pub const flashnext35_ctrlfast align(8) = @embedFile("flashnext35_ctrlfast.bin").*;
        \\pub const flashnext_ultra align(8) = @embedFile("flashnext_ultra.bin").*;
        \\pub const tfq6 align(8) = @embedFile("tfq6.bin").*;
        \\pub const inkling2 align(8) = @embedFile("inkling2_attention.bin").*;
        \\pub const inkling2_glue align(8) = @embedFile("inkling2_glue.bin").*;
        \\pub const inkling2_glue_tiny align(8) = @embedFile("inkling2_glue_tiny.bin").*;
        \\pub const inkling2_attention_tiny_sliding align(8) = @embedFile("inkling2_attention_tiny_sliding.bin").*;
        \\pub const inkling2_attention_tiny_global align(8) = @embedFile("inkling2_attention_tiny_global.bin").*;
        \\pub const contract_inkling2_upstream_tiny_sliding align(8) = @embedFile("contract_inkling2_upstream_tiny_sliding.bin").*;
        \\pub const contract_inkling2_upstream_tiny_global align(8) = @embedFile("contract_inkling2_upstream_tiny_global.bin").*;
        \\pub const contract_inkling2_controls_tiny_global align(8) = @embedFile("contract_inkling2_controls_tiny_global.bin").*;
        \\pub const contract_inkling2_glue_upstream align(8) = @embedFile("contract_inkling2_glue_upstream.bin").*;
        \\pub const contract_inkling2_glue_c_sum align(8) = @embedFile("contract_inkling2_glue_c_sum.bin").*;
        \\pub const contract_inkling2_glue_c_round align(8) = @embedFile("contract_inkling2_glue_c_round.bin").*;
        \\pub const contract_inkling2_glue_c_recip align(8) = @embedFile("contract_inkling2_glue_c_recip.bin").*;
        \\pub const contract_inkling2_glue_c_tie align(8) = @embedFile("contract_inkling2_glue_c_tie.bin").*;
        \\pub const contract_inkling2_glue_c_slice align(8) = @embedFile("contract_inkling2_glue_c_slice.bin").*;
        \\pub const contract_inkling2_glue_c_fold align(8) = @embedFile("contract_inkling2_glue_c_fold.bin").*;
        \\pub const contract_inkling2_glue_c_math align(8) = @embedFile("contract_inkling2_glue_c_math.bin").*;
        \\pub const inkling2_loop align(8) = @embedFile("inkling2_loop.bin").*;
        \\pub const contract_inkling2_loop_upstream align(8) = @embedFile("contract_inkling2_loop_upstream.bin").*;
        \\pub const contract_probe_loop align(8) = @embedFile("contract_probe_loop.bin").*;
        \\pub const contract_inkling2_loop_c_sum align(8) = @embedFile("contract_inkling2_loop_c_sum.bin").*;
        \\pub const contract_inkling2_loop_c_part align(8) = @embedFile("contract_inkling2_loop_c_part.bin").*;
        \\pub const contract_inkling2_loop_c_block align(8) = @embedFile("contract_inkling2_loop_c_block.bin").*;
        \\pub const contract_inkling2_loop_c_round align(8) = @embedFile("contract_inkling2_loop_c_round.bin").*;
        \\pub const contract_inkling2_loop_c_recip align(8) = @embedFile("contract_inkling2_loop_c_recip.bin").*;
        \\pub const contract_inkling2_loop_c_score align(8) = @embedFile("contract_inkling2_loop_c_score.bin").*;
        \\pub const contract_inkling2_loop_c_state align(8) = @embedFile("contract_inkling2_loop_c_state.bin").*;
        \\pub const contract_inkling2_loop_c_term align(8) = @embedFile("contract_inkling2_loop_c_term.bin").*;
        \\pub const contract_inkling2_loop_c_math align(8) = @embedFile("contract_inkling2_loop_c_math.bin").*;
        \\pub const contract_inkling2_loop_c_cr0 align(8) = @embedFile("contract_inkling2_loop_c_cr0.bin").*;
        \\pub const inkling2_dspark align(8) = @embedFile("inkling2_dspark.bin").*;
        \\pub const contract_inkling2_dspark_upstream align(8) = @embedFile("contract_inkling2_dspark_upstream.bin").*;
        \\pub const contract_probe_dspark align(8) = @embedFile("contract_probe_dspark.bin").*;
        \\pub const contract_inkling2_dspark_c_sum align(8) = @embedFile("contract_inkling2_dspark_c_sum.bin").*;
        \\pub const contract_inkling2_dspark_c_add align(8) = @embedFile("contract_inkling2_dspark_c_add.bin").*;
        \\pub const contract_inkling2_dspark_c_silu align(8) = @embedFile("contract_inkling2_dspark_c_silu.bin").*;
        \\pub const contract_inkling2_dspark_c_gate align(8) = @embedFile("contract_inkling2_dspark_c_gate.bin").*;
        \\pub const contract_inkling2_dspark_c_tie align(8) = @embedFile("contract_inkling2_dspark_c_tie.bin").*;
        \\pub const contract_inkling2_dspark_c_merge align(8) = @embedFile("contract_inkling2_dspark_c_merge.bin").*;
        \\pub const contract_inkling2_dspark_c_math align(8) = @embedFile("contract_inkling2_dspark_c_math.bin").*;
        \\pub const inkling2_upstream align(8) = @embedFile("contract_inkling2_upstream.bin").*;
        \\pub const inkling2_controls align(8) = @embedFile("contract_inkling2_controls.bin").*;
        \\pub const contract_probe align(8) = @embedFile("contract_probe.bin").*;
        \\pub const contract_probe_glue align(8) = @embedFile("contract_probe_glue.bin").*;
        \\pub const contract_inkling2_prep_rsqrt align(8) = @embedFile("contract_inkling2_prep_rsqrt.bin").*;
        \\pub const contract_inkling2_prep_sqrt align(8) = @embedFile("contract_inkling2_prep_sqrt.bin").*;
        \\pub const inkling2_vision align(8) = @embedFile("inkling2_vision.bin").*;
        \\pub const contract_inkling2_vision_c_kblock align(8) = @embedFile("contract_inkling2_vision_c_kblock.bin").*;
        \\pub const contract_inkling2_vision_c_round align(8) = @embedFile("contract_inkling2_vision_c_round.bin").*;
        \\pub const contract_inkling2_vision_c_sum align(8) = @embedFile("contract_inkling2_vision_c_sum.bin").*;
        \\pub const contract_inkling2_vision_c_score align(8) = @embedFile("contract_inkling2_vision_c_score.bin").*;
        \\pub const contract_inkling2_vision_c_sign align(8) = @embedFile("contract_inkling2_vision_c_sign.bin").*;
        \\pub const contract_inkling2_vision_c_merge align(8) = @embedFile("contract_inkling2_vision_c_merge.bin").*;
        \\pub const contract_inkling2_vision_c_pos align(8) = @embedFile("contract_inkling2_vision_c_pos.bin").*;
        \\pub const contract_probe_vision align(8) = @embedFile("contract_probe_vision.bin").*;
        \\pub const inkling2_proj_p align(8) = @embedFile("inkling2_proj_p.bin").*;
        \\pub const contract_inkling2_proj_p_slices align(8) = @embedFile("contract_inkling2_proj_p_slices.bin").*;
        \\pub const contract_inkling2_proj_p_trunc align(8) = @embedFile("contract_inkling2_proj_p_trunc.bin").*;
        \\pub const contract_inkling2_proj_p_denorm align(8) = @embedFile("contract_inkling2_proj_p_denorm.bin").*;
        \\pub const experts align(8) = @embedFile("inkling2_experts.bin").*;
        \\pub const experts_upstream align(8) = @embedFile("contract_inkling2_experts_upstream.bin").*;
        \\pub const experts_controls align(8) = @embedFile("contract_inkling2_experts_controls.bin").*;
        \\pub const experts_probe align(8) = @embedFile("contract_inkling2_experts_probe.bin").*;
        \\pub const experts_act_round align(8) = @embedFile("contract_inkling2_experts_act_round.bin").*;
        \\pub const experts_act_trunc align(8) = @embedFile("contract_inkling2_experts_act_trunc.bin").*;
        \\pub const experts_act_mid align(8) = @embedFile("contract_inkling2_experts_act_mid.bin").*;
        \\pub const experts_scatter align(8) = @embedFile("contract_inkling2_experts_scatter.bin").*;
        \\pub const experts_combine align(8) = @embedFile("contract_inkling2_experts_combine.bin").*;
        ,
        expImagesSource(b, false),
    })), .target = target, .optimize = optimize });
    const state_exe = b.addExecutable(.{ .name = "tf-inkling2-state-check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/inkling2_state_check.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "xpu", .module = xpu },
            .{ .name = "inkling2_xpu", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_attention.zig"), .target = target, .optimize = optimize }) },
        },
    }) });
    b.step("tf-inkling2-state-check", "Build the Inkling 2 stream-state check for a card: a snapshot restored byte for byte").dependOn(&b.addInstallArtifact(state_exe, .{}).step);
    const run_core = @import("inkling2_xpu.zig").fullCore(b, target);
    const run_xpu = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    run_xpu.addOptions("kernel_options", options);
    run_xpu.addImport("ze", ze);
    run_xpu.addImport("core", run_core);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/xpu_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = run_core }, .{ .name = "lanes", .module = lanes }, .{ .name = "xpu", .module = run_xpu }, .{ .name = "xpu_inkling2_images", .module = serving(b, ocloc, device, ngen_include) } },
    });
    const forward_exe = b.addExecutable(.{ .name = "tf-inkling2-forward-xpu", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/inkling2_forward_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "xpu", .module = run_xpu },
            .{ .name = "xpu_contract_images", .module = images },
            .{ .name = "inkling2_run", .module = family },
        },
    }) });
    const serving_exe = b.addExecutable(.{ .name = "tf-inkling2-serving-xpu", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/inkling2_serving_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "xpu", .module = run_xpu },
            .{ .name = "xpu_contract_images", .module = images },
            .{ .name = "inkling2_run", .module = family },
            .{ .name = "lanes", .module = lanes },
        },
    }) });
    const logprobs_exe = b.addExecutable(.{ .name = "tf-inkling2-logprobs-xpu", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/inkling2_logprobs_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "xpu", .module = run_xpu },
            .{ .name = "xpu_contract_images", .module = images },
            .{ .name = "inkling2_run", .module = family },
            .{ .name = "lanes", .module = lanes },
        },
    }) });
    b.step("tf-inkling2-logprobs-xpu", "Build the Inkling 2 logprobs and decisions check for a card: the lanes against the forward's own logits").dependOn(&b.addInstallArtifact(logprobs_exe, .{}).step);
    const dspark_exe = b.addExecutable(.{ .name = "tf-inkling2-dspark-xpu", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/inkling2_dspark_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "xpu", .module = run_xpu },
            .{ .name = "xpu_contract_images", .module = images },
            .{ .name = "inkling2_run", .module = family },
            .{ .name = "lanes", .module = lanes },
        },
    }) });
    b.step("tf-inkling2-dspark-xpu", "Build the Inkling 2 DSpark check for a card: drafted lanes against the same without drafts").dependOn(&b.addInstallArtifact(dspark_exe, .{}).step);
    b.step("tf-inkling2-serving-xpu", "Build the Inkling 2 serving check for a card: the lanes against the forward driven directly").dependOn(&b.addInstallArtifact(serving_exe, .{}).step);
    b.step("tf-inkling2-forward-xpu", "Build the Inkling 2 forward driver for a card (smoke and the fidelity bar)").dependOn(&b.addInstallArtifact(forward_exe, .{}).step);
    const exe = b.addExecutable(.{ .name = "tf-xpu-contract-run", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/contract_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = core },
            .{ .name = "xpu", .module = xpu },
            .{ .name = "ze", .module = ze },
            .{ .name = "xpu_contract_images", .module = images },
            .{ .name = "inkling2_xpu", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_attention.zig"), .target = target, .optimize = optimize }) },
            .{ .name = "inkling2_experts_xpu", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_experts.zig"), .target = target, .optimize = optimize }) },
        },
    }) });
    // the inventory's structural check: what the module embeds is exactly what both branches copy
    const inventory_options = b.addOptions();
    inventory_options.addOption([]const []const u8, "embeds", &embedded);
    inventory_options.addOption([]const []const u8, "ngen", ngenNames(b));
    const inventory_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/contract_images_inventory.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "xpu_contract_inventory_options", .module = inventory_options.createModule() }, .{ .name = "core", .module = core } },
    }) });
    b.step("test-xpu-contract-inventory-host", "The XPU contract image inventory matches its generation, prebuilt copy and embedding").dependOn(&b.addRunArtifact(inventory_test).step);
    const vrun = b.addExecutable(.{ .name = "tf-xpu-vision-run", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/vision_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "xpu", .module = xpu },
            .{ .name = "xpu_contract_images", .module = images },
            .{ .name = "inkling2_vision_run", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/xpu_vision_run_root.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} }) },
        },
    }) });
    b.step("tf-xpu-vision-run", "Build the image tower runner: Inkling 2's tower on a card against the HF rows").dependOn(&b.addInstallArtifact(vrun, .{}).step);
    b.step("tf-xpu-contract-run", "Build the XPU kernel-contract runner: gates 1 to 4 and gate 5 live on a card").dependOn(&b.addInstallArtifact(exe, .{}).step);
    const run = b.addRunArtifact(exe);
    b.step("xpu-contract-run", "Run the XPU kernel contract on this card (tf-xpu-contract-run [--device N])").dependOn(&run.step);
}

pub fn tfq6Image(b: *std.Build, ocloc: []const u8, device: []const u8) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    run.addFileArg(b.path("zig/kernels/xpu/tfq6.cl"));
    run.addArgs(&.{ "-device", device, "-options", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt", "-output_no_suffix", "-output", "tfq6", "-out_dir" });
    return run.addOutputDirectoryArg("ocloc-tfq6").path(b, "tfq6.bin");
}

pub fn flashnextFp8(b: *std.Build, ocloc: []const u8, device: []const u8) std.Build.LazyPath {
    return qwen4Image(b, ocloc, device, false);
}

pub fn qwen4Image(b: *std.Build, ocloc: []const u8, device: []const u8, ultra: bool) std.Build.LazyPath {
    const dir = "zig/kernels/xpu/flashnext";
    const image = if (ultra) "flashnext_ultra" else "flashnext_fp8";
    const extra = if (ultra) "-DFN_QWEN4_TFQ_ULTRA -cl-fp32-correctly-rounded-divide-sqrt " else "";
    const opts = b.fmt("-cl-std=CL3.0 -cl-intel-128-GRF-per-thread -DFN_QWEN4_FP8 {s}-I {s}", .{ extra, dir });
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    run.addFileArg(b.path(dir ++ "/flashnext.cl"));
    run.addArgs(&.{ "-device", device, "-options", opts, "-output_no_suffix", "-output", image, "-out_dir" });
    run.setCwd(b.path("."));
    for ([_][]const u8{ "fn_dpas.cl", "fn_mixers.cl", "fn_qsa.cl", "fn_moe_head.cl" }) |part| {
        run.addFileInput(b.path(b.fmt("{s}/{s}", .{ dir, part })));
    }
    return run.addOutputDirectoryArg(b.fmt("ocloc-{s}", .{image})).path(b, b.fmt("{s}.bin", .{image}));
}

pub fn flashnextGdnExact35(b: *std.Build, ocloc: []const u8, device: []const u8) std.Build.LazyPath {
    const dir = "zig/kernels/xpu/flashnext";
    const opts = "-cl-std=CL3.0 -cl-intel-128-GRF-per-thread -DFN_SHAPE_35";
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    run.addFileArg(b.path(dir ++ "/fn_gdn_exact.cl"));
    run.addArgs(&.{ "-device", device, "-options", opts, "-output_no_suffix", "-output", "flashnext35_gdnexact", "-out_dir" });
    run.setCwd(b.path("."));
    return run.addOutputDirectoryArg("ocloc-flashnext35_gdnexact").path(b, "flashnext35_gdnexact.bin");
}

pub fn flashnextCtrlFast35(b: *std.Build, ocloc: []const u8, device: []const u8) std.Build.LazyPath {
    const dir = "zig/kernels/xpu/flashnext";
    const opts = "-cl-std=CL3.0 -cl-intel-128-GRF-per-thread -DFN_SHAPE_35";
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    run.addFileArg(b.path(dir ++ "/fn_ctrl_fast.cl"));
    run.addArgs(&.{ "-device", device, "-options", opts, "-output_no_suffix", "-output", "flashnext35_ctrlfast", "-out_dir" });
    run.setCwd(b.path("."));
    return run.addOutputDirectoryArg("ocloc-flashnext35_ctrlfast").path(b, "flashnext35_ctrlfast.bin");
}

const Source = struct { name: []const u8, path: []const u8, inputs: []const []const u8 = &.{}, options: []const u8 = "", grf128: bool = false };

/// OpenCL's correctly rounded fp32 `/` and sqrt, for the Inkling 2 images: a quotient's host model is plain IEEE f32.
const cr = " -cl-fp32-correctly-rounded-divide-sqrt";

const ink2 = "zig/kernels/xpu/inkling2/";
const contract_images = [_]Source{
    .{ .name = "decode", .path = "zig/kernels/xpu/qwen27/decode.cl", .inputs = &.{"zig/kernels/xpu/qwen27/decode_prefix.cl"} },
    .{ .name = "drafter128", .path = "zig/kernels/xpu/qwen27/drafter.cl", .grf128 = true },
    .{ .name = "contract_attn_upstream", .path = "zig/kernels/xpu/contract_attn_upstream.cl" },
    .{ .name = "contract_merge_upstream", .path = "zig/kernels/xpu/contract_merge_upstream.cl" },
    .{ .name = "contract_gate_controls", .path = "zig/kernels/xpu/contract_gate_controls.cl" },
    .{ .name = "inkling2_attention", .path = ink2 ++ "attention.cl", .inputs = &.{ ink2 ++ "attention_common.h", ink2 ++ "attention_body.h", ink2 ++ "attention_fold.h" }, .options = cr },
    .{ .name = "inkling2_attention_tiny_sliding", .path = ink2 ++ "attention.cl", .inputs = &.{ ink2 ++ "attention_common.h", ink2 ++ "attention_body.h", ink2 ++ "attention_fold.h" }, .options = cr ++ " -DHEADS=4 -DKVH=2 -DEXTENT=128" },
    .{ .name = "inkling2_attention_tiny_global", .path = ink2 ++ "attention.cl", .inputs = &.{ ink2 ++ "attention_common.h", ink2 ++ "attention_body.h", ink2 ++ "attention_fold.h" }, .options = cr ++ " -DHEADS=4 -DKVH=2 -DEXTENT=256" },
    .{ .name = "contract_inkling2_upstream", .path = "zig/kernels/xpu/contract_inkling2_upstream.cl", .inputs = &.{"zig/kernels/xpu/contract_inkling2_upstream_body.cl"}, .options = cr },
    .{ .name = "contract_inkling2_upstream_tiny_sliding", .path = "zig/kernels/xpu/contract_inkling2_upstream.cl", .inputs = &.{"zig/kernels/xpu/contract_inkling2_upstream_body.cl"}, .options = cr ++ " -DHEADS=4 -DKVH=2 -DEXTENT=128" },
    .{ .name = "contract_inkling2_upstream_tiny_global", .path = "zig/kernels/xpu/contract_inkling2_upstream.cl", .inputs = &.{"zig/kernels/xpu/contract_inkling2_upstream_body.cl"}, .options = cr ++ " -DHEADS=4 -DKVH=2 -DEXTENT=256" },
    .{ .name = "inkling2_glue", .path = ink2 ++ "glue.cl", .inputs = &.{ ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr },
    .{ .name = "inkling2_glue_tiny", .path = ink2 ++ "glue.cl", .inputs = &.{ ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr ++ " -DHIDDEN=256 -DKV_WIDTH=256" },
    .{ .name = "contract_inkling2_glue_upstream", .path = "zig/kernels/xpu/contract_inkling2_glue_upstream.cl", .options = cr },
    .{ .name = "contract_inkling2_glue_c_sum", .path = "zig/kernels/xpu/contract_inkling2_glue_controls.cl", .inputs = &.{ ink2 ++ "glue.cl", ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr ++ " -DFAULT_SUM" },
    .{ .name = "contract_inkling2_glue_c_round", .path = "zig/kernels/xpu/contract_inkling2_glue_controls.cl", .inputs = &.{ ink2 ++ "glue.cl", ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr ++ " -DFAULT_ROUND" },
    .{ .name = "contract_inkling2_glue_c_recip", .path = "zig/kernels/xpu/contract_inkling2_glue_controls.cl", .inputs = &.{ ink2 ++ "glue.cl", ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr ++ " -DFAULT_RECIP" },
    .{ .name = "contract_inkling2_glue_c_tie", .path = "zig/kernels/xpu/contract_inkling2_glue_controls.cl", .inputs = &.{ ink2 ++ "glue.cl", ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr ++ " -DFAULT_TIE" },
    .{ .name = "contract_inkling2_glue_c_slice", .path = "zig/kernels/xpu/contract_inkling2_glue_controls.cl", .inputs = &.{ ink2 ++ "glue.cl", ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr ++ " -DFAULT_SLICE" },
    .{ .name = "contract_inkling2_glue_c_fold", .path = "zig/kernels/xpu/contract_inkling2_glue_controls.cl", .inputs = &.{ ink2 ++ "glue.cl", ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr ++ " -DFAULT_FOLD" },
    .{ .name = "contract_inkling2_glue_c_math", .path = "zig/kernels/xpu/contract_inkling2_glue_controls.cl", .inputs = &.{ ink2 ++ "glue.cl", ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr ++ " -DFAULT_MATH" },
    .{ .name = "inkling2_loop", .path = ink2 ++ "loop.cl", .options = cr },
    .{ .name = "contract_inkling2_loop_upstream", .path = "zig/kernels/xpu/contract_inkling2_loop_upstream.cl", .options = cr },
    .{ .name = "contract_probe_loop", .path = "zig/kernels/xpu/contract_probe_loop.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr },
    .{ .name = "contract_inkling2_loop_c_sum", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_SUM" },
    .{ .name = "contract_inkling2_loop_c_part", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_PART" },
    .{ .name = "contract_inkling2_loop_c_block", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_BLOCK" },
    .{ .name = "contract_inkling2_loop_c_round", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_ROUND" },
    .{ .name = "contract_inkling2_loop_c_recip", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_RECIP" },
    .{ .name = "contract_inkling2_loop_c_score", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_SCORE" },
    .{ .name = "contract_inkling2_loop_c_state", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_STATE" },
    .{ .name = "contract_inkling2_loop_c_term", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_TERM" },
    .{ .name = "contract_inkling2_loop_c_math", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_MATH" },
    .{ .name = "contract_inkling2_loop_c_cr0", .path = "zig/kernels/xpu/contract_inkling2_loop_controls.cl", .inputs = &.{ink2 ++ "loop.cl"}, .options = cr ++ " -DFAULT_CR0" },
    .{ .name = "inkling2_dspark", .path = ink2 ++ "dspark.cl", .options = cr },
    .{ .name = "contract_inkling2_dspark_upstream", .path = "zig/kernels/xpu/contract_inkling2_dspark_upstream.cl", .options = cr },
    .{ .name = "contract_probe_dspark", .path = "zig/kernels/xpu/contract_probe_dspark.cl", .inputs = &.{ink2 ++ "dspark.cl"}, .options = cr },
    .{ .name = "contract_inkling2_dspark_c_sum", .path = "zig/kernels/xpu/contract_inkling2_dspark_controls.cl", .inputs = &.{ink2 ++ "dspark.cl"}, .options = cr ++ " -DFAULT_SUM" },
    .{ .name = "contract_inkling2_dspark_c_add", .path = "zig/kernels/xpu/contract_inkling2_dspark_controls.cl", .inputs = &.{ink2 ++ "dspark.cl"}, .options = cr ++ " -DFAULT_ADD" },
    .{ .name = "contract_inkling2_dspark_c_silu", .path = "zig/kernels/xpu/contract_inkling2_dspark_controls.cl", .inputs = &.{ink2 ++ "dspark.cl"}, .options = cr ++ " -DFAULT_SILU" },
    .{ .name = "contract_inkling2_dspark_c_gate", .path = "zig/kernels/xpu/contract_inkling2_dspark_controls.cl", .inputs = &.{ink2 ++ "dspark.cl"}, .options = cr ++ " -DFAULT_GATE" },
    .{ .name = "contract_inkling2_dspark_c_tie", .path = "zig/kernels/xpu/contract_inkling2_dspark_controls.cl", .inputs = &.{ink2 ++ "dspark.cl"}, .options = cr ++ " -DFAULT_TIE" },
    .{ .name = "contract_inkling2_dspark_c_merge", .path = "zig/kernels/xpu/contract_inkling2_dspark_controls.cl", .inputs = &.{ink2 ++ "dspark.cl"}, .options = cr ++ " -DFAULT_MERGE" },
    .{ .name = "contract_inkling2_dspark_c_math", .path = "zig/kernels/xpu/contract_inkling2_dspark_controls.cl", .inputs = &.{ink2 ++ "dspark.cl"}, .options = cr ++ " -DFAULT_MATH" },
    .{ .name = "contract_inkling2_controls", .path = "zig/kernels/xpu/contract_inkling2_controls.cl", .inputs = &.{ ink2 ++ "attention_common.h", ink2 ++ "attention_body.h", ink2 ++ "attention_fold.h" }, .options = cr },
    .{ .name = "contract_inkling2_controls_tiny_global", .path = "zig/kernels/xpu/contract_inkling2_controls.cl", .inputs = &.{ ink2 ++ "attention_common.h", ink2 ++ "attention_body.h", ink2 ++ "attention_fold.h" }, .options = cr ++ " -DHEADS=4 -DKVH=2 -DEXTENT=256" },
    .{ .name = "contract_probe", .path = "zig/kernels/xpu/contract_probe.cl", .inputs = &.{ ink2 ++ "attention.cl", ink2 ++ "attention_common.h", ink2 ++ "attention_body.h", ink2 ++ "attention_fold.h" }, .options = cr },
    .{ .name = "contract_probe_glue", .path = "zig/kernels/xpu/contract_probe_glue.cl", .inputs = &.{ ink2 ++ "glue.cl", ink2 ++ "glue_common.h", ink2 ++ "glue_mix.h", ink2 ++ "glue_conv.h", ink2 ++ "glue_pick.h", ink2 ++ "glue_dense.h", ink2 ++ "glue_proj.h" }, .options = cr },
    .{ .name = "inkling2_vision", .path = ink2 ++ "vision.cl", .inputs = &.{ ink2 ++ "vision.cl", ink2 ++ "vision_common.h", ink2 ++ "vision_gemm.h", ink2 ++ "vision_glue.h", ink2 ++ "vision_att.h" }, .options = cr },
    .{ .name = "contract_inkling2_vision_c_kblock", .path = "zig/kernels/xpu/contract_inkling2_vision_controls.cl", .inputs = &.{ ink2 ++ "vision.cl", ink2 ++ "vision_common.h", ink2 ++ "vision_gemm.h", ink2 ++ "vision_glue.h", ink2 ++ "vision_att.h" }, .options = cr ++ " -DFAULT_KBLOCK" },
    .{ .name = "contract_inkling2_vision_c_round", .path = "zig/kernels/xpu/contract_inkling2_vision_controls.cl", .inputs = &.{ ink2 ++ "vision.cl", ink2 ++ "vision_common.h", ink2 ++ "vision_gemm.h", ink2 ++ "vision_glue.h", ink2 ++ "vision_att.h" }, .options = cr ++ " -DFAULT_ROUND" },
    .{ .name = "contract_inkling2_vision_c_sum", .path = "zig/kernels/xpu/contract_inkling2_vision_controls.cl", .inputs = &.{ ink2 ++ "vision.cl", ink2 ++ "vision_common.h", ink2 ++ "vision_gemm.h", ink2 ++ "vision_glue.h", ink2 ++ "vision_att.h" }, .options = cr ++ " -DFAULT_SUM" },
    .{ .name = "contract_inkling2_vision_c_score", .path = "zig/kernels/xpu/contract_inkling2_vision_controls.cl", .inputs = &.{ ink2 ++ "vision.cl", ink2 ++ "vision_common.h", ink2 ++ "vision_gemm.h", ink2 ++ "vision_glue.h", ink2 ++ "vision_att.h" }, .options = cr ++ " -DFAULT_SCORE" },
    .{ .name = "contract_inkling2_vision_c_sign", .path = "zig/kernels/xpu/contract_inkling2_vision_controls.cl", .inputs = &.{ ink2 ++ "vision.cl", ink2 ++ "vision_common.h", ink2 ++ "vision_gemm.h", ink2 ++ "vision_glue.h", ink2 ++ "vision_att.h" }, .options = cr ++ " -DFAULT_SIGN" },
    .{ .name = "contract_inkling2_vision_c_merge", .path = "zig/kernels/xpu/contract_inkling2_vision_controls.cl", .inputs = &.{ ink2 ++ "vision.cl", ink2 ++ "vision_common.h", ink2 ++ "vision_gemm.h", ink2 ++ "vision_glue.h", ink2 ++ "vision_att.h" }, .options = cr ++ " -DFAULT_MERGE" },
    .{ .name = "contract_inkling2_vision_c_pos", .path = "zig/kernels/xpu/contract_inkling2_vision_controls.cl", .inputs = &.{ ink2 ++ "vision.cl", ink2 ++ "vision_common.h", ink2 ++ "vision_gemm.h", ink2 ++ "vision_glue.h", ink2 ++ "vision_att.h" }, .options = cr ++ " -DFAULT_POS" },
    .{ .name = "contract_probe_vision", .path = "zig/kernels/xpu/contract_probe_vision.cl", .inputs = &.{ ink2 ++ "vision.cl", ink2 ++ "vision_common.h", ink2 ++ "vision_gemm.h", ink2 ++ "vision_glue.h", ink2 ++ "vision_att.h" }, .options = cr },
    .{ .name = "contract_inkling2_prep_rsqrt", .path = "zig/kernels/xpu/contract_inkling2_prep_controls.cl", .inputs = &.{ ink2 ++ "attention.cl", ink2 ++ "attention_common.h", ink2 ++ "attention_body.h", ink2 ++ "attention_fold.h" }, .options = cr ++ " -DFAULT_RSQRT" },
    .{ .name = "contract_inkling2_prep_sqrt", .path = "zig/kernels/xpu/contract_inkling2_prep_controls.cl", .inputs = &.{ ink2 ++ "attention.cl", ink2 ++ "attention_common.h", ink2 ++ "attention_body.h", ink2 ++ "attention_fold.h" }, .options = cr ++ " -DFAULT_SQRT" },
    .{ .name = "inkling2_experts", .path = ink2 ++ "experts.cl", .inputs = &.{ink2 ++ "experts_common.h"}, .grf128 = true },
    .{ .name = "contract_inkling2_experts_upstream", .path = "zig/kernels/xpu/contract_inkling2_experts_upstream.cl", .grf128 = true },
    .{ .name = "contract_inkling2_experts_controls", .path = "zig/kernels/xpu/contract_inkling2_experts_controls.cl", .inputs = &.{ ink2 ++ "experts.cl", ink2 ++ "experts_common.h" }, .grf128 = true },
    .{ .name = "contract_inkling2_experts_probe", .path = "zig/kernels/xpu/contract_inkling2_experts_probe.cl", .inputs = &.{ink2 ++ "experts_common.h"}, .grf128 = true },
    .{ .name = "contract_inkling2_experts_act_round", .path = ink2 ++ "experts.cl", .inputs = &.{ink2 ++ "experts_common.h"}, .options = " -DACT_FAULT=1", .grf128 = true },
    .{ .name = "contract_inkling2_experts_scatter", .path = ink2 ++ "experts.cl", .inputs = &.{ink2 ++ "experts_common.h"}, .options = " -DSCATTER_FAULT=1", .grf128 = true },
    .{ .name = "contract_inkling2_experts_act_mid", .path = ink2 ++ "experts.cl", .inputs = &.{ink2 ++ "experts_common.h"}, .options = " -DACT_FAULT=3", .grf128 = true },
    .{ .name = "contract_inkling2_experts_act_trunc", .path = ink2 ++ "experts.cl", .inputs = &.{ink2 ++ "experts_common.h"}, .options = " -DACT_FAULT=2", .grf128 = true },
    .{ .name = "contract_inkling2_experts_combine", .path = ink2 ++ "experts.cl", .inputs = &.{ink2 ++ "experts_common.h"}, .options = " -DCOMBINE_FAULT=1", .grf128 = true },
};

/// Inkling 2 prompt projections, nGEN (ink_proj_ngen.cpp): baseline and three planted faults.
const proj_p_images = [_][2][]const u8{
    .{ "inkling2_proj_p", "0" },
    .{ "contract_inkling2_proj_p_slices", "1" },
    .{ "contract_inkling2_proj_p_trunc", "2" },
    .{ "contract_inkling2_proj_p_denorm", "3" },
};

/// Built for the host and run at build time; `sub` is the audit device folder, empty for runner.
fn projNgen(b: *std.Build, files: *std.Build.Step.WriteFile, ngen_include: []const u8, sub: []const u8, serving_only: bool) void {
    const gen = b.addSystemCommand(&.{ "c++", "-std=c++17", "-O1", "-fno-operator-names", b.fmt("-I{s}", .{ngen_include}), "-o" });
    const gen_bin = gen.addOutputFileArg("ink_proj_ngen");
    gen.addFileArg(b.path("zig/tools/xpu/ink_proj_ngen.cpp"));
    gen.addFileInput(b.path("zig/tools/xpu/ink_proj_prompt.hpp"));
    for (proj_p_images) |z| {
        if (serving_only and !std.mem.eql(u8, z[1], "0")) continue; // the baseline only
        const run = std.Build.Step.Run.create(b, b.fmt("nGEN {s}", .{z[0]}));
        run.addFileArg(gen_bin);
        const out = run.addOutputFileArg(b.fmt("{s}.bin", .{z[0]}));
        run.addArg(z[1]);
        _ = files.addCopyFile(out, if (sub.len > 0) b.fmt("{s}/{s}.bin", .{ sub, z[0] }) else b.fmt("{s}.bin", .{z[0]}));
    }
}

fn object(b: *std.Build, ocloc: []const u8, device: []const u8, src: Source) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ ocloc, "compile", "-q", "-file" });
    run.addFileArg(b.path(src.path));
    const opts = if (src.grf128) "-cl-std=CL3.0 -cl-intel-128-GRF-per-thread -I zig/kernels/xpu/qwen27 -I zig/kernels/xpu/inkling2 -I zig/kernels/xpu" else "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -I zig/kernels/xpu/qwen27 -I zig/kernels/xpu/inkling2 -I zig/kernels/xpu";
    run.addArgs(&.{ "-device", device, "-options", b.fmt("{s}{s}", .{ opts, src.options }), "-output_no_suffix", "-output", src.name, "-out_dir" });
    run.setCwd(b.path("."));
    run.addFileInput(b.path("zig/kernels/xpu/qwen27/shape.h"));
    for (src.inputs) |input| run.addFileInput(b.path(input));
    const dir = run.addOutputDirectoryArg(b.fmt("ocloc-contract-{s}", .{src.name}));
    return dir.path(b, b.fmt("{s}.bin", .{src.name}));
}

/// Inkling 2 prompt expert GEMMs, nGEN (ink2_exp_prompt_ngen.cpp), one zebin per kernel/geometry.
const ExpImage = struct { name: []const u8, part: []const u8, tile: []const u8, nin: u32, nout: u32, ctl: u32, mx: bool };

/// The contract geometries: hidden and expert width of Mini, and a small one on the same tiles.
const exp_geometries = [_]struct { []const u8, u32, u32 }{ .{ "mini", 2304, 1152 }, .{ "tiny", 512, 256 }, .{ "ckpt", 256, 256 } };

/// A kernel: short name, part, tile kind, MXFP8; then the planted builds on the small geometry.
const exp_kernels = [_]struct { []const u8, []const u8, []const u8, bool }{
    .{ "gu_p", "gate_up", "64", false },     .{ "dn_p", "down", "64", false },
    .{ "gu_s", "gate_up", "shared", false }, .{ "dn_s", "down", "shared", false },
    .{ "gu_m", "gate_up", "shared", true },  .{ "dn_m", "down", "shared", true },
};
const exp_planted = [_]struct { []const u8, u32 }{ .{ "gu_p", 1 }, .{ "gu_p", 2 }, .{ "gu_p", 3 }, .{ "gu_s", 1 }, .{ "gu_s", 2 }, .{ "dn_p", 2 }, .{ "gu_m", 1 }, .{ "dn_m", 1 } };

fn expImages(b: *std.Build, serving_only: bool) []const ExpImage {
    var list: std.ArrayList(ExpImage) = .empty;
    for (exp_geometries) |g| for (exp_kernels) |k| {
        // tiny is the contract's own geometry; the checkpoints use mini and ckpt
        if (serving_only and std.mem.eql(u8, g[0], "tiny")) continue;
        const gu = std.mem.eql(u8, k[1], "gate_up");
        list.append(b.allocator, .{ .name = b.fmt("inkling2_exp_p_{s}_{s}", .{ g[0], k[0] }), .part = k[1], .tile = k[2], .nin = if (gu) g[1] else g[2], .nout = if (gu) 2 * g[2] else g[1], .ctl = 0, .mx = k[3] }) catch @panic("OOM");
    };
    const tiny = exp_geometries[1];
    if (!serving_only) for (exp_planted) |pl| for (exp_kernels) |k| if (std.mem.eql(u8, k[0], pl[0])) {
        const gu = std.mem.eql(u8, k[1], "gate_up");
        list.append(b.allocator, .{ .name = b.fmt("contract_inkling2_exp_p_tiny_{s}_c{d}", .{ k[0], pl[1] }), .part = k[1], .tile = k[2], .nin = if (gu) tiny[1] else tiny[2], .nout = if (gu) 2 * tiny[2] else tiny[1], .ctl = pl[1], .mx = k[3] }) catch @panic("OOM");
    };
    return list.items;
}

/// Built for the host and run at build time; `sub` is the audit device folder, empty for runner.
fn expNgen(b: *std.Build, files: *std.Build.Step.WriteFile, ngen_include: []const u8, sub: []const u8, serving_only: bool) void {
    const gen = b.addSystemCommand(&.{ "c++", "-std=c++17", "-O1", "-fno-operator-names", b.fmt("-I{s}", .{ngen_include}), "-o" });
    const gen_bin = gen.addOutputFileArg("ink2_exp_prompt_ngen");
    gen.addFileArg(b.path("zig/tools/xpu/ink2_exp_prompt_ngen.cpp"));
    for ([_][]const u8{ "ink2_exp_prompt.hpp", "ink2_exp_prompt_main.hpp" }) |h| gen.addFileInput(b.path(b.fmt("zig/tools/xpu/{s}", .{h})));
    for (expImages(b, serving_only)) |z| {
        const run = std.Build.Step.Run.create(b, b.fmt("nGEN {s}", .{z.name}));
        run.addFileArg(gen_bin);
        run.addArgs(&.{ z.part, z.tile });
        const out = run.addOutputFileArg(b.fmt("{s}.bin", .{z.name}));
        run.addArgs(&.{ b.fmt("{d}", .{z.nin}), b.fmt("{d}", .{z.nout}), b.fmt("{d}", .{z.ctl}) });
        if (z.mx) run.addArg("mx");
        _ = files.addCopyFile(out, if (sub.len > 0) b.fmt("{s}/{s}.bin", .{ sub, z.name }) else b.fmt("{s}.bin", .{z.name}));
    }
}

/// The nGEN image names the runner's module embeds: the prompt projections, then the experts.
fn ngenNames(b: *std.Build) []const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    for (proj_p_images) |z| list.append(b.allocator, z[0]) catch @panic("OOM");
    for (expImages(b, false)) |z| list.append(b.allocator, z.name) catch @panic("OOM");
    return list.items;
}

/// The runner's images module, the nGEN images' part: ngen_names and ngen_blobs, one entry an image.
fn expImagesSource(b: *std.Build, serving_only: bool) []const u8 {
    var text: std.ArrayList(u8) = .empty;
    const imgs = expImages(b, serving_only);
    for (imgs, 0..) |z, i| text.appendSlice(b.allocator, b.fmt("pub const ngen_{d} align(8) = @embedFile(\"{s}.bin\").*;\n", .{ i, z.name })) catch @panic("OOM");
    text.appendSlice(b.allocator, "pub const ngen_names = [_][]const u8{") catch @panic("OOM");
    for (imgs) |z| text.appendSlice(b.allocator, b.fmt("\"{s}\", ", .{z.name})) catch @panic("OOM");
    text.appendSlice(b.allocator, "};\npub const ngen_blobs = [_][]const u8{") catch @panic("OOM");
    for (imgs, 0..) |_, i| text.appendSlice(b.allocator, b.fmt("&ngen_{d}, ", .{i})) catch @panic("OOM");
    text.appendSlice(b.allocator, "};\n") catch @panic("OOM");
    return text.items;
}

/// The engine's serving images, no controls or baselines: a source name, then the name the module exports.
const serving_images = [_][2][]const u8{
    .{ "inkling2_attention", "inkling2" },
    .{ "inkling2_attention_tiny_sliding", "inkling2_attention_tiny_sliding" },
    .{ "inkling2_attention_tiny_global", "inkling2_attention_tiny_global" },
    .{ "inkling2_glue", "inkling2_glue" },
    .{ "inkling2_glue_tiny", "inkling2_glue_tiny" },
    .{ "inkling2_loop", "inkling2_loop" },
    .{ "inkling2_experts", "experts" },
    .{ "inkling2_vision", "inkling2_vision" },
    .{ "inkling2_dspark", "inkling2_dspark" },
};

/// The serving images as a module (`xpu_inkling2_images`), for the plain native build and the contract build.
pub fn serving(b: *std.Build, ocloc: []const u8, device: []const u8, ngen_include: []const u8) *std.Build.Module {
    const files = b.addWriteFiles();
    var text: std.ArrayList(u8) = .empty;
    for (serving_images) |pair| {
        for (contract_images) |src| if (std.mem.eql(u8, src.name, pair[0])) {
            _ = files.addCopyFile(object(b, ocloc, device, src), b.fmt("{s}.bin", .{src.name}));
        };
        text.appendSlice(b.allocator, b.fmt("pub const {s} align(8) = @embedFile(\"{s}.bin\").*;\n", .{ pair[1], pair[0] })) catch @panic("OOM");
    }
    text.appendSlice(b.allocator, "pub const inkling2_proj_p align(8) = @embedFile(\"inkling2_proj_p.bin\").*;\n") catch @panic("OOM");
    projNgen(b, files, ngen_include, "", true);
    expNgen(b, files, ngen_include, "", true);
    text.appendSlice(b.allocator, expImagesSource(b, true)) catch @panic("OOM");
    return b.createModule(.{ .root_source_file = files.add("xpu_inkling2_images.zig", text.items) });
}

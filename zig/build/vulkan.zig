//! Vulkan, built only with -Dvulkan=true: host tests in `test`, named GPU steps; options on every target (#1165).

const std = @import("std");
const vulkan_stages = @import("vulkan_stages.zig");

/// Vulkan's options as given, declared whether or not -Dvulkan=true builds anything with them.
pub const Options = struct { include: ?[]const u8, glslang: ?[]const u8, stage1_root: ?[]const u8, contract_root: ?[]const u8, qwen4_ultra_shaders: ?[]const u8 = null };

pub fn options(b: *std.Build) Options {
    return .{
        .include = b.option([]const u8, "vulkan-include", "Directory holding vulkan/vulkan_core.h and vk_video/ (default /usr/include)"),
        .glslang = b.option([]const u8, "glslang", "glslang for the Vulkan shaders (default: glslang on PATH)"),
        .stage1_root = b.option([]const u8, "stage1-test-root", "Root .zig of the stage 1 GPU probe (default zig/tests/vulkan/stage1_probe.zig)"),
        .qwen4_ultra_shaders = b.option([]const u8, "qwen4-ultra-shaders", "Directory of compiled Qwen4 Ultra Vulkan 1.2 SPIR-V images"),
        .contract_root = b.option([]const u8, "contract-root", "Root .zig of the Vulkan kernel-contract runner (default zig/tests/vulkan/contract_main.zig)"),
    };
}

/// Declared with or without -Dvulkan=true: the source-only host tests need no SDK, shader compiler or device.
pub fn sourceTests(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.Optimize, o: Options) void {
    @import("qwen4_android.zig").steps(b, optimize, o.qwen4_ultra_shaders);
    const loader = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/loader.zig"), .target = b.graph.host }) });
    const loader_step = b.step("test-vulkan-loader-host", "The Vulkan loader's file name on every target, without an SDK");
    loader_step.dependOn(&b.addRunArtifact(loader).step);
    all.dependOn(loader_step);
    const files = b.addWriteFiles();
    inline for (.{ "fast_norm", "fast_norm_gated" }) |name|
        _ = files.addCopyFile(b.path("zig/kernels/vulkan/" ++ name ++ ".comp"), name ++ ".comp");
    // The two production norm inits as text, so the site-wiring checks read the files that ship.
    inline for (.{ "norm_mlp", "gdn" }) |name|
        _ = files.addCopyFile(b.path("zig/src/vulkan/" ++ name ++ ".zig"), name ++ ".zig.txt");
    const sources = b.createModule(.{ .root_source_file = files.add("norm_sources.zig",
        \\pub const fast_norm = @embedFile("fast_norm.comp");
        \\pub const fast_norm_gated = @embedFile("fast_norm_gated.comp");
        \\pub const norm_mlp_zig = @embedFile("norm_mlp.zig.txt");
        \\pub const gdn_zig = @embedFile("gdn.zig.txt");
    ) });
    const root = b.createModule(.{ .root_source_file = b.path("zig/norm_pair_source_host.zig"), .target = b.graph.host, .imports = &.{.{ .name = "vulkan_comp_sources", .module = sources }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.has_side_effects = true;
    const step = b.step("test-vulkan-norm-order-host", "Ordered norm gather and shuffle-source regressions, without an SDK");
    step.dependOn(&run.step);
    all.dependOn(step);

    const fused_files = b.addWriteFiles();
    inline for (.{ "sdpa_online_decode", "fused_qknorm_rope", "fused_gate_up_swiglu_q4" }) |name|
        _ = fused_files.addCopyFile(b.path("zig/kernels/vulkan/" ++ name ++ ".comp"), name ++ ".comp");
    const fused_sources = b.createModule(.{ .root_source_file = fused_files.add("fused_sources.zig",
        \\pub const sdpa_online_decode = @embedFile("sdpa_online_decode.comp");
        \\pub const fused_qknorm_rope = @embedFile("fused_qknorm_rope.comp");
        \\pub const fused_gate_up_swiglu_q4 = @embedFile("fused_gate_up_swiglu_q4.comp");
        \\
    ) });
    const fused_root = b.createModule(.{
        .root_source_file = b.path("zig/src/vulkan/fused_kernels_host_test.zig"),
        .target = b.graph.host,
        .imports = &.{.{ .name = "vulkan_fused_sources", .module = fused_sources }},
    });
    const fused_run = b.addRunArtifact(b.addTest(.{ .root_module = fused_root }));
    const fused_step = b.step(
        "test-vulkan-fused-host",
        "Fused Vulkan shader FP64/FP32 host oracles, ABI checks, vkprobe, and session flag cache",
    );
    fused_step.dependOn(&fused_run.step);
    all.dependOn(fused_step);
}

/// vulkan-host-test (part of `test`), vulkan-gpu-build and vulkan-gpu-test, vulkan-probe-build and vulkan-probe.
pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.Optimize, test_step: *std.Build.Step, o: Options) void {
    var ctx = vulkan_stages.Context{
        .b = b,
        .target = target,
        .optimize = optimize,
        .o = o,
        .glslang = o.glslang orelse "glslang",
        .kernel_dir = b.path("zig/kernels/vulkan"),
        .vulkan = module(b, target, optimize, o),
    };
    vulkan_stages.hostAdmission(&ctx);
    test_step.dependOn(ctx.host);
    if (o.qwen4_ultra_shaders) |path| qwen4Standalone(b, target, optimize, ctx.vulkan, path);
    const tfq6_host = b.addTest(.{ .root_module = module(b, b.graph.host, .debug, o) });
    b.step("vulkan-tfq6-host-test", "Compile and test native Vulkan operator ABIs without shader or GPU dependencies").dependOn(&b.addRunArtifact(tfq6_host).step);
    const tfq6_probe = b.addExecutable(.{ .name = "tf-vulkan-tfq6-probe", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/vulkan/tfq6_a8_probe.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "vulkan", .module = ctx.vulkan },
            .{ .name = "tfq6_format", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/tfq6_format.zig"), .target = target, .optimize = optimize }) },
        },
    }) });
    b.step("vulkan-tfq6-probe-build", "Build the model-free device probe for validated TFP6 SPIR-V assets").dependOn(&b.addInstallArtifact(tfq6_probe, .{}).step);
    const moe_probe = b.addExecutable(.{ .name = "tf-vulkan-moe-probe", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_vulkan_moe_probe.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "vulkan", .module = ctx.vulkan },
            .{ .name = "core", .module = coreModule(b, target, optimize) },
        },
    }) });
    b.step("vulkan-moe-probe-build", "Build the Qwen4 Ultra Vulkan MoE launch probe for issue 3622").dependOn(&b.addInstallArtifact(moe_probe, .{}).step);

    vulkan_stages.probeSteps(&ctx);
    vulkan_stages.stage1(&ctx);
    vulkan_stages.stage2(&ctx);
    vulkan_stages.stage3(&ctx);
    vulkan_stages.stage4(&ctx);
    vulkan_stages.stage5(&ctx);
    vulkan_stages.contracts(&ctx);
    const pair_calls = b.addObject(.{ .name = "vulkan-norm-pair-calls", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/vulkan/norm_pair_compile.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{.{ .name = "vulkan", .module = module(b, b.graph.host, .debug, o) }},
    }) });
    _ = pair_calls.getEmittedBin();
    ctx.host.dependOn(&pair_calls.step);
    b.step("vulkan-norm-pair-host-build", "Compile the actual six-path paired shader calls without execution").dependOn(&pair_calls.step);
    vulkan_stages.kernelContract(&ctx);
    // Family host admission: refAllDeclsRecursive over the family modules; house wires attach in build.zig.
    const model_host_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/vulkan_model_host_tests.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "vulkan", .module = module(b, b.graph.host, .debug, ctx.o) },
            .{ .name = "core", .module = coreModule(b, b.graph.host, .debug) },
            .{ .name = "hybrid_ngram", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = b.graph.host }) },
            .{ .name = "hybrid_graph", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = b.graph.host }) },
        },
    }) });
    ctx.host.dependOn(&b.addRunArtifact(model_host_tests).step);
    b.step("model-host-test", "Qwen3.5 Vulkan family weights/state host tests (TF_QWEN_DIR real-load test stays skipped without the env var)").dependOn(&b.addRunArtifact(model_host_tests).step);
}

const ShaderVariant = struct { name: []const u8, src: []const u8, defines: []const []const u8 };

/// The stage 1 closure's shader images: one variant per op path the host code names in ops.Shaders.
pub const shader_variants = [_]ShaderVariant{
    .{ .name = "qmm_bf16", .src = "zig/kernels/vulkan/qmm.comp", .defines = &.{"-DUSE_BF16"} },
    .{ .name = "qmm_q4_vec4", .src = "zig/kernels/vulkan/qmm_q4_vec4.comp", .defines = &.{} },
    .{ .name = "qmm_q4_tile", .src = "zig/kernels/vulkan/qmm_q4_tile.comp", .defines = &.{} },
    .{ .name = "qmm_q4_tile_rows", .src = "zig/kernels/vulkan/qmm_q4_tile_rows.comp", .defines = &.{} },
    .{ .name = "qmm_q4_tile_f32", .src = "zig/kernels/vulkan/qmm_q4_tile.comp", .defines = &.{"-DACT_F32"} },
    .{ .name = "dequant_bf16", .src = "zig/kernels/vulkan/dequant.comp", .defines = &.{"-DUSE_BF16"} },
    .{ .name = "gather_u32", .src = "zig/kernels/vulkan/gather_take.comp", .defines = &.{"-DUSE_U32"} },
    .{ .name = "gather_u16", .src = "zig/kernels/vulkan/gather_take.comp", .defines = &.{"-DUSE_U16"} },
    .{ .name = "cast_bf16_f32", .src = "zig/kernels/vulkan/cast.comp", .defines = &.{"-DSOURCE_BF16"} },
    .{ .name = "cast_f32_bf16", .src = "zig/kernels/vulkan/cast.comp", .defines = &.{"-DDEST_BF16"} },
    .{ .name = "copy_u32", .src = "zig/kernels/vulkan/copy_general.comp", .defines = &.{"-DUSE_U32"} },
    .{ .name = "copy_u16", .src = "zig/kernels/vulkan/copy_general.comp", .defines = &.{"-DUSE_U16"} },
    .{ .name = "copy_f32_bf16", .src = "zig/kernels/vulkan/copy_general.comp", .defines = &.{"-DUSE_F32_TO_BF16"} },
    .{ .name = "qmm_f32", .src = "zig/kernels/vulkan/qmm.comp", .defines = &.{ "-DUSE_BF16", "-DACT_F32" } },
};

pub const stage1_shaders_src =
    \\pub const qmm_bf16 align(4) = @embedFile("qmm_bf16.spv").*;
    \\pub const qmm_q4_vec4 align(4) = @embedFile("qmm_q4_vec4.spv").*;
    \\pub const qmm_q4_tile align(4) = @embedFile("qmm_q4_tile.spv").*;
    \\pub const qmm_q4_tile_rows align(4) = @embedFile("qmm_q4_tile_rows.spv").*;
    \\pub const qmm_q4_tile_f32 align(4) = @embedFile("qmm_q4_tile_f32.spv").*;
    \\pub const dequant_bf16 align(4) = @embedFile("dequant_bf16.spv").*;
    \\pub const gather_u32 align(4) = @embedFile("gather_u32.spv").*;
    \\pub const gather_u16 align(4) = @embedFile("gather_u16.spv").*;
    \\pub const cast_bf16_f32 align(4) = @embedFile("cast_bf16_f32.spv").*;
    \\pub const cast_f32_bf16 align(4) = @embedFile("cast_f32_bf16.spv").*;
    \\pub const copy_u32 align(4) = @embedFile("copy_u32.spv").*;
    \\pub const copy_u16 align(4) = @embedFile("copy_u16.spv").*;
    \\pub const copy_f32_bf16 align(4) = @embedFile("copy_f32_bf16.spv").*;
    \\pub const qmm_f32 align(4) = @embedFile("qmm_f32.spv").*;
;

/// Stage 2's images: norm/swiglu in the ORACLE_QWEN35 oracle form; add_preserve_bf16 is add plus DenormPreserve (f32).
pub const stage2_variants = [_]ShaderVariant{
    .{ .name = "norm_bf16", .src = "zig/kernels/vulkan/fast_norm.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35" } },
    .{ .name = "add_bf16", .src = "zig/kernels/vulkan/binary_vec.comp", .defines = &.{} },
    .{ .name = "add_preserve_bf16", .src = "zig/kernels/vulkan/binary_vec.comp", .defines = &.{"-DPRESERVE_F32"} },
    .{ .name = "add_fix_bf16", .src = "zig/kernels/vulkan/binary_vec.comp", .defines = &.{"-DBF16_ADD_FIX"} },
    .{ .name = "add_fix_preserve_bf16", .src = "zig/kernels/vulkan/binary_vec.comp", .defines = &.{ "-DPRESERVE_F32", "-DBF16_ADD_FIX" } },
    .{ .name = "swiglu_bf16", .src = "zig/kernels/vulkan/swiglu.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35" } },
    .{ .name = "norm_f32", .src = "zig/kernels/vulkan/fast_norm.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DACT_IN_F32", "-DACT_OUT_F32" } },
    .{ .name = "norm_f32_in", .src = "zig/kernels/vulkan/fast_norm.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DACT_IN_F32", "-DACT_OUT_BF16" } },
    .{ .name = "norm_bf16_in", .src = "zig/kernels/vulkan/fast_norm.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DACT_OUT_F32" } },
    .{ .name = "norm_bf16_sg", .src = "zig/kernels/vulkan/fast_norm.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DSUBGROUP_FOLD" } },
    .{ .name = "norm_f32_sg", .src = "zig/kernels/vulkan/fast_norm.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DACT_IN_F32", "-DACT_OUT_F32", "-DSUBGROUP_FOLD" } },
    .{ .name = "norm_f32_in_sg", .src = "zig/kernels/vulkan/fast_norm.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DACT_IN_F32", "-DACT_OUT_BF16", "-DSUBGROUP_FOLD" } },
    .{ .name = "norm_bf16_in_sg", .src = "zig/kernels/vulkan/fast_norm.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DACT_OUT_F32", "-DSUBGROUP_FOLD" } },
    .{ .name = "add_f32", .src = "zig/kernels/vulkan/binary_vec.comp", .defines = &.{"-DACT_F32"} },
    .{ .name = "add_wide_bf16", .src = "zig/kernels/vulkan/binary_vec.comp", .defines = &.{"-DADD_WIDE"} },
    .{ .name = "add_bf16_f32", .src = "zig/kernels/vulkan/binary_vec.comp", .defines = &.{"-DADD_WIDE_F32"} },
    .{ .name = "swiglu_f32", .src = "zig/kernels/vulkan/swiglu.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DACT_F32" } },
};

pub const stage2_shaders_src =
    \\pub const norm_bf16 align(4) = @embedFile("norm_bf16.spv").*;
    \\pub const add_bf16 align(4) = @embedFile("add_bf16.spv").*;
    \\pub const add_preserve_bf16 align(4) = @embedFile("add_preserve_bf16.spv").*;
    \\pub const add_fix_bf16 align(4) = @embedFile("add_fix_bf16.spv").*;
    \\pub const add_fix_preserve_bf16 align(4) = @embedFile("add_fix_preserve_bf16.spv").*;
    \\pub const swiglu_bf16 align(4) = @embedFile("swiglu_bf16.spv").*;
    \\pub const norm_f32 align(4) = @embedFile("norm_f32.spv").*;
    \\pub const norm_f32_in align(4) = @embedFile("norm_f32_in.spv").*;
    \\pub const norm_bf16_in align(4) = @embedFile("norm_bf16_in.spv").*;
    \\pub const norm_bf16_sg align(4) = @embedFile("norm_bf16_sg.spv").*;
    \\pub const norm_f32_sg align(4) = @embedFile("norm_f32_sg.spv").*;
    \\pub const norm_f32_in_sg align(4) = @embedFile("norm_f32_in_sg.spv").*;
    \\pub const norm_bf16_in_sg align(4) = @embedFile("norm_bf16_in_sg.spv").*;
    \\pub const add_f32 align(4) = @embedFile("add_f32.spv").*;
    \\pub const add_wide_bf16 align(4) = @embedFile("add_wide_bf16.spv").*;
    \\pub const add_bf16_f32 align(4) = @embedFile("add_bf16_f32.spv").*;
    \\pub const swiglu_f32 align(4) = @embedFile("swiglu_f32.spv").*;
;

/// Stage 3's images: the ORACLE_QWEN35 rope variant, the causal multi-row SDPA decode arm, the output gate.
pub const stage3_variants = [_]ShaderVariant{
    .{ .name = "rope_bf16", .src = "zig/kernels/vulkan/fast_rope.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35" } },
    .{ .name = "sdpa_rows_bf16", .src = "zig/kernels/vulkan/sdpa_decode_native.comp", .defines = &.{ "-DBF16_IO", "-DSDPA_DIM=256", "-DSDPA_ROWS" } },
    .{ .name = "sdpa_rows_bf16_long", .src = "zig/kernels/vulkan/sdpa_decode_native.comp", .defines = &.{ "-DBF16_IO", "-DSDPA_DIM=256", "-DSDPA_ROWS", "-DSTREAM_GLOBAL" } },
    .{ .name = "gate_bf16", .src = "zig/kernels/vulkan/attention_gate.comp", .defines = &.{} },
    .{ .name = "rope_f32", .src = "zig/kernels/vulkan/fast_rope.comp", .defines = &.{"-DORACLE_QWEN35"} },
    .{ .name = "rope_f32_kcache", .src = "zig/kernels/vulkan/fast_rope.comp", .defines = &.{ "-DORACLE_QWEN35", "-DACT_OUT_BF16" } },
    .{ .name = "sdpa_rows_f32q", .src = "zig/kernels/vulkan/sdpa_decode_native.comp", .defines = &.{ "-DBF16_IO", "-DF32_Q", "-DF32_OUT", "-DSDPA_DIM=256", "-DSDPA_ROWS" } },
    .{ .name = "sdpa_rows_f32q_long", .src = "zig/kernels/vulkan/sdpa_decode_native.comp", .defines = &.{ "-DBF16_IO", "-DF32_Q", "-DF32_OUT", "-DSDPA_DIM=256", "-DSDPA_ROWS", "-DSTREAM_GLOBAL" } },
    .{ .name = "gate_f32", .src = "zig/kernels/vulkan/attention_gate.comp", .defines = &.{"-DACT_F32"} },
    .{ .name = "sdpa_scores_tile_bf16", .src = "zig/kernels/vulkan/sdpa_scores_tile.comp", .defines = &.{} },
    .{ .name = "sdpa_scores_tile_f32q", .src = "zig/kernels/vulkan/sdpa_scores_tile.comp", .defines = &.{"-DF32_Q"} },
    .{ .name = "sdpa_softmax_rows", .src = "zig/kernels/vulkan/sdpa_softmax_rows.comp", .defines = &.{} },
    .{ .name = "sdpa_pv_tile_bf16", .src = "zig/kernels/vulkan/sdpa_pv_tile.comp", .defines = &.{} },
    .{ .name = "sdpa_pv_tile_f32", .src = "zig/kernels/vulkan/sdpa_pv_tile.comp", .defines = &.{"-DF32_OUT"} },
};

pub const stage3_shaders_src =
    \\pub const rope_bf16 align(4) = @embedFile("rope_bf16.spv").*;
    \\pub const sdpa_rows_bf16 align(4) = @embedFile("sdpa_rows_bf16.spv").*;
    \\pub const sdpa_rows_bf16_long align(4) = @embedFile("sdpa_rows_bf16_long.spv").*;
    \\pub const gate_bf16 align(4) = @embedFile("gate_bf16.spv").*;
    \\pub const rope_f32 align(4) = @embedFile("rope_f32.spv").*;
    \\pub const rope_f32_kcache align(4) = @embedFile("rope_f32_kcache.spv").*;
    \\pub const sdpa_rows_f32q align(4) = @embedFile("sdpa_rows_f32q.spv").*;
    \\pub const sdpa_rows_f32q_long align(4) = @embedFile("sdpa_rows_f32q_long.spv").*;
    \\pub const gate_f32 align(4) = @embedFile("gate_f32.spv").*;
    \\pub const sdpa_scores_tile_bf16 align(4) = @embedFile("sdpa_scores_tile_bf16.spv").*;
    \\pub const sdpa_scores_tile_f32q align(4) = @embedFile("sdpa_scores_tile_f32q.spv").*;
    \\pub const sdpa_softmax_rows align(4) = @embedFile("sdpa_softmax_rows.spv").*;
    \\pub const sdpa_pv_tile_bf16 align(4) = @embedFile("sdpa_pv_tile_bf16.spv").*;
    \\pub const sdpa_pv_tile_f32 align(4) = @embedFile("sdpa_pv_tile_f32.spv").*;
;

/// Stage 4's images: GDN conv, gate split, prefill scan, decode, RMSNorm epilogue and the bf16 copy, all -DUSE_BF16.
pub const stage4_variants = [_]ShaderVariant{
    .{ .name = "conv_dw1d_bf16", .src = "zig/kernels/vulkan/conv_dw1d.comp", .defines = &.{"-DUSE_BF16"} },
    .{ .name = "gdn_conv_decode_bf16", .src = "zig/kernels/vulkan/gdn_conv_decode.comp", .defines = &.{"-DUSE_BF16"} },
    .{ .name = "gdn_split_bf16", .src = "zig/kernels/vulkan/gdn_split.comp", .defines = &.{"-DUSE_BF16"} },
    .{ .name = "gdn_split_bf16_sg", .src = "zig/kernels/vulkan/gdn_split.comp", .defines = &.{ "-DUSE_BF16", "-DSUBGROUP_FOLD" } },
    .{ .name = "prefill_recur_bf16", .src = "zig/kernels/vulkan/gated_delta_prefill_oracle.comp", .defines = &.{"-DUSE_BF16"} },
    .{ .name = "gated_delta_decode_bf16", .src = "zig/kernels/vulkan/gated_delta_decode.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35" } },
    .{ .name = "fast_norm_gated_bf16", .src = "zig/kernels/vulkan/fast_norm_gated.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35" } },
    .{ .name = "conv_dw1d_f32", .src = "zig/kernels/vulkan/conv_dw1d.comp", .defines = &.{ "-DUSE_BF16", "-DACT_F32" } },
    .{ .name = "gdn_split_f32", .src = "zig/kernels/vulkan/gdn_split.comp", .defines = &.{"-DACT_F32"} },
    .{ .name = "gdn_split_f32_sg", .src = "zig/kernels/vulkan/gdn_split.comp", .defines = &.{ "-DACT_F32", "-DSUBGROUP_FOLD" } },
    .{ .name = "prefill_recur_f32", .src = "zig/kernels/vulkan/gated_delta_prefill_oracle.comp", .defines = &.{"-DACT_F32"} },
    .{ .name = "fast_norm_gated_f32", .src = "zig/kernels/vulkan/fast_norm_gated.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DACT_F32" } },
    .{ .name = "fast_norm_gated_bf16_sg", .src = "zig/kernels/vulkan/fast_norm_gated.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DSUBGROUP_FOLD" } },
    .{ .name = "fast_norm_gated_f32_sg", .src = "zig/kernels/vulkan/fast_norm_gated.comp", .defines = &.{ "-DUSE_BF16", "-DORACLE_QWEN35", "-DACT_F32", "-DSUBGROUP_FOLD" } },
    .{ .name = "gdn_cast_bf16_f32", .src = "zig/kernels/vulkan/cast.comp", .defines = &.{"-DSOURCE_BF16"} },
    .{ .name = "gdn_cast_f32_bf16", .src = "zig/kernels/vulkan/cast.comp", .defines = &.{"-DDEST_BF16"} },
    .{ .name = "gdn_copy_u32", .src = "zig/kernels/vulkan/copy_general.comp", .defines = &.{"-DUSE_U32"} },
    .{ .name = "copy_u16", .src = "zig/kernels/vulkan/copy_general.comp", .defines = &.{"-DUSE_U16"} },
};

pub const stage4_shaders_src =
    \\pub const conv_dw1d_bf16 align(4) = @embedFile("conv_dw1d_bf16.spv").*;
    \\pub const gdn_conv_decode_bf16 align(4) = @embedFile("gdn_conv_decode_bf16.spv").*;
    \\pub const gdn_split_bf16 align(4) = @embedFile("gdn_split_bf16.spv").*;
    \\pub const gdn_split_bf16_sg align(4) = @embedFile("gdn_split_bf16_sg.spv").*;
    \\pub const prefill_recur_bf16 align(4) = @embedFile("prefill_recur_bf16.spv").*;
    \\pub const gated_delta_decode_bf16 align(4) = @embedFile("gated_delta_decode_bf16.spv").*;
    \\pub const fast_norm_gated_bf16 align(4) = @embedFile("fast_norm_gated_bf16.spv").*;
    \\pub const conv_dw1d_f32 align(4) = @embedFile("conv_dw1d_f32.spv").*;
    \\pub const gdn_split_f32 align(4) = @embedFile("gdn_split_f32.spv").*;
    \\pub const gdn_split_f32_sg align(4) = @embedFile("gdn_split_f32_sg.spv").*;
    \\pub const prefill_recur_f32 align(4) = @embedFile("prefill_recur_f32.spv").*;
    \\pub const fast_norm_gated_f32 align(4) = @embedFile("fast_norm_gated_f32.spv").*;
    \\pub const fast_norm_gated_bf16_sg align(4) = @embedFile("fast_norm_gated_bf16_sg.spv").*;
    \\pub const fast_norm_gated_f32_sg align(4) = @embedFile("fast_norm_gated_f32_sg.spv").*;
    \\pub const gdn_cast_bf16_f32 align(4) = @embedFile("gdn_cast_bf16_f32.spv").*;
    \\pub const gdn_cast_f32_bf16 align(4) = @embedFile("gdn_cast_f32_bf16.spv").*;
    \\pub const gdn_copy_u32 align(4) = @embedFile("gdn_copy_u32.spv").*;
    \\pub const copy_u16 align(4) = @embedFile("copy_u16.spv").*;
;

/// Stage 5's images: the greedy gate's three passes; argreduce_chunk is -DUSE_BF16, combine folds uint keys.
pub const stage5_variants = [_]ShaderVariant{
    .{ .name = "finite_logits", .src = "zig/kernels/vulkan/finite_logits.comp", .defines = &.{} },
    .{ .name = "finite_logits_sg", .src = "zig/kernels/vulkan/finite_logits.comp", .defines = &.{"-DSUBGROUP_FOLD"} },
    .{ .name = "argreduce_chunk", .src = "zig/kernels/vulkan/argreduce_chunk.comp", .defines = &.{"-DUSE_BF16"} },
    .{ .name = "argreduce_chunk_sg", .src = "zig/kernels/vulkan/argreduce_chunk.comp", .defines = &.{ "-DUSE_BF16", "-DSUBGROUP_FOLD" } },
    .{ .name = "argreduce_combine", .src = "zig/kernels/vulkan/argreduce_combine.comp", .defines = &.{} },
    .{ .name = "argreduce_combine_sg", .src = "zig/kernels/vulkan/argreduce_combine.comp", .defines = &.{"-DSUBGROUP_FOLD"} },
};

/// Opt-in fused Vulkan compute shader variants (1-dispatch online SDPA, QK-Norm+RoPE, Gate+Up Q4 SwiGLU).
pub const fused_variants = [_]ShaderVariant{
    .{
        .name = "sdpa_online_decode_bf16",
        .src = "zig/kernels/vulkan/sdpa_online_decode.comp",
        .defines = &.{"-DSDPA_DIM=256"},
    },
    .{
        .name = "sdpa_online_decode_f32",
        .src = "zig/kernels/vulkan/sdpa_online_decode.comp",
        .defines = &.{ "-DF32_Q", "-DF32_OUT", "-DSDPA_DIM=256" },
    },
    .{
        .name = "fused_qknorm_rope_bf16",
        .src = "zig/kernels/vulkan/fused_qknorm_rope.comp",
        .defines = &.{"-DMID_ROUND_BF16"},
    },
    .{
        .name = "fused_qknorm_rope_f32",
        .src = "zig/kernels/vulkan/fused_qknorm_rope.comp",
        .defines = &.{ "-DACT_IN_F32", "-DACT_OUT_F32" },
    },
    .{
        .name = "fused_gate_up_swiglu_q4_bf16",
        .src = "zig/kernels/vulkan/fused_gate_up_swiglu_q4.comp",
        .defines = &.{"-DMID_ROUND_BF16"},
    },
    .{
        .name = "fused_gate_up_swiglu_q4_f32",
        .src = "zig/kernels/vulkan/fused_gate_up_swiglu_q4.comp",
        .defines = &.{"-DACT_F32"},
    },
};

pub const stage5_shaders_src =
    \\pub const finite_logits align(4) = @embedFile("finite_logits.spv").*;
    \\pub const finite_logits_sg align(4) = @embedFile("finite_logits_sg.spv").*;
    \\pub const argreduce_chunk align(4) = @embedFile("argreduce_chunk.spv").*;
    \\pub const argreduce_chunk_sg align(4) = @embedFile("argreduce_chunk_sg.spv").*;
    \\pub const argreduce_combine align(4) = @embedFile("argreduce_combine.spv").*;
    \\pub const argreduce_combine_sg align(4) = @embedFile("argreduce_combine_sg.spv").*;
;

/// The qwen3.5 Vulkan server's modules: the family root, the embedded SPIR-V bundle, the native_engines root.
pub fn serverModules(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.Optimize, o: Options, lanes: *std.Build.Module) struct { qwen35_vulkan: *std.Build.Module, qwen35_shaders: *std.Build.Module, native_engines: *std.Build.Module, engine_api: *std.Build.Module, core: *std.Build.Module } {
    const vulkan = module(b, target, optimize, o);
    const core = coreModule(b, target, optimize);
    const qwen35_vulkan = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/vulkan.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "vulkan", .module = vulkan },
        .{ .name = "lanes", .module = lanes },
        .{ .name = "core", .module = core },
    } });
    // one glslang invocation per image, all embedded under their bundle names
    const glslang = o.glslang orelse "glslang";
    const kernel_dir = b.path("zig/kernels/vulkan");
    const files = b.addWriteFiles();
    var src: std.ArrayListUnmanaged(u8) = .empty;
    for (server_shader_images) |img| {
        const cmd = b.addSystemCommand(&.{ glslang, "-V", "--target-env", "vulkan1.2", "-S", "comp", "-I." });
        cmd.setCwd(kernel_dir);
        for (img.defines) |d| cmd.addArg(d);
        cmd.addArg("-o");
        const spv = cmd.addOutputFileArg(b.fmt("{s}.spv", .{img.name}));
        cmd.addFileArg(b.path(img.src));
        _ = files.addCopyFile(spv, b.fmt("{s}.spv", .{img.name}));
        src.appendSlice(b.allocator, b.fmt("pub const {s} align(4) = @embedFile(\"{s}.spv\").*;\n", .{ img.name, img.name })) catch @panic("OOM");
    }
    const qwen35_shaders = b.createModule(.{ .root_source_file = files.add("qwen35_shaders.zig", src.items) });
    const engine_api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const native_engines = b.createModule(.{ .root_source_file = b.path("zig/src/native/vulkan.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "engine_api", .module = engine_api },
        .{ .name = "lanes", .module = lanes },
        .{ .name = "vulkan", .module = vulkan },
        .{ .name = "qwen35_vulkan", .module = qwen35_vulkan },
        .{ .name = "qwen35_shaders", .module = qwen35_shaders },
    } });
    return .{ .qwen35_vulkan = qwen35_vulkan, .qwen35_shaders = qwen35_shaders, .native_engines = native_engines, .engine_api = engine_api, .core = core };
}

/// Every image the bundle embeds: the real stage arrays, concatenated; names are what the adapter's bundle() reads.
const server_shader_images = shader_variants ++ stage2_variants ++ stage3_variants ++ stage4_variants[0 .. stage4_variants.len - 1] ++ stage5_variants;

/// The house core module the family loader's config/shard imports resolve through, built exactly as cuda.zig builds it.
pub fn coreModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.Optimize) *std.Build.Module {
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", tokenizer);
    const living = b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("living", living);
    return core;
}

/// The backend over `vk`, vulkan_core.h translated without prototypes: every entry point comes from the loader.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.Optimize, o: Options) *std.Build.Module {
    const header = b.addWriteFiles().add("vulkan_c.h", "#define VK_NO_PROTOTYPES\n#include <vulkan/vulkan_core.h>\n");
    const vk = b.addTranslateC(.{ .root_source_file = header, .target = target, .optimize = optimize });
    const include: std.Build.LazyPath = .{ .cwd_relative = o.include orelse "/usr/include" };
    if (target.result.abi.isAndroid()) {
        // first: Zig has no Bionic headers and falls back to the host's
        vk.addSystemIncludePath(include);
    } else {
        // after the target's libc headers, so a cross build never takes the host's stdint.h
        vk.addAfterIncludePath(include);
    }
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("vk", vk.createModule());
    m.addImport("stage1_params", b.createModule(.{ .root_source_file = b.path("zig/src/vulkan/params.zig"), .target = target, .optimize = optimize }));
    // Host-test-only .comp sources: flag-pin tests match push flags against literal masks; shipped ELFs embed SPIR-V.
    const comp_files = b.addWriteFiles();
    inline for (.{ "gated_delta_decode", "gated_delta_prefill_oracle", "fast_rope", "gdn_conv_decode", "gdn_split", "qwen4_hc", "qwen4_ple", "qwen4_bf16_projection", "argreduce_chunk", "argreduce_combine", "finite_logits", "contract_controls_greedy", "fast_norm", "fast_norm_gated" }) |name|
        _ = comp_files.addCopyFile(b.path("zig/kernels/vulkan/" ++ name ++ ".comp"), name ++ ".comp");
    m.addImport("vulkan_comp_sources", b.createModule(.{ .root_source_file = comp_files.add("comp_sources.zig",
        \\pub const gated_delta_decode = @embedFile("gated_delta_decode.comp");
        \\pub const gated_delta_prefill_oracle = @embedFile("gated_delta_prefill_oracle.comp");
        \\pub const fast_rope = @embedFile("fast_rope.comp");
        \\pub const gdn_conv_decode = @embedFile("gdn_conv_decode.comp");
        \\pub const gdn_split = @embedFile("gdn_split.comp");
        \\pub const qwen4_hc = @embedFile("qwen4_hc.comp");
        \\pub const qwen4_ple = @embedFile("qwen4_ple.comp");
        \\pub const qwen4_bf16_projection = @embedFile("qwen4_bf16_projection.comp");
        \\pub const argreduce_chunk = @embedFile("argreduce_chunk.comp");
        \\pub const argreduce_combine = @embedFile("argreduce_combine.comp");
        \\pub const finite_logits = @embedFile("finite_logits.comp");
        \\pub const contract_controls_greedy = @embedFile("contract_controls_greedy.comp");
        \\pub const fast_norm = @embedFile("fast_norm.comp");
        \\pub const fast_norm_gated = @embedFile("fast_norm_gated.comp");
        \\
    ) }));
    return m;
}

fn qwen4Standalone(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.Optimize, vulkan: *std.Build.Module, path: []const u8) void {
    const assets = b.addWriteFiles();
    const names = .{
        "dense",            "hc_sum",     "hc_norm",     "hc_mix",         "hc_activation",     "hc_writeback",     "hc_swiglu",
        "ple_gate",         "ple_conv",   "gdn_prepare", "gdn_recurrence", "gdn_output",        "qsa_prepare",      "qsa_pool",
        "qsa_score",        "qsa_select", "qsa_parts",   "qsa_merge",      "tfq6_prepare_bf16", "tfq6_prepare_f32", "tfq6_project_bf16",
        "tfq6_project_f32", "route",      "mix",         "expert_act",     "finite_logits",     "argreduce_chunk",  "argreduce_combine",
        "ple_gate_shuffle",
    };
    var declarations: []const u8 = "";
    inline for (names) |name| {
        const file = name ++ ".spv";
        _ = assets.addCopyFile(.{ .cwd_relative = b.pathJoin(&.{ path, file }) }, file);
        declarations = b.fmt("{s}pub const {s} align(4) = @embedFile(\"{s}\").*;\n", .{ declarations, name, file });
    }
    const images = b.createModule(.{ .root_source_file = assets.add("qwen4_spirv.zig", declarations) });
    const core = coreModule(b, target, optimize);
    const qwen4 = b.createModule(.{
        .root_source_file = b.path("zig/vulkan_qwen4_standalone.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "vulkan", .module = vulkan },
            .{ .name = "qwen4_spirv", .module = images },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = core.import_table.get("tokenizer").? },
            .{ .name = "hybrid_ngram", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = target }) },
            .{ .name = "hybrid_graph", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = target }) },
        },
    });
    const main = b.createModule(.{
        .root_source_file = b.path("engines/vulkan_tf/src/qwen4_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "qwen4_ultra", .module = qwen4 }},
    });
    if (target.result.os.tag == .windows) {
        main.linkSystemLibrary("kernel32", .{});
        main.linkSystemLibrary("ws2_32", .{});
    } else if (target.result.os.tag == .linux) {
        main.linkSystemLibrary("dl", .{});
    }
    const executable = b.addExecutable(.{ .name = "vulkan_tf", .root_module = main });
    b.step("vulkan-qwen4-standalone-build", "Build the standalone Vulkan executable with Qwen4 Ultra text generation").dependOn(&b.addInstallArtifact(executable, .{}).step);
}

//! Shader-free tests of the served Qwen contract fixtures and their rejection controls.
const std = @import("std");
pub fn host(b: *std.Build, core: *std.Build.Module, all: *std.Build.Step) void {
    @import("draft_attn_host.zig").host(b, all);
    @import("draft_gather_host.zig").host(b, all);
    @import("kv_fp8_host.zig").host(b, all);
    @import("thor_union.zig").host(b, all);
    @import("thor_vl1_mask.zig").host(b, all);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_qwen_served_ref.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "core", .module = core }},
    }) }));
    b.step("test-qwen-served-contract-host", "FP64 Qwen contract references and corruption controls without GPU code").dependOn(&run.step);
    all.dependOn(&run.step);
    const page_math = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_qwen_pages_numerical.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "core", .module = core }},
    }) }));
    b.step("test-qwen-pages-contract-host", "Paged Qwen FP32 stress and non-finite references without GPU code").dependOn(&page_math.step);
    all.dependOn(&page_math.step);
    const page_run_root = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_q35_page_runs.zig"), .target = b.graph.host, .link_libc = true });
    page_run_root.addIncludePath(b.path("zig/kernels/cuda"));
    page_run_root.addCSourceFile(.{ .file = b.path("zig/tests/cuda/contract_q35_page_runs.c"), .flags = &.{"-std=c11"} });
    const page_run = b.addRunArtifact(b.addTest(.{ .root_module = page_run_root }));
    b.step("test-qwen35-page-runs-host", "Actual CUDA page-run helper and table-read controls without devices").dependOn(&page_run.step);
    all.dependOn(&page_run.step);
    const whole_root = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_q35_whole_host.zig"), .target = b.graph.host, .link_libc = true, .link_libcpp = true });
    whole_root.addIncludePath(b.path("zig/kernels/cuda"));
    whole_root.addCSourceFile(.{ .file = b.path("zig/tests/cuda/contract_q35_whole_host.cpp"), .flags = &.{ "-std=c++20", "-fno-fast-math", "-fno-strict-aliasing" } });
    const whole = b.addRunArtifact(b.addTest(.{ .root_module = whole_root }));
    b.step("test-qwen35-whole-host", "Whole CUDA tile loaders ignore page metadata and preserve head offsets").dependOn(&whole.step);
    all.dependOn(&whole.step);
    imageTests(b, core, all);
}

pub fn q4wide(b: *std.Build, consumer: *std.Build.Module, images_module: *std.Build.Module) void {
    const owner = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/q4wide_kernels.zig") });
    inline for (.{ "q4wide_fp8", "q4wide_dense", "qwen4_prompt_state" }) |image_name| {
        const name = "fatbin_" ++ image_name;
        if (images_module.import_table.get(name)) |image|
            owner.addImport(name, image)
        else
            owner.addAnonymousImport(name, .{ .root_source_file = b.addWriteFiles().add(image_name ++ ".fatbin", "") });
    }
    consumer.addImport("q4wide_kernels", owner);
}

pub fn images(b: *std.Build, runner: *std.Build.Step.Compile, controls: ?std.Build.LazyPath, volta_controls: ?std.Build.LazyPath, h3: ?std.Build.LazyPath, h3_image: [2]?std.Build.LazyPath, kernels: anytype, files: []const ?std.Build.LazyPath, prebuilt: ?[]const u8, nvcc: ?[]const u8, version: ?std.Build.LazyPath, sms: []const u8) *std.Build.Step {
    const install = @import("kernel_contract.zig").cuda(b, runner, controls, volta_controls, h3, h3_image);
    @import("thor_union.zig").target(b, runner, nvcc, version, sms, install);
    @import("thor_vl1_mask.zig").target(b, runner, prebuilt, nvcc, version, sms, install);
    @import("nemochonk_tp_contract.zig").target(b, runner, prebuilt, nvcc, version, sms, install);
    @import("nemochonk_dsa_topk_contract.zig").target(b, runner, prebuilt, nvcc, version, sms, install);
    @import("nemochonk_head_screen_contract.zig").target(b, runner, prebuilt, nvcc, version, sms, install);
    {
        const qsa_i8_run = b.addRunArtifact(runner);
        qsa_i8_run.addArg("flashnext-qsa-int8-contract");
        b.step("flashnext-qsa-int8-contract", "Flash Next CUDA flashnext_qsa_int8.cu gates 1-5 and controls").dependOn(&qsa_i8_run.step);
    }
    const family = runner.root_module.import_table.get("qwen4").?;
    runner.root_module.addImport("q4wide_kernels", family.import_table.get("q4wide_kernels").?);
    for (kernels, files) |k, file| {
        // nan_safety_tests.zig's probe of the TFQ headers, built with the shipped tfq5 unit's own flags
        if (std.mem.eql(u8, k.name, "tfq5")) {
            var probe = k;
            probe.name = "contract_tfq_clamps";
            const image = if (nvcc) |tool| @import("cuda_fatbin.zig").fatbin(b, tool, version.?, probe, sms) else b.addWriteFiles().add("contract_tfq_clamps.fatbin", "");
            runner.root_module.addAnonymousImport("fatbin_contract_tfq_clamps", .{ .root_source_file = image });
        }
        // glm_swiglu_nan_tests.zig's probe of GLM's and Ling's SwiGLU, with the shipped glm_glue unit's flags
        if (std.mem.eql(u8, k.name, "glm_glue")) {
            var probe = k;
            probe.name = "contract_glm_swiglu";
            const image = if (nvcc) |tool| @import("cuda_fatbin.zig").fatbin(b, tool, version.?, probe, sms) else b.addWriteFiles().add("contract_glm_swiglu.fatbin", "");
            runner.root_module.addAnonymousImport("fatbin_contract_glm_swiglu", .{ .root_source_file = image });
        }
        if (std.mem.eql(u8, k.name, "moe") or std.mem.eql(u8, k.name, "experts") or std.mem.eql(u8, k.name, "qwen36_mtp") or std.mem.eql(u8, k.name, "sample") or std.mem.eql(u8, k.name, "glm_glue")) {
            if (file) |image| install.dependOn(&b.addInstallFile(image, b.fmt("fatbin/{s}.fatbin", .{k.name})).step);
        }
    }
    return install;
}

fn imageTests(b: *std.Build, core: *std.Build.Module, all: *std.Build.Step) void {
    const files = b.addWriteFiles();
    const kernels = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/kernels.zig"), .target = b.graph.host });
    kernels.addOptions("kernel_options", @import("cuda_runtime.zig").kernelOptions(b, true, null));
    for (@import("cuda_kernels.zig").kernels) |k| kernels.addAnonymousImport(b.fmt("fatbin_{s}", .{k.name}), .{
        .root_source_file = files.add(b.fmt("{s}.fatbin", .{k.name}), k.name),
    });
    const facade = b.createModule(.{ .root_source_file = files.add("image_cuda.zig", "pub const kernels = @import(\"kernels\");"), .target = b.graph.host });
    facade.addImport("kernels", kernels);
    for ([_][]const u8{
        "fatbin_qwen_image",
        "fatbin_qwen_image_vae",
        "fatbin_qwen_image_nvfp4",
        "fatbin_ideogram46",
        "fatbin_ideogram46_vae",
        "fatbin_ideogram46_nvfp4",
    }) |name| if (kernels.import_table.get(name)) |m| facade.addImport(name, m);
    const diff_mod = @import("diffusion_cuda.zig").module(b, b.graph.host, .debug, facade);
    const tests = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_images_test.zig"),
        .target = b.graph.host,
        .imports = &.{ .{ .name = "cuda", .module = facade }, .{ .name = "core", .module = core }, .{ .name = "diffusion_cuda", .module = diff_mod } },
    });
    q4wide(b, tests, kernels);
    @import("cuda_contract_deepseek.zig").inert(b, tests);
    const opts = b.addOptions();
    opts.addOption(bool, "controls", true);
    opts.addOption(bool, "volta_controls", true);
    tests.addOptions("contract_options", opts);
    tests.addAnonymousImport("fatbin_contract_controls", .{ .root_source_file = files.add("contract_controls.fatbin", "contract_controls") });
    tests.addAnonymousImport("fatbin_contract_volta_controls", .{ .root_source_file = files.add("contract_volta_controls.fatbin", "contract_volta_controls") });
    tests.addAnonymousImport("fatbin_glm_kv_ranks", .{ .root_source_file = files.add("glm_kv_ranks.fatbin", "glm_kv_ranks") });
    tests.addAnonymousImport("fatbin_hy4_fitq2", .{ .root_source_file = files.add("hy4_fitq2.fatbin", "hy4_fitq2") });
    tests.addAnonymousImport("fatbin_h3", .{ .root_source_file = files.add("h3.fatbin", "h3") });
    tests.addAnonymousImport("fatbin_clef_cuda", .{ .root_source_file = files.add("clef_cuda.fatbin", "clef_cuda") });
    for ([_][]const u8{ "h3_image_decoder", "h3_image_prompt", "thor_union", "thor_vl1_mask", "ling_glue", "ling_act", "nc_exl3_dense", "nc_exl3_moe_dec", "nc_exl3_moe_prefill", "nc_tp", "nc_dsa_topk_par", "nc_head_screen", "nc_vision", "muse_glimmer_vision", "muse_glimmer_dflash2" }) |n| tests.addAnonymousImport(b.fmt("fatbin_{s}", .{n}), .{ .root_source_file = files.add(b.fmt("{s}.fatbin", .{n}), n) });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = tests, .filters = &.{"contract image:"} }));
    b.step("test-contract-images-host", "Live contract image routing and unknown-name refusal with inert bytes").dependOn(&run.step);
    all.dependOn(&run.step);
}

pub fn thorHostCompile(b: *std.Build, runner: *std.Build.Step.Compile) void {
    @import("thor_union.zig").hostCompile(b, runner);
    @import("thor_vl1_mask.zig").hostCompile(b, runner);
}

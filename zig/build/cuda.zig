//! The CUDA half of the root build: kernel fatbins with their Python extensions' nvcc flags, the runtime, the CLI.
const std = @import("std");
const exlr8_build = @import("exlr8.zig");
const catalog = @import("cuda_kernels.zig");
pub const Kernel = catalog.Kernel;
pub const kernels = catalog.kernels;
pub const runtime = @import("cuda_runtime.zig").runtime;
const stagger = @import("cuda_runtime.zig").stagger;
const engines_build = @import("cuda_engines.zig");
const engines = engines_build.engines;
const flashnextModule = engines_build.flashnextModule;
const glmCuda = engines_build.glmCuda;
const lfm2Module = engines_build.lfm2Module;
const FamilyModules = struct { core: *std.Build.Module, lanes: *std.Build.Module, nemotron: *std.Build.Module, qwen35: *std.Build.Module, qwen_vision: *std.Build.Module, tokenizer: *std.Build.Module, heat: *std.Build.Module, radio: *std.Build.Module, nemo_audio: *std.Build.Module, living: *std.Build.Module, api: *std.Build.Module };
pub fn family(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, draft_ids: *std.Build.Module) FamilyModules {
    return familyWith(b, target, optimize, optimize, cuda, draft_ids);
}
fn familyWith(b: *std.Build, target: std.Build.ResolvedTarget, core_opt: std.builtin.OptimizeMode, fam_opt: std.builtin.OptimizeMode, cuda: *std.Build.Module, draft_ids: *std.Build.Module) FamilyModules {
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = core_opt, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = core_opt, .link_libc = true });
    core.addImport("core", core);
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", tokenizer);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = core_opt, .link_libc = true });
    core.addImport("lanes", lanes);
    const heat = b.createModule(.{ .root_source_file = b.path("zig/src/core/heat.zig"), .target = target, .optimize = fam_opt, .link_libc = true });
    // Living Weights' family-neutral learner: a family's lessons, and the server's view of them, import it
    const living = b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target, .optimize = fam_opt, .link_libc = true });
    core.addImport("living", living);
    const nemotron = b.createModule(.{ .root_source_file = b.path("zig/src/families/nemotron/cuda.zig"), .target = target, .optimize = fam_opt, .link_libc = true });
    nemotron.addImport("living", living);
    nemotron.addImport("cuda", cuda);
    nemotron.addImport("core", core);
    nemotron.addImport("lanes", lanes);
    nemotron.addImport("heat", heat);
    nemotron.addImport("nemotron_draft_ids", draft_ids);
    const radio = radioModule(b, target, fam_opt, cuda, core, lanes);
    nemotron.addImport("radio", radio);
    // Transcribe's audio encoder, which the nemotron family's audio rows come from
    const nemo_audio = b.createModule(.{ .root_source_file = b.path("zig/src/families/nemo_audio/nemo_audio.zig"), .target = target, .optimize = fam_opt, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
    nemotron.addImport("nemo_audio", nemo_audio);
    @import("cuda_dense.zig").attach(b, nemotron, target, fam_opt, cuda, core, lanes);
    const qwen35 = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/cuda.zig"), .target = target, .optimize = fam_opt, .link_libc = true });
    qwen35.addImport("living", living);
    qwen35.addImport("nemotron", nemotron);
    qwen35.addImport("cuda", cuda);
    qwen35.addImport("core", core);
    qwen35.addImport("lanes", lanes);
    // the joint schema head on CUDA (Clef): the runtime's kernels and products over core's head layout
    const joint = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/joint_schema/joint_schema.zig"), .target = target, .optimize = fam_opt, .link_libc = true });
    joint.addImport("cuda", cuda);
    joint.addImport("core", core);
    qwen35.addImport("cuda_joint_schema", joint);
    qwen35.addImport("stage", @import("stage.zig").module(b, target, fam_opt));
    qwen35.addImport("engine_api", b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = fam_opt, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} })); // core's prompt-cache types, the server's engine_api
    const qwen_vision = qwenVisionModule(b, target, fam_opt, cuda, core, lanes);
    qwen35.addImport("qwen_vision", qwen_vision);
    return .{ .core = core, .lanes = lanes, .nemotron = nemotron, .qwen35 = qwen35, .qwen_vision = qwen_vision, .tokenizer = tokenizer, .heat = heat, .radio = radio, .nemo_audio = nemo_audio, .living = living, .api = qwen35.import_table.get("engine_api").? };
}
/// Linux targets: fatbins (-Dnvcc builds them, -Dfatbins embeds prebuilt ones), `tensorfold` and `tf-cuda-test`.
pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, draft_ids: *std.Build.Module, build_options: *std.Build.Step.Options, opts: @import("options.zig").Cuda) void {
    const nvcc = opts.nvcc;
    const prebuilt = opts.fatbins;
    const sms = opts.sms;
    const strip = opts.strip;
    // the compiler's version text is an input of every fatbin, so a new nvcc rebuilds them all
    const version: ?std.Build.LazyPath = if (prebuilt == null and nvcc != null) blk: {
        const run = b.addSystemCommand(&.{ nvcc.?, "--version" });
        run.has_side_effects = true;
        break :blk run.captureStdOut(.{});
    } else null;
    const compiler_check: ?*std.Build.Step = if (version) |v| @import("cuda_compiler.zig").checkStep(b, v, sms, opts.native_fp_decode) else null;
    var images: [kernels.len]?std.Build.LazyPath = @splat(null);
    const fatbin_step = b.step("fatbins", "Build and install the CUDA kernel fatbins alone");
    for (kernels, &images) |k, *image| {
        if (prebuilt) |dir| {
            image.* = b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) }));
        } else if (nvcc) |tool| {
            image.* = @import("cuda_fatbin.zig").fatbinGuarded(b, tool, version.?, catalog.nativeFp(b.allocator, k, opts.native_fp_decode), sms, compiler_check);
        }
        if (image.*) |file| fatbin_step.dependOn(&b.addInstallFile(file, b.fmt("fatbin/{s}.fatbin", .{k.name})).step);
    }
    @import("muse_glimmer_cuda.zig").configureWithBench(b, target, optimize, nvcc, version, prebuilt, sms, compiler_check, fatbin_step);
    // check-pdl-loads: no global read above a dependent launch's wait (tools/pdl_early_loads.py)
    if (nvcc) |tool| {
        const check = b.addSystemCommand(&.{ "python3", "tools/pdl_early_loads.py", b.pathJoin(&.{ std.fs.path.dirname(tool) orelse ".", "cuobjdump" }) });
        for (kernels, images) |k, image| if (image) |file| if (std.mem.startsWith(u8, k.name, "glm_") or std.mem.eql(u8, k.name, "qmmf") or std.mem.eql(u8, k.name, "qwen35") or std.mem.eql(u8, k.name, "flashnext_hc") or std.mem.eql(u8, k.name, "flashnext_batch") or std.mem.eql(u8, k.name, "flashnext_attn") or std.mem.eql(u8, k.name, "qwen4_paged_attn") or std.mem.eql(u8, k.name, "route_rows")) check.addFileArg(file);
        b.step("check-pdl-loads", "No global read before a dependent launch's wait in the GLM images, qwen35 glue, qmmf and Flash Next guarded images (needs -Dnvcc)").dependOn(&check.step);
    }
    // MiniMax H3's kernel image: its library and the contract's runner take it
    const h3_image = if (nvcc) |tool| fatbin(b, tool, version orelse blk: {
        const run = b.addSystemCommand(&.{ tool, "--version" });
        run.has_side_effects = true;
        break :blk run.captureStdOut(.{});
    }, catalog.standalone[0], sms) else null;
    @import("h3_host.zig").library(b, target, optimize, h3_image);
    // MiniMax-H3-Image's decoder and prompt kernel images, built to the served flags, for the contract
    const h3_image_fatbins: [2]?std.Build.LazyPath = if (nvcc) |tool| .{
        fatbin(b, tool, version.?, catalog.standalone[1], sms),
        fatbin(b, tool, version.?, catalog.standalone[2], sms),
    } else .{ null, null };
    const cuda = @import("cuda_runtime.zig").runtimeWithTargets(b, target, optimize, if (nvcc != null or prebuilt != null) &images else &.{}, null, if (nvcc != null and prebuilt == null) sms else "");
    const mods = family(b, target, optimize, cuda, draft_ids);
    @import("ergo_contract.zig").targets(b, target, optimize, cuda, mods.core);
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cuda_main.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip });
    const native = engines(b, target, optimize, cuda, mods.core, mods.lanes, mods.nemotron, mods.heat, mods.qwen35, mods.qwen_vision);
    for ([_]struct { []const u8, *std.Build.Module }{ .{ "cuda", cuda }, .{ "core", mods.core }, .{ "lanes", mods.lanes }, .{ "nemotron", mods.nemotron }, .{ "dory", native.engines.import_table.get("dory").? }, .{ "cluster", @import("cluster_cuda.zig").module(b, target, optimize, mods.lanes, mods.core, native.canon, native.verbs, native.fabric) }, .{ "ricursive_cuda", native.engines.import_table.get("ricursive_cuda").? }, .{ "native_engines", native.engines } }) |m| cli.addImport(m[0], m[1]);
    cli.addOptions("build_options", build_options);
    const checkpoint_cli = checkpointCli(b, target, optimize, strip, native.engines, mods.core);
    cli.addImport("checkpoint_cli", checkpoint_cli);
    cli.addImport("server_start", @import("server.zig").startModule(b, target, optimize, checkpoint_cli, native.api, mods.core, @import("server.zig").json(b, target, optimize)));
    const cli_exe = b.addExecutable(.{ .name = "tensorfold", .root_module = cli });
    b.installArtifact(cli_exe);
    b.step("compile-cuda-cli", "Compile the CUDA tensorfold CLI without executing a GPU").dependOn(&cli_exe.step);
    const runner = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/main.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip });
    const dump_options = b.addOptions();
    dump_options.addOption(bool, "enabled", opts.test_dump);
    runner.addOptions("cuda_dump_options", dump_options);
    runner.addImport("cuda", cuda);
    runner.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    runner.addImport("core", mods.core);
    runner.addImport("qwen4", native.engines.import_table.get("qwen4").?);
    @import("qwen4_device.zig").cuda(b, target, optimize, cuda, mods.core, native.engines.import_table.get("qwen4").?, mods.lanes);
    runner.addImport("lanes", mods.lanes);
    runner.addImport("nemotron", mods.nemotron);
    runner.addImport("engine_api", mods.api); // #2349: the prompt cache and handover bundles, for the handover gate
    runner.addImport("cuda_disk", b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_disk.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "engine_api", .module = mods.api }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "nemotron", .module = mods.nemotron } } }));
    runner.addImport("qwen35", mods.qwen35);
    runner.addImport("flashnext", flashnextModule(b, target, optimize, cuda, mods.core, mods.lanes, mods.qwen_vision, mods.api));
    runner.addImport("lfm2_moe", native.engines.import_table.get("lfm2_moe_cuda").?);
    runner.addImport("lfm2", lfm2Module(b, target, optimize, cuda, mods.core));
    runner.addImport("radio", mods.radio);
    runner.addImport("nemo_audio", mods.nemo_audio);
    const exlr8 = exlr8_build.coreAlias(b, target, optimize, mods.core);
    runner.addImport("exlr8", exlr8);
    const exlr8_tests = exlr8_build.testModules(b, target, optimize, exlr8);
    for (exlr8_tests) |m| runner.addImport(m.name, m.module);
    runner.addImport("exlr8_frozen", b.createModule(.{ .root_source_file = b.path("zig/tests/fixtures/exlr8/frozen.zig"), .target = target, .optimize = optimize }));
    runner.addImport("exlr8_frozen_dense", b.createModule(.{ .root_source_file = b.path("zig/tests/fixtures/exlr8/frozen_dense.zig"), .target = target, .optimize = optimize }));
    for (exlr8_build.denseModules(b, target, optimize, exlr8, exlr8_tests[0])) |m| runner.addImport(m.name, m.module);
    runner.addImport("glm_cuda", glmCuda(b, target, optimize, cuda, mods.core, mods.lanes, mods.heat, mods.api));
    @import("minimax_cuda.zig").targets(b, target, optimize, strip, cuda, mods.core, mods.lanes, runner);
    @import("inkling2.zig").targets(b, target, optimize, strip, cuda, mods.core, mods.lanes, runner);
    @import("inkling2_exl3_loader.zig").targets(b, target, optimize, cuda, mods.core);
    @import("idol_cuda.zig").targets(b, target, optimize, strip, cuda, mods.core, runner);
    for ([_]struct { []const u8, *std.Build.Module }{ .{ "kolibri1", kolibri1Module(b, target, optimize, cuda, mods.core, mods.lanes) }, .{ "dory", @import("dory.zig").module(b, target, optimize, cuda, mods.core, mods.lanes) }, .{ "ricursive_cuda", @import("ricursive_cuda.zig").module(b, target, optimize, cuda, mods.core, mods.lanes) }, .{ "uocr_cuda", native.engines.import_table.get("uocr_cuda").? }, .{ "nemotron_decision", native.engines.import_table.get("nemotron_decision").? } }) |m| runner.addImport(m[0], m[1]);
    runner.addImport("hy4_nvfp4", b.createModule(.{ .root_source_file = b.path("zig/src/families/hy4_flash/moe_nvfp4_cuda.zig"), .target = target, .optimize = optimize, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } }));
    runner.addImport("hy4_ihc_fused_cuda", b.createModule(.{ .root_source_file = b.path("zig/src/families/hy4_flash/ihc_fused_cuda.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "cuda", .module = cuda }} }));
    runner.addImport("gigachat4_norm_cuda", b.createModule(.{ .root_source_file = b.path("zig/src/families/gigachat4/cuda_norm.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "cuda", .module = cuda }} }));
    runner.addImport("hy4_route_rows_cuda", b.createModule(.{ .root_source_file = b.path("zig/src/families/hy4_flash/rows_cuda.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "cuda", .module = cuda }} }));
    runner.addImport("hy4_engram_fp8", b.createModule(.{ .root_source_file = b.path("zig/src/families/hy4_flash/engram_fp8_cuda.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "cuda", .module = cuda }} }));
    runner.addImport("hy4_mla_paged_cuda", b.createModule(.{ .root_source_file = b.path("zig/src/families/hy4_flash/mla_paged_cuda.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "cuda", .module = cuda }} }));
    runner.addImport("hy4_index_paged", b.createModule(.{ .root_source_file = b.path("zig/src/families/hy4_flash/index_paged_cuda.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "cuda", .module = cuda }} }));
    const ernie = @import("ernie5_5_cuda.zig").module(b, target, optimize, cuda, mods.core, mods.lanes, runner.import_table.get("glm_cuda").?.import_table.get("tp").?);
    runner.addImport("ernie5_5", ernie);
    @import("ernie5_5_cuda.zig").compile(b, runner, target, optimize);
    b.step("test-ernie5_5-cuda-host", "ERNIE 5.5's model folder, its synthetic fixture and the host pack, no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ernie })).step);
    runner.addImport("ling_cuda", engines_build.lingCuda(b, target, optimize, cuda, mods.core, mods.lanes, runner.import_table.get("glm_cuda").?, mods.qwen_vision));
    for ([_][]const u8{ "ling_glue", "ling_act", "glm_kv_ranks", "hy4_fitq2", "nc_exl3_dense", "nc_exl3_moe_dec", "nc_exl3_moe_prefill" }) |n| if (cuda.import_table.get(b.fmt("fatbin_{s}", .{n}))) |img| runner.addImport(b.fmt("fatbin_{s}", .{n}), img) else runner.addAnonymousImport(b.fmt("fatbin_{s}", .{n}), .{ .root_source_file = b.addWriteFiles().add(b.fmt("{s}.fatbin", .{n}), "") });
    runner.addImport("gemma4_cuda", @import("gemma4_cuda.zig").module(b, target, optimize, cuda, mods.core, mods.lanes));
    runner.addImport("spark25", @import("spark25.zig").module(b, target, optimize, cuda, mods.core, mods.lanes));
    // the served family and its engine, for the dots runner
    const dots = native.engines.import_table.get("dots_mocr_cuda").?;
    runner.addImport("nanbeige43_cuda", native.engines.import_table.get("nanbeige43_cuda").?);
    for ([_]struct { []const u8, *std.Build.Module }{ .{ "dots_mocr_cuda", dots }, .{ "cuda_dense", dots.import_table.get("cuda_dense").? } }) |m| runner.addImport(m[0], m[1]);
    runner.addImport("dflash", dots.import_table.get("cuda_dense").?.import_table.get("dflash").?);
    runner.addImport("dsv41_release", b.createModule(.{ .root_source_file = b.path("zig/src/families/deepseek_v41/kernels_release.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "cuda", .module = cuda }} })); // contract_release.zig's launches
    const glue_contract = b.createModule(.{ .root_source_file = b.addWriteFiles().add("dsv41_glue_contract.zig", "pub const spec = @import(\"core\").contract.spec;\n"), .imports = &.{.{ .name = "core", .module = mods.core }} });
    runner.addImport("dsv41_glue_ref", b.createModule(.{ .root_source_file = b.path("zig/tests/contract/dsv41_glue_ref.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "contract", .module = glue_contract }} })); // Metal's round-trip oracle over core's contract
    runner.addImport("moss_image_cuda", b.createModule(.{ .root_source_file = b.path("zig/src/families/moss_image/cuda_kernels.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "cuda", .module = cuda }} }));
    @import("diffusion_image_tools.zig").install(b, target, optimize, strip, cuda, mods.core, runner);
    runner.addImport("prompt_pages", b.createModule(.{ .root_source_file = b.path("zig/src/native/prompt_pages.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = mods.api }, .{ .name = "core", .module = mods.core } } })); // TF_KV_SHARE's store, for the pages checks
    // ERNIE 5.5's contract files' own tests over the runner's modules, no GPU (test-cuda-host runs this step)
    const ernie_contract = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_ernie5_5_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    var runner_imports = runner.import_table.iterator();
    while (runner_imports.next()) |e| ernie_contract.addImport(e.key_ptr.*, e.value_ptr.*);
    b.step("test-ernie5_5-contract-host", "ERNIE 5.5's contract files' own tests, no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ernie_contract })).step);
    const kolibri_ids = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/kolibri_ids_host_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    var kolibri_imports = runner.import_table.iterator();
    while (kolibri_imports.next()) |e| kolibri_ids.addImport(e.key_ptr.*, e.value_ptr.*);
    b.step("test-kolibri-ids-host", "Kolibri-1 layer tests refuse a short IDs fixture and stray token IDs, no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = kolibri_ids })).step);
    @import("dsv41_sampling_contract.zig").host(b, target, optimize, runner);
    const runner_exe = b.addExecutable(.{ .name = "tf-cuda-test", .root_module = runner });
    @import("fp8_mma_exact.zig").target(b, runner_exe, nvcc, version, sms);
    @import("qwen_prompt_stages2.zig").consumers(b, runner);
    const install_runner = b.addInstallArtifact(runner_exe, .{});
    b.getInstallStep().dependOn(&install_runner.step);
    b.step("cuda-test-runner", "Build tf-cuda-test for manual and two-rank device checks").dependOn(&install_runner.step);
    @import("muse.zig").tool(b, @import("muse.zig").module(b, target, optimize, cuda, mods.core, mods.lanes), strip); // tf-muse: rank 1 and checks
    // tf-tp-watch-check: the ranks' lines with no GPU or NCCL; a failing or dying rank stops every rank
    b.installArtifact(b.addExecutable(.{ .name = "tf-tp-watch-check", .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/tp_watch_check.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip, .imports = &.{.{ .name = "cuda", .module = cuda }} }) }));
    @import("living_dense.zig").target(b, target, optimize, cuda, mods.qwen35);
    @import("cuda_host_more.zig").flashnextChecks(b, target, optimize, cuda, mods.core, mods.lanes, mods.qwen_vision, mods.api, opts);
    @import("glm_shared_starts.zig").targets(b, runner_exe);
    const tfq3_run = b.addRunArtifact(runner_exe);
    tfq3_run.addArg("tfq3-contract");
    b.step("tfq3-contract", "TFQ3 serial rows equal every decode and prefill width").dependOn(&tfq3_run.step);
    const tfq5_run = b.addRunArtifact(runner_exe);
    tfq5_run.addArg("tfq5-contract");
    b.step("tfq5-contract", "TFQ5 all-8-rates Split-K decode, FP16/FP8 MMA prefill, and TP=2/4 parity").dependOn(&tfq5_run.step);
    const tfq5_bench = b.addRunArtifact(runner_exe);
    tfq5_bench.addArg("tfq5-bench");
    b.step("tfq5-bench", "TFQ5 CUDA Split-K decode and FP16/FP8 MMA prefill microbenchmark").dependOn(&tfq5_bench.step);
    const tfq3_limits = b.addRunArtifact(runner_exe);
    tfq3_limits.addArgs(&.{ "kernel-contract", "tfq3" });
    b.step("tfq3-contract-limits", "TFQ3 launch resources against the compiled CUDA images").dependOn(&tfq3_limits.step);
    const controls = if (opts.contract_controls) |file| b.graph.cwdRelativePath(file) else if (nvcc) |tool| fatbin(b, tool, version.?, .{ .name = "contract_controls", .src = "contract_controls_set", .flags = &.{"-O3"}, .min_sm = 80 }, sms) else null;
    const volta_controls_k: Kernel = .{ .name = "contract_volta_controls", .flags = &.{"-O3"}, .min_sm = 70, .max_sm = 70 };
    const volta_controls = if (nvcc != null and catalog.anyImage(&.{volta_controls_k}, sms)) fatbin(b, nvcc.?, version.?, volta_controls_k, sms) else null;
    const contract_images = @import("qwen_contract.zig").images(b, runner_exe, controls, volta_controls, h3_image, h3_image_fatbins, kernels, &images, prebuilt, nvcc, version, sms);
    contract_images.dependOn(fatbin_step);
    @import("clef_cuda_contract.zig").wire(b, runner, contract_images, opts, version, compiler_check);
    @import("nemochonk_vision_contract.zig").wire(b, runner_exe, contract_images, opts, version, compiler_check);
    @import("cuda_contract_deepseek.zig").images(b, runner_exe, contract_images, kernels, &images, prebuilt, nvcc, version, sms, opts.cuobjdump);
    @import("fp8_mma_exact.zig").hostCompile(b, runner_exe);
    @import("qwen_contract.zig").thorHostCompile(b, runner_exe);
    @import("dsv41_serve.zig").install(b, target, optimize, cuda, nvcc != null or prebuilt != null);
    @import("hy4_cuda.zig").install(b, target, optimize, cuda, mods.core);
    const server_exe = nativeServer(b, target, optimize, cuda, mods.core, mods.lanes, mods.nemotron, mods.heat, mods.qwen35, mods.qwen_vision, mods.tokenizer, mods.living, build_options, true, strip);
    // a kernel-less server runs nothing: every model open returns error.BuiltWithoutKernels
    if (prebuilt == null and (nvcc == null or !catalog.anyImage(&kernels, sms))) {
        b.top_level_steps.get("native").?.step.dependOn(&b.addFail(if (nvcc == null)
            "zig build native embeds no CUDA kernels: pass -Dnvcc=PATH (optionally -Dsm=LIST for the card; default 121) or -Dfatbins=DIR with prebuilt images"
        else
            b.fmt("zig build native embeds no CUDA kernels: -Dsm={s} is below every kernel's min_sm", .{sms})).step);
    }
    @import("forced_paths.zig").cudaDevices(b, target, optimize, cuda, mods, server_exe);
    // tf-qwen35-cuda: the Qwen CUDA forward's rows for a reference to compare, and its tower on picture files
    const q35 = b.createModule(.{ .root_source_file = b.path("zig/tests/qwen35_cuda_main.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip });
    q35.addImport("cuda", cuda);
    q35.addImport("core", mods.core);
    q35.addImport("qwen35", mods.qwen35);
    q35.addImport("lanes", mods.lanes);
    q35.addImport("stage", mods.qwen35.import_table.get("stage").?);
    q35.addImport("hybrid_state", b.createModule(.{ .root_source_file = b.path("zig/src/fabric/hybrid_state.zig"), .target = target, .optimize = optimize }));
    const q35_install = b.addInstallArtifact(b.addExecutable(.{ .name = "tf-qwen35-cuda", .root_module = q35 }), .{});
    b.getInstallStep().dependOn(&q35_install.step);
    b.step("qwen35-cuda", "Build the Qwen CUDA forward and raw state receipt tool").dependOn(&q35_install.step);
    @import("qwen3_asr_cuda.zig").tool(b, target, optimize, cuda, mods.core, mods.tokenizer, strip);
    @import("ricursive_tp2.zig").tool(b, target, optimize, strip, cuda, mods.core, mods.lanes);
    const d3_tool = b.createModule(.{ .root_source_file = b.path("zig/src/families/drama3/generate.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "core", .module = mods.core }, .{ .name = "drama3", .module = @import("drama3_host.zig").module(b, target, optimize, cuda, mods.core) } } });
    const d3_exe = b.addExecutable(.{ .name = "drama3-generate", .root_module = d3_tool });
    b.step("drama3-generate", "Drama generation and replay controls on CUDA").dependOn(&b.addInstallArtifact(d3_exe, .{}).step);
    @import("zonos3.zig").install(b, target, optimize, cuda, mods.core, mods.lanes);
}
/// The Kolibri-1 CUDA family over the runtime, the core and the lane core.
const kolibri1Module = @import("kolibri.zig").module;
/// RADIO image input (Nemotron Omni checkpoints): the processor, the tower and projector, the prompt rows.
fn radioModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/radio/radio.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes } } });
}
/// The Qwen-VL tower on CUDA that Qwen and Flash Next share, one module for a build so both import the same one.
fn qwenVisionModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/vision/qwen_cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes } } });
}
/// The checkpoint subcommands' module: `models`, `info` and `pull` over the CUDA families.
pub fn checkpointCli(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: ?bool, engines_mod: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cli.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip, .imports = &.{ .{ .name = "native_engines", .module = engines_mod }, exlr8_build.cliImport(b, target, optimize, core), .{ .name = "core", .module = core } } });
    const glm_check = engines_mod.import_table.get("glm_cuda") orelse engines_mod.import_table.get("tensorfold") orelse b.createModule(.{ .root_source_file = b.path("zig/src/glm_tfq3_check.zig"), .target = target, .optimize = optimize });
    cli.addImport("glm_tfq3_check", glm_check);
    _ = @import("hexagon.zig").addCheckpoint(b, cli, target, optimize, core);
    return cli;
}
/// `zig build native`: tensorfold-native with the CUDA engines into zig-out/native/bin, as the Metal build makes it.
pub fn nativeServer(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, nemotron: *std.Build.Module, heat: *std.Build.Module, qwen35: *std.Build.Module, qwen_vision: *std.Build.Module, tokenizer: *std.Build.Module, living: *std.Build.Module, build_options: *std.Build.Step.Options, install_native: bool, strip: ?bool) *std.Build.Step.Compile {
    const m = engines(b, target, optimize, cuda, core, lanes, nemotron, heat, qwen35, qwen_vision);
    // the HTTP side keeps safety checks on release builds; debug host checks stay debug end to end
    const http_opt: std.builtin.OptimizeMode = if (optimize == .debug) .debug else .ReleaseSafe;
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = http_opt, .link_libc = true });
    const exe = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = http_opt,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "engine_api", .module = m.api }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = m.engines }, .{ .name = "living", .module = living }, .{ .name = "checkpoint_cli", .module = checkpointCli(b, target, http_opt, null, m.engines, core) } },
    }) });
    exe.root_module.addOptions("build_options", build_options);
    _ = @import("server.zig").addTo(b, exe.root_module, target, http_opt);
    if (!install_native) {
        exe.root_module.strip = true;
        return exe;
    }
    // before the install step, which decides then whether a .pdb comes with the executable
    exe.root_module.strip = strip;
    const install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "native/bin" } } });
    b.step("native", "tensorfold-native with the CUDA engines into zig-out/native/bin").dependOn(&install.step);
    return exe;
}
/// CPU tests for the CUDA runtime, shared core, lanes and CUDA family, on any host.
pub fn hostTests(b: *std.Build, draft_ids: *std.Build.Module, build_options: *std.Build.Step.Options, all: *std.Build.Step, server_steps: bool, test_optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-cuda-host", "The CUDA side's host unit tests alone (no GPU work)");
    @import("fp8_mma_exact.zig").host(b, step);
    all.dependOn(step);
    if (b.top_level_steps.get("test-qwen-prompt-stages2-refusal-host")) |refusal| step.dependOn(&refusal.step);
    if (b.top_level_steps.get("test-nemochonk-cuda-host")) |nc_host| step.dependOn(&nc_host.step);
    @import("release_version.zig").tests(b, step);
    @import("environment.zig").tests(b, step, test_optimize);
    @import("machine.zig").tests(b, step);
    const flags = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/cuda_release_flags.zig"), .target = b.graph.host }) }));
    b.step("test-cuda-release-flags-host", "All CUDA image flags omit private source line data").dependOn(&flags.step);
    step.dependOn(&flags.step);
    @import("cuda_release_paths.zig").tests(b, step);
    @import("runtime_libraries.zig").tests(b, step);
    const host = b.graph.host;
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/check_fatbins.zig"), .target = host }) })).step);
    // the SASS profile rule (cuda_kernels.zig), compiler compatibility and the -Dgpu check of prebuilt images
    const cuda_kernels_test = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/cuda_kernels.zig"), .target = host }) }));
    b.step("test-cuda-kernels-host", "CUDA kernel catalog SASS profiles, native_fp and zero-fast-math check").dependOn(&cuda_kernels_test.step);
    step.dependOn(&cuda_kernels_test.step);
    for ([_][]const u8{ "zig/build/cuda_compiler.zig", "zig/build/check_product_fatbins.zig", "zig/product_gpu_test.zig" }) |root|
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path(root), .target = host }) })).step);
    // ReleaseSafe keeps every runtime check and takes seconds, not minutes (#2242).
    const cuda = runtime(b, host, .ReleaseSafe, &.{});
    @import("cuda_decode_feedback.zig").steps(b, step, cuda);
    @import("dspark16.zig").hostTests(b, build_options, step);
    b.step("test-nccl-version-host", "Shared NCCL minimum without a communicator or GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"NCCL minimum:"} })).step);
    // H3's library opens its checkpoint with mmap: not Windows
    if (host.result.os.tag != .windows) @import("h3_host.zig").targets(b, cuda, step);
    b.step("test-gradient-host", "Gradient bounds through real wrappers with recorded CUDA launches").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"train launch bounds:"} })).step);
    b.step("test-tp-id-host", "Bounded NCCL-ID TP fanout and independent wire controls without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"tp id coverage:"} })).step);
    @import("cuda_readback_host.zig").tests(b, cuda, step);
    b.step("test-cuda-tfq3-host", "CUDA TFQ3 resource ownership and format refusals without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{ "CUDA TFQ3:", "CUDA TFQ5:" } })).step);
    b.step("test-cuda-tfq5-host", "CUDA TFQ5 dense weight slicing and Split-K heuristics without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"CUDA TFQ5:"} })).step);
    b.step("test-cuda-tfq6-host", "CUDA TFQ6 format and MoE host checks").dependOn(
        &b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"CUDA TFQ v6:"} })).step,
    );
    const ergo_host = b.step("test-cuda-ergo-host", "Amazon-FMR/Ergo CUDA kernels, residual/router math, 2-proj TFQ5 MoE, and family config without devices");
    ergo_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{ "CUDA Ergo:", "CUDA TFQ5:" } })).step);
    ergo_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/ergo/serving_config.zig"), .target = host, .imports = &.{.{ .name = "config_fields", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/config_fields.zig"), .target = host }) }} }) })).step);
    step.dependOn(ergo_host);
    const many = b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"qmmf many:"} }));
    b.step("test-qmmf-many-host", "Grouped NVFP4 tile ownership and compatibility without a GPU").dependOn(&many.step);
    @import("qwen_prompt_stages2.zig").host(b, cuda);
    step.dependOn(&many.step);
    const runtime_host = b.step("test-runtime-host", "Shared CUDA runtime and graph host regressions");
    runtime_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda })).step);
    // Keep core/cuda/lanes ReleaseSafe (#2242); fast family/living/vision host tests compile in debug.
    const mods = familyWith(b, host, .ReleaseSafe, .debug, cuda, draft_ids);
    @import("ernie5_5_cuda.zig").host(b, cuda, mods.core, mods.lanes, step);
    @import("muse_glimmer_cuda.zig").host(b, host, cuda, mods.core, mods.lanes, step);
    exlr8_build.cudaContractHost(b, host, cuda, mods.core);
    const tfq3_loader = b.createModule(.{
        .root_source_file = b.path("zig/src/families/flashnext/cuda_tfq3.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    });
    const tfq3_host = b.createModule(.{
        .root_source_file = b.path("zig/cuda_tfq3_host.zig"),
        .target = host,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 } },
    });
    tfq3_host.addImport("flashnext_tfq3", tfq3_loader);
    b.top_level_steps.get("test-cuda-tfq3-host").?.step.dependOn(&b.addRunArtifact(b.addTest(.{
        .root_module = tfq3_host,
        .filters = &.{"CUDA TFQ3 host:"},
    })).step);
    const many_stress = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_qmmf_many.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const many_stress_run = b.addRunArtifact(b.addTest(.{ .root_module = many_stress, .filters = &.{"qmmf many stress:"} }));
    many.step.dependOn(&many_stress_run.step);
    @import("cuda_checkpoint_cache_host.zig").steps(b, step);
    b.step("test-lfm2-load-host", "LFM2 decision model metadata and load ownership without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lfm2Module(b, host, .debug, cuda, mods.core) })).step);
    engines_build.qwen3HostTest(b, engines_build.qwen3Module(b, host, .debug, cuda, mods.core, mods.lanes, mods.api), step);
    const omni_slide = b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{"Omni learner:"} }));
    const omni_slide_step = b.step("test-omni-slide-host", "Omni learner registration, widths and scoped tensors without devices");
    omni_slide_step.dependOn(&omni_slide.step);
    const slide_adapter = b.createModule(.{ .root_source_file = b.path("zig/src/native/slide_adapter.zig"), .target = host, .link_libc = true, .imports = &.{.{ .name = "engine_api", .module = mods.api }} });
    const omni_untaught = b.createModule(.{ .root_source_file = b.path("zig/omni_slide_host.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "nemotron", .module = mods.nemotron }, .{ .name = "slide_adapter", .module = slide_adapter } } });
    omni_slide_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = omni_untaught, .filters = &.{"Omni learner:"} })).step);
    step.dependOn(&omni_slide.step);
    const flashnext_host = flashnextModule(b, host, .debug, cuda, mods.core, mods.lanes, mods.qwen_vision, mods.api);
    const skip_drafts = b.step("test-drafter-skip-cuda-host", "Counted shared draft skips without devices");
    for ([_]*std.Build.Module{ mods.nemotron, mods.qwen35, flashnext_host }) |m| skip_drafts.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"zero grant:"} })).step);
    b.step("test-flashnext-lane-prices-host", "Flash Next lane prices: off by default the parent's facts; measured tables, cache and plans").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext_host, .filters = &.{ "lane prices:", "measured prices reach", "no measured prices", "a zero, negative", "shared lane policy:", "mock driver:", "measured lane prices keep", "identity words:", "loaded forms:", "tfq digest:" } })).step);
    @import("qmmf_prompt_host.zig").steps(b, cuda, mods.core, step);
    @import("qwen_contract.zig").host(b, mods.core, step);
    @import("contract_shard_host.zig").host(b, mods.core, step);
    @import("qwen_vision_weights_host.zig").host(b, mods.core, mods.qwen_vision, step);
    @import("inc4_host.zig").round(b, cuda, mods.core);
    @import("inc4_host.zig").rows(b, cuda, mods.core);
    b.step("test-grammar-time-host", "Host grammar times and unchanged masks without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.lanes, .filters = &.{"grammar timing:"} })).step);
    b.step("test-grammar-parallel-host", "Byte-exact parallel grammar windows and failure controls without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.lanes, .filters = &.{"grammar parallel:"} })).step);
    @import("living_dense.zig").host(b, cuda, mods.qwen35, draft_ids, runtime, family, kernels.len);
    @import("cuda_family_host.zig").steps(b, cuda, mods, step);
    const exl3_host = b.step("test-exl3-cuda-host", "EXL3 loader and CUDA host regressions without a GPU");
    const exl3_compile = b.addObject(.{ .name = "exl3_host_compile", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/exl3_compile.zig"),
        .target = host,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) });
    step.dependOn(&exl3_compile.step);
    exl3_host.dependOn(&exl3_compile.step);
    for ([_]*std.Build.Module{ cuda, mods.core }) |m| {
        exl3_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    }
    _ = @import("shard_helper.zig").attach(b, step, b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_arch_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } }) }), 4);
    // targets makes this step with the runner's imports; macOS calls no targets, so it has none
    if (b.top_level_steps.get("test-ernie5_5-contract-host")) |t| step.dependOn(&t.step);
    if (b.top_level_steps.get("test-ernie5_5-cuda-host")) |t| step.dependOn(&t.step);
    if (b.top_level_steps.get("test-kolibri-ids-host")) |t| step.dependOn(&t.step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/moss_image/cuda.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } }) })).step);
    @import("flashnext_pdl_host.zig").steps(b, flashnext_host, step);
    @import("flashnext_glue_host.zig").steps(b, cuda, mods.core, flashnext_host, step);
    @import("flashnext_scoring_host.zig").steps(b, cuda, mods.core, mods.lanes, flashnext_host, step);
    @import("flashnext_qwen4_config_host.zig").steps(b, flashnext_host, step);
    b.step("test-pocket-device-host", "Actual pocket device hooks under CUDA ABI failures, and the row scales a served pass hands them").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext_host, .filters = &.{ "Learning persistence:", "Living Weights serving:" } })).step);
    const train_readout = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_train_readout_test.zig"), .target = host, .link_libc = true });
    var train_readout_imports = flashnext_host.import_table.iterator();
    while (train_readout_imports.next()) |e| train_readout.addImport(e.key_ptr.*, e.value_ptr.*);
    const train_readout_step = b.step("test-flashnext-train-readout-host", "Flash Next's trainer scratch holds a full pass's kept read-out, without a GPU");
    train_readout_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = train_readout })).step);
    step.dependOn(train_readout_step);
    b.step("test-flashnext-readout-fused-host", "The fused read-out's down tile choice and its refusals by name, without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = flashnext_host, .filters = &.{"fused read-out:"} })).step);
    b.step("test-living-host", "Family-neutral learner, saved form and commit gate on host").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.living })).step);
    const folded = b.createModule(.{ .root_source_file = b.path("zig/src/living/memory/memory.zig"), .target = host, .optimize = test_optimize, .link_libc = true });
    b.step("test-living-memory-host", "The folded-memory bank's teach, load, journal and deletes on the host").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = folded })).step);
    const shard_tests = b.createModule(.{ .root_source_file = b.path("zig/src/living_shards_test.zig"), .target = host, .optimize = .debug, .link_libc = true });
    shard_tests.addImport("living", mods.living);
    b.step("test-living-shards-host", "Quantized save and reopen through actual shard writer").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = shard_tests })).step);
    @import("cuda_contract_host.zig").steps(b, host, cuda, mods, step);
    @import("cuda_int4_host.zig").steps(b, host, cuda, mods.core);
    @import("route_topk_host.zig").steps(b, step, cuda);
    @import("experts_nan_host.zig").steps(b, step);
    @import("glm_swiglu_nan_host.zig").steps(b, step);
    @import("cuda_fitq_host.zig").steps(b, host, cuda, mods.core);
    const bolt = b.step("test-bolt-host", "Nemotron Bolt and shared lane host contracts");
    const cuda_target = b.resolveTargetQuery(.{ .cpu_arch = host.result.cpu.arch, .os_tag = .linux, .abi = .gnu });
    const check_cuda = runtime(b, cuda_target, .debug, &.{});
    const check_mods = family(b, cuda_target, .debug, check_cuda, draft_ids);
    const check_flashnext = flashnextModule(b, cuda_target, .debug, check_cuda, check_mods.core, check_mods.lanes, check_mods.qwen_vision, check_mods.api);
    @import("cuda_census.zig").steps(b, cuda_target, check_cuda, check_mods.qwen35, check_mods.core, check_mods.lanes, check_flashnext);
    const compile_bolt = b.addObject(.{ .name = "bolt_host_compile", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/bolt_compile.zig"),
        .target = cuda_target,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = check_cuda }, .{ .name = "nemotron", .module = check_mods.nemotron } },
    }) });
    bolt.dependOn(&compile_bolt.step);
    step.dependOn(&compile_bolt.step);
    for ([_]*std.Build.Module{ mods.nemotron, mods.lanes, mods.radio }) |m|
        bolt.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    const video_step = b.step("test-omni-video-host", "Actual RADIO and Bolt video boundaries without a GPU or decoder library");
    const video_filter = b.option([]const u8, "omni-video-filter", "One Omni video regression");
    for ([_]*std.Build.Module{ mods.nemotron, mods.radio }) |m| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = if (video_filter) |f| &.{f} else &.{} }));
        run.has_side_effects = true;
        video_step.dependOn(&run.step);
    }
    const drama3 = @import("drama3_host.zig").hostTests(b, step, cuda, mods.core);
    const native_modules = engines(b, host, test_optimize, cuda, mods.core, mods.lanes, mods.nemotron, mods.heat, mods.qwen35, mods.qwen_vision);
    @import("zonos3.zig").hostTests(b, step, cuda, mods.core, mods.lanes, native_modules.api);
    b.step("test-qwen-grants-host", "Qwen MTP head-cost and copy grants without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"shared head costs:"} })).step);
    b.step("test-nemotron-grants-host", "Nemotron shared head-cost and copy grants without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{"Nemotron shared prices:"} })).step);
    b.step("test-nemotron-cuda-steps-host", "Nemotron CUDA's stepped prompt pass on the lanes, stopped before GPU work").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{"nemotron cuda steps:"} })).step);
    b.step("test-nemotron-wide-walk-host", "A 32-row Nemotron wide round through every row limit, without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{ "wide round walk:", "wide rounds:" } })).step);
    b.step("test-nemotron-scorer-leak-host", "The host-scorer's repeated-hold leak discipline without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{"score holds up under repeated holds"} })).step);
    @import("rows_host.zig").tests(b, native_modules.api, step);
    const native = native_modules.engines;
    b.step("test-metal-idle-residency-cuda-host", "Native CUDA injected idle hold and verify-sink startup refusals without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{ "metal idle hold startup:", "verify sink startup:" } })).step);
    const qwen4_factory = b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"isQwen4 routes 35B"} }));
    b.step("test-qwen4-cuda-factory-host", "Qwen4 serving factory ownership for 35B quant packs without devices").dependOn(&qwen4_factory.step);
    step.dependOn(&qwen4_factory.step);
    b.step("test-cuda-product-dispatch-host", "CUDA pipeline and selected product refusals without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"cuda pipeline dispatch:"} })).step);
    b.step("test-inkling2-cuda-capabilities-host", "Inkling grammar offer through the native host and server engine info").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"Inkling grammar capability:"} })).step);
    const inkling_dflash2 = b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{ "Inkling 2 Mini admits", "CUDA DFlash2 target compatibility" } }));
    b.step("test-inkling2-dflash2-host", "Inkling DFlash2 admission and loop-visit compatibility without devices").dependOn(&inkling_dflash2.step);
    b.step("test-glm-live-half-admission-host", "GLM disk admission with whole or live-half KDA images").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"GLM keeps its prompt states on disk"} })).step);
    const prompt_rows = b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{ "CUDA startup:", "Qwen prompt rows:", "slide admission: cuda" } }));
    prompt_rows.has_side_effects = true;
    b.step("test-qwen35-prompt-rows-host", "Loaded Qwen prompt rows and unchanged planned cache behavior without devices").dependOn(&prompt_rows.step);
    const pool_after_warmup = b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"CUDA pool after warmup:"} }));
    pool_after_warmup.has_side_effects = true;
    b.step("test-cuda-pool-after-warmup-host", "CUDA pool sizing, empty arena ownership and calibration without devices").dependOn(&pool_after_warmup.step);
    b.step("test-glm-warm-policy-host", "Per-family quiet delays and request-start warm admission").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"GLM warm turns:"} })).step);
    b.step("test-cuda-cache-budget-host", "CUDA cache defaults after stream sizing without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"CUDA cache default"} })).step);
    b.step("test-draft-cuda-host", "CUDA draft source metadata without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"draft sources:"} })).step);
    b.step("test-cuda-proposal-host", "CUDA planned-proposal forwarding without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{ "CUDA host preserves the calibrated proposal service identity", "each forwarded entry calls the family's entry of the same name, once" } })).step);
    @import("cuda_family_host.zig").registerCopyFamilies(b, native, step);
    const copies = b.step("test-nemotron-copies-host", "Nemotron CUDA copy gates and plain equality without devices");
    copies.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"Nemotron copies:"} })).step);
    {
        const rt = runtime(b, host, .fast, &.{});
        const fs = family(b, host, .fast, rt, draft_ids);
        const m = engines(b, host, .fast, rt, fs.core, fs.lanes, fs.nemotron, fs.heat, fs.qwen35, fs.qwen_vision).engines;
        copies.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Nemotron copies:"} })).step);
    }
    @import("cuda_fault_host.zig").steps(b, cuda, flashnext_host, native);
    @import("cuda_sm_host.zig").steps(b, native_modules.api, step);
    @import("release_cuda_refusal.zig").tests(b, step, native_modules.api, mods.nemotron, mods.qwen35);
    @import("qwen_cost_open.zig").tests(b, mods, native_modules, step);
    const windows_port = @import("windows_host.zig").steps(b, cuda, native_modules.api, all, test_optimize);
    @import("locate_host.zig").cudaTests(b, mods.nemotron, step);
    const adapter_tests = b.createModule(.{ .root_source_file = b.path("zig/src/native/slide_adapter_test.zig"), .target = host, .link_libc = true, .imports = &.{.{ .name = "engine_api", .module = native_modules.api }} });
    b.step("test-slide-cuda-host", "Unsupported CUDA learning refuses before device or checkpoint access").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"slide admission:"} })).step);
    @import("uocr_cuda.zig").hostTests(b, native);
    @import("qwen4_ple_populate_host.zig").steps(b, native);
    const produce_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_produce.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{
        .{ .name = "engine_api", .module = native_modules.api },
        .{ .name = "fabric", .module = native_modules.fabric },
        .{ .name = "lanes", .module = mods.lanes },
        .{ .name = "qwen35", .module = mods.qwen35 },
        .{ .name = "core", .module = mods.core },
    } }), .filters = &.{"cuda_produce:"} }));
    b.step("test-cuda-produce-host", "Producer checkpoint binding, TFQ3 refusal and A->B->A controls without a GPU").dependOn(&produce_tests.step);
    step.dependOn(&produce_tests.step);
    b.step("test-slide-adapter-host", "Slide adapter: initial learner progress, and --slide's startup refusals").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = adapter_tests })).step);
    @import("drama3_host.zig").native(b, step, drama3, mods.core, native_modules.api, cuda, "drama_cuda_native_host");
    @import("drama3_host.zig").plan(b, drama3, mods.core, native_modules.api, cuda);
    @import("drama3_host.zig").metal(b, mods.core, native_modules.api);
    @import("drama3_host.zig").bindings(b, step, drama3);
    const safety = b.step("test-kv-safety-host", "Actual native KV startup budget and paged constructors under allocation/completion faults");
    for ([_]*std.Build.Module{ native, mods.nemotron, mods.qwen35 }) |m| safety.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"kv safety:"} })).step);
    b.step("test-cache-capacity-host", "Startup cache capacity facts and warnings without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"cache capacity:"} })).step);
    // MOSS-Image's stopped engine logs at err, which the test runner counts as a failure: this check runs it as an exe
    const moss_stopped = b.addExecutable(.{ .name = "moss-out-of-service-check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/native/moss_out_of_service_check.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "engine_api", .module = mods.api },
            .{ .name = "moss_image", .module = native.import_table.get("moss_image").? },
            .{ .name = "tokenizer", .module = native.import_table.get("tokenizer").? },
        },
    }) });
    const moss_stopped_run = b.addRunArtifact(moss_stopped);
    step.dependOn(&moss_stopped_run.step);
    b.step("test-moss-out-of-service", "MOSS-Image's stopped engine logs its reason at err, a bad LoRA fails its request alone, no GPU").dependOn(&moss_stopped_run.step);
    const page_native_run = b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{ "every entry the family", "each forwarded entry", "TF_KV_SHARE's adapter:", "GLM disk attach:" } }));
    b.step("test-page-disk-native-host", "Actual CUDA boundary forwarding, shared-page adapter and safe whole-image refusal").dependOn(&page_native_run.step);
    step.dependOn(&page_native_run.step);
    b.step("test-snap-fork-host", "CUDA prompt-cache rules: no fork marks unless a family sets snap_fork, its marks when it does").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"snap fork:"} })).step);
    b.step("test-snap-hooks-host", "CUDA prompt-cache hooks: a family's spare, trim and reuses reach the store").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"snap hooks:"} })).step);
    @import("disk_identity_host.zig").steps(b, native, step, host, mods.api, mods.core);
    @import("hy4_flash_fp8.zig").host(b, native.import_table.get("hy4_flash_fp8").?, step);
    @import("ernie5_5_cuda.zig").serveHost(b, native.import_table.get("ernie5_5_cuda").?, step);
    const merge_checks = b.step("test-kv-merge-host", "KV page integration with landed snapshot modes and budgets");
    for ([_]*std.Build.Module{ native, mods.nemotron }) |m| merge_checks.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"kv merge:"} })).step);
    const nemo_safety = b.step("test-nemotron-learning-host", "Actual Nemotron CUDA close, checked pocket reads and retry under fake driver failures");
    for ([_]*std.Build.Module{ native, mods.nemotron }) |m| nemo_safety.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Learner ownership:"} })).step);
    const load_check = b.step("test-bolt-load-host", "Bolt load destination and native-parent retention without a GPU");
    const load_filter = b.option([]const u8, "bolt-load-filter", "Select one load regression");
    const load_module = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_load_gpu.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "nemotron", .module = mods.nemotron } } });
    for ([_]*std.Build.Module{ load_module, mods.radio }) |m| {
        const check = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = if (load_filter) |f| &.{f} else &.{} }));
        check.has_side_effects = true;
        load_check.dependOn(&check.step);
    }
    const runtime_api = b.step("test-runtime-api", "Optional planner, prompt piece, proposer and halt API tests");
    _ = @import("shard_helper.zig").attach(b, runtime_api, b.addTest(.{ .root_module = native_modules.api }), 4);
    b.step("test-api-boundaries", "Runtime thread initialization failure regression").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.api, .filters = &.{"Failure boundaries:"} })).step);
    b.step("test-review-api", "Ownership rollback: ownership and final batching regressions").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native_modules.api, .filters = &.{"Ownership rollback:"} })).step);
    const check_native = nativeServer(b, cuda_target, .debug, check_cuda, check_mods.core, check_mods.lanes, check_mods.nemotron, check_mods.heat, check_mods.qwen35, check_mods.qwen_vision, check_mods.tokenizer, check_mods.living, build_options, false, null);
    b.step("check-native-cuda-host", "Compile the real native CUDA server without kernels or GPU execution").dependOn(&check_native.step);
    b.step("compile-config-server", "Compile the actual CUDA server config entry point without installing or running").dependOn(&check_native.step);
    const offer_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_vision_offer.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = native_modules.api }, .{ .name = "nemotron", .module = mods.nemotron }, .{ .name = "qwen35", .module = mods.qwen35 } } }), .filters = if (video_filter) |f| &.{f} else &.{} }));
    offer_tests.has_side_effects = true;
    video_step.dependOn(&offer_tests.step);
    const compile_modules = engines(b, cuda_target, .debug, check_cuda, check_mods.core, check_mods.lanes, check_mods.nemotron, check_mods.heat, check_mods.qwen35, check_mods.qwen_vision);
    @import("glm_family_host.zig").compile(b, cuda_target, check_cuda, check_mods, glmCuda);
    const open_object = b.addObject(.{ .name = "omni-video-native-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/omni_video_compile.zig"), .target = cuda_target, .link_libc = true, .imports = &.{.{ .name = "native", .module = compile_modules.engines }} }) });
    _ = open_object.getEmittedBin();
    b.step("compile-omni-video-host", "Compile actual native CUDA startup and offer for Linux without images or GPU execution").dependOn(&open_object.step);
    const startup = b.addObject(.{ .name = "modelopt-startup", .root_module = b.createModule(.{ .root_source_file = b.path("zig/modelopt_startup_compile.zig"), .target = cuda_target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "native", .module = compile_modules.engines }} }) });
    _ = startup.getEmittedBin();
    b.step("compile-modelopt-startup", "Compile actual native startup with test-only absent GPU images").dependOn(&startup.step);
    const flashnext_learn = b.addExecutable(.{ .name = "flashnext-learn-check", .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_learn_main.zig"), .target = cuda_target, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = check_cuda }, .{ .name = "flashnext", .module = check_flashnext } } }) });
    b.step("compile-flashnext-learn", "Compile the real trainer runner without executing it").dependOn(&flashnext_learn.step);
    @import("living_dense.zig").compile(b, cuda_target, check_cuda, check_mods.qwen35);
    @import("cuda_host_more.zig").steps(b, host, cuda, mods, native_modules, native, skip_drafts, windows_port, server_steps, build_options, step, test_optimize);
}
/// nvcc -fatbin with torch's flags, the kernel's own and one -gencode per SASS target, as the Python build passes them.
pub const fatbin = @import("cuda_fatbin.zig").fatbin;
/// Cross-build a release server, embedding the same fatbins on either host CPU.
pub fn distServer(b: *std.Build, target: std.Build.ResolvedTarget, draft_ids: *std.Build.Module, build_options: *std.Build.Step.Options, prebuilt: ?[]const u8) *std.Build.Step.Compile {
    return distServerAt(b, target, .fast, draft_ids, build_options, prebuilt);
}
/// Cross-build a dist server at `optimize` so compile-only checks skip release optimization passes.
pub fn distServerAt(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, draft_ids: *std.Build.Module, build_options: *std.Build.Step.Options, prebuilt: ?[]const u8) *std.Build.Step.Compile {
    var images: [kernels.len]?std.Build.LazyPath = @splat(null);
    const empty = b.addWriteFiles();
    if (prebuilt) |dir| for (kernels, &images) |k, *image| {
        image.* = @import("cuda_fatbin.zig").releaseImage(b, empty, dir, k, release_sms);
    };
    @import("muse_glimmer_cuda.zig").configure(b, null, null, prebuilt, release_sms, null, null);
    const cuda = @import("cuda_runtime.zig").runtimeWithTargets(b, target, optimize, if (prebuilt != null) &images else &.{}, null, release_sms);
    const mods = family(b, target, optimize, cuda, draft_ids);
    return nativeServer(b, target, optimize, cuda, mods.core, mods.lanes, mods.nemotron, mods.heat, mods.qwen35, mods.qwen_vision, mods.tokenizer, mods.living, build_options, false, null);
}
/// SASS targets every release fatbin holds: Ampere (sm_80, sm_86), Thor (sm_110), Blackwell (sm_120, sm_121).
pub const release_sms = "80,86,110,120,121";
/// Validate the complete named input set, including images unused by today's server, and each file's release profiles.
pub fn checkDistFatbins(b: *std.Build, dir: []const u8, privacy_tool: *std.Build.Step.Compile) *std.Build.Step {
    return @import("cuda_fatbin.zig").checkDistFatbins(b, dir, privacy_tool, release_sms);
}

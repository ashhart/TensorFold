const std = @import("std");
const engines_build = @import("cuda_engines.zig");
const flashnextModule = engines_build.flashnextModule;
const glmCuda = engines_build.glmCuda;
const lfm2Module = engines_build.lfm2Module;
const stagger = @import("cuda_runtime.zig").stagger;
const kolibri1Module = @import("kolibri.zig").module;
const checkpointCli = @import("cuda.zig").checkpointCli;

/// Remaining CUDA host registrations, called in their original order after native startup checks.
pub fn steps(b: *std.Build, host: std.Build.ResolvedTarget, cuda: *std.Build.Module, mods: anytype, native_modules: anytype, native: *std.Build.Module, skip_drafts: *std.Build.Step, windows_port: *std.Build.Step, server_steps: bool, build_options: *std.Build.Step.Options, step: *std.Build.Step, test_optimize: std.builtin.OptimizeMode) void {
    const config_metal = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/schedule_fake_metal.zig"), .target = host, .optimize = .ReleaseSafe, .link_libc = true });
    const config_sizes = b.createModule(.{
        .root_source_file = b.path("zig/config_size_host.zig"),
        .target = host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = mods.core },
            .{ .name = "lanes", .module = mods.lanes },
            .{ .name = "metal", .module = config_metal },
            .{ .name = "cuda", .module = cuda },
        },
    });
    const config_size_run = b.addRunArtifact(b.addTest(.{ .root_module = config_sizes, .filters = &.{"config size:"} }));
    const config_size_step = b.step("test-config-large-admission-host", "Nemotron native config admission above eight MiB without devices");
    config_size_step.dependOn(&config_size_run.step);
    step.dependOn(&config_size_run.step);
    @import("flashnext_carveout_host.zig").steps(b, flashnextModule(b, host, .debug, cuda, mods.core, mods.lanes, mods.qwen_vision, mods.api), native, step);
    const h3_checkpoint = b.createModule(.{ .root_source_file = b.path("zig/src/families/h3/checkpoint.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = @import("h3_host.zig").coreModule(b, host) }} });
    // the checkpoint maps its file with mmap: not Windows
    if (host.result.os.tag != .windows) step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = h3_checkpoint })).step);
    @import("pull_tests.zig").add(b, host, .debug, native_modules.engines, mods.core, step);
    b.step("test-cuda-experts-pair-host", "Paired NVFP4 prompt experts: B's rows and the split checked before any launch").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"experts pair:"} })).step);
    b.step("test-save-reopen-host", "Unresolved save through actual checkpoint admission").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.core, .filters = &.{"Save recovery:"} })).step);
    b.step("test-trainer-close-host", "Actual native close and real Flash Next trainer ownership sentinels").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"Save recovery:"} })).step);
    const template, const server_tests = @import("cuda_server_host.zig").steps(b, host, cuda, mods, native_modules, build_options, windows_port, step, server_steps, test_optimize);
    @import("living_policy_host.zig").steps(b, host, server_tests, mods.core, mods.living, native_modules.api, mods.nemotron, step);
    // the tokenizer's and chat template's own tests run here: no other test binary reaches them
    for ([_]*std.Build.Module{ cuda, mods.core, mods.lanes, mods.nemotron, mods.qwen35, mods.qwen_vision, flashnextModule(b, host, .debug, cuda, mods.core, mods.lanes, mods.qwen_vision, mods.api), lfm2Module(b, host, .debug, cuda, mods.core), mods.radio, mods.nemo_audio, mods.heat, mods.tokenizer, template, native_modules.api, native, stagger(b, host, .debug) }) |m| {
        // The native root compiles every family's open, including Muse's POSIX TP session.
        if (host.result.os.tag == .windows and m == native) continue;
        if (m == native_modules.api or m == native) {
            _ = @import("shard_helper.zig").attach(b, step, b.addTest(.{ .root_module = m }), 4);
        } else {
            step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
        }
    }
    const selected = b.option([]const u8, "modelopt-host-filter", "One portable ModelOpt regression") orelse "modelopt host:";
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{selected} }));
    run.has_side_effects = true;
    b.step("test-modelopt-host", "Actual Nemotron scratch and CUDA launch records without GPU execution").dependOn(&run.step);
    // the contract's attention reference (tests/cuda/contract_attn.zig): its allocations under failure
    const attn_ref = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_attn.zig"), .target = host, .optimize = .debug, .imports = &.{.{ .name = "core", .module = mods.core }} });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = attn_ref })).step);
    const diff_mod = @import("diffusion_cuda.zig").module(b, host, .debug, cuda);
    const qi_host = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen_image/cuda.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = mods.core },
            .{ .name = "tokenizer", .module = mods.tokenizer },
            .{ .name = "diffusion_cuda", .module = diff_mod },
        },
    });
    const id46_host = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ideogram46/cuda.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = mods.core },
            .{ .name = "tokenizer", .module = mods.tokenizer },
            .{ .name = "diffusion_cuda", .module = diff_mod },
        },
    });
    const diff_scratch = b.createModule(.{
        .root_source_file = b.path("zig/tests/diffusion_scratch.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "diffusion_cuda", .module = diff_mod },
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = mods.core },
            .{ .name = "qwen_image", .module = qi_host },
            .{ .name = "ideogram46", .module = id46_host },
        },
    });
    const diff_scratch_run = b.addRunArtifact(b.addTest(.{ .root_module = diff_scratch }));
    step.dependOn(&diff_scratch_run.step);
    const diff_scratch_step = b.step("test-diffusion-scratch-host", "Diffusion transactional scratch, capacity, Blackwell guard, and checked numerical gates");
    diff_scratch_step.dependOn(&diff_scratch_run.step);
    if (host.result.os.tag != .windows) {
        const diff_cancel_run = b.addRunArtifact(b.addTest(.{
            .root_module = native,
            .filters = &.{ "qwen_image host:", "ideogram46 host:", "ideogram46 logit-normal" },
        }));
        diff_scratch_step.dependOn(&diff_cancel_run.step);
        b.step("test-diffusion-image-host", "Qwen-Image-2.1 and Ideogram 4.6 serving host cancellation and schedule contracts without a GPU").dependOn(&diff_cancel_run.step);
    }
    const glm = glmCuda(b, host, .debug, cuda, mods.core, mods.lanes, mods.heat, mods.api);
    b.step("test-glm-grants-host", "GLM CUDA head-cost policy without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"shared head costs:"} })).step);
    skip_drafts.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"zero grant:"} })).step);
    @import("glm_family_host.zig").steps(b, cuda, glm, mods, step);
    const prefill_exact = b.step("test-glm-prefill-exact-host", "GLM exact prefill dead-work and launch regressions without a GPU");
    prefill_exact.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"prefill exact:"} })).step);
    const embedding = b.step("test-glm-embedding-host", "GLM checkpoint and token-ID embedding boundaries without a GPU");
    embedding.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM embedding:"} })).step);
    embedding.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"GLM embedding:"} })).step);
    step.dependOn(embedding);
    step.dependOn(prefill_exact);
    const q4_pdl = b.createModule(.{ .root_source_file = b.path("zig/glm_q4_pdl_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "cuda", .module = cuda } } });
    const q4_pdl_run = b.addRunArtifact(b.addTest(.{ .root_module = q4_pdl }));
    b.step("test-glm-q4-pdl-host", "GLM Q4 draft-head launch honors TF_GLM_PDL without a GPU").dependOn(&q4_pdl_run.step);
    step.dependOn(&q4_pdl_run.step);
    engines_build.lingHost(b, host, cuda, mods.core, mods.lanes, glm, mods.qwen_vision, step);
    @import("kolibri.zig").host(b, kolibri1Module(b, host, .debug, cuda, mods.core, mods.lanes), native_modules.api, step);
    const gemma = @import("gemma4_cuda.zig").module(b, host, .debug, cuda, mods.core, mods.lanes, native_modules.api);
    b.step("test-gemma-grants-host", "Gemma assistant and DFlash head-cost grants without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gemma, .filters = &.{"shared head costs:"} })).step);
    @import("gemma4_cuda.zig").host(b, gemma, step);
    @import("gemma4_shared_host.zig").host(b, cuda, mods.core, mods.lanes, mods.api, gemma, step);
    skip_drafts.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gemma, .filters = &.{"zero grant:"} })).step);
    @import("cuda_small_hosts.zig").steps(b, host, cuda, mods.core, mods.lanes, step);
    @import("glm_contracts.zig").tests(b, glm, mods.lanes, cuda, mods.core);
    // the shares a GLM-5.3-Flash rank takes (cluster/canon.zig against the Python family's)
    const shares = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/canon_glm_test.zig"), .target = host, .optimize = .debug });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = shares })).step);
    // the mesh layer's groups, shard declarations and reduction contracts
    const mesh = @import("mesh.zig").module(b, host, .debug, @import("cuda_engines.zig").canonModule(b, host, .debug));
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mesh })).step);
    // the tool-call parser's tests, run beside the server's on Macs: the GLM calls the CUDA port serves
    const parse_tests = b.createModule(.{ .root_source_file = b.path("zig/src/server/tool_parse_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = native_modules.api }, .{ .name = "tokenizer", .module = mods.tokenizer }, .{ .name = "template", .module = template } } });
    _ = @import("server.zig").addTo(b, parse_tests, host, .debug);
    @import("server.zig").toolHostTests(b, parse_tests, server_tests, step);
    // MiniMax-M3 blocks: the parser's tests again in ReleaseSafe, and the server's that rewrite or stream them
    const parse_safe = b.createModule(.{ .root_source_file = b.path("zig/src/server/tool_parse_test.zig"), .target = host, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = native_modules.api }, .{ .name = "tokenizer", .module = mods.tokenizer }, .{ .name = "template", .module = template } } });
    _ = @import("server.zig").addTo(b, parse_safe, host, .ReleaseSafe);
    @import("server.zig").testImports(b, parse_safe, host, .ReleaseSafe);
    const minimax = b.step("test-tool-minimax-host", "MiniMax-M3 blocks whose values hold their own tags, whole and streamed, Debug and ReleaseSafe");
    for ([_]*std.Build.Module{ parse_tests, parse_safe }) |m| minimax.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"MiniMax"} })).step);
    minimax.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{ "tool_minimax:", "tool conformance:", "thinking tail:", "tool text values:" } })).step);
    // Living Weights: the family-neutral learner, then the pocket in each family's shards over the core's shard files
    const living_run = b.addRunArtifact(b.addTest(.{ .root_module = mods.living }));
    const shards = b.createModule(.{ .root_source_file = b.path("zig/src/living_shards_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "living", .module = mods.living }} });
    const shards_run = b.addRunArtifact(b.addTest(.{ .root_module = shards }));
    step.dependOn(&living_run.step);
    step.dependOn(&shards_run.step);
    const living_step = b.step("test-living", "Living Weights' learner and the pocket in each family's shards, on the host");
    living_step.dependOn(&living_run.step);
    living_step.dependOn(&shards_run.step);
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cuda_main.zig"), .target = host, .optimize = test_optimize, .link_libc = true });
    cli.addImport("cuda", cuda);
    cli.addImport("core", mods.core);
    cli.addImport("lanes", mods.lanes);
    cli.addImport("nemotron", mods.nemotron);
    cli.addImport("native_engines", native_modules.engines);
    cli.addOptions("build_options", build_options);
    const checkpoint_cli = checkpointCli(b, host, test_optimize, false, native_modules.engines, mods.core);
    cli.addImport("checkpoint_cli", checkpoint_cli);
    cli.addImport("server_start", @import("server.zig").startModule(b, host, test_optimize, checkpoint_cli, native_modules.api, mods.core, @import("server.zig").json(b, host, test_optimize)));
    const memory_cli = checkpointCli(b, host, test_optimize, false, native_modules.engines, mods.core);
    memory_cli.root_source_file = b.path("zig/src/cli/tests.zig");
    const hub_revisions = b.step("test-hub-revisions-host", "CLI info and server cache revisions without devices or downloads");
    hub_revisions.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{ "hub.test.", "info.test." } })).step);
    hub_revisions.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"hub.test."} })).step);
    step.dependOn(hub_revisions);
    b.step("test-mapped-reports-host", "Shared mapped byte count preserves checkpoint report sizes").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{ "resident bytes:", "info names a Qwen4 pack" } })).step);
    b.step("test-cli-memory-host", "Actual checkpoint info memory tests without device or shader producers").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{ "info prints family", "Hexagon info", "issue 934:", "plan" } })).step);
    const tfq3_run = b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{"tfq3"} }));
    const conversion_run = b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{"conversion pull:"} }));
    b.step("test-pull-conversion-host", "Conversion config admission and symbolic revision publication without HTTP").dependOn(&conversion_run.step);
    b.step("test-tfq3-host", "TFQ3 CLI parsing, native encoding, safety and shard inspection on the host").dependOn(&tfq3_run.step);
    const scope = b.createModule(.{ .root_source_file = b.path("zig/tfq3_scope_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "glm", .module = glm } } });
    b.step("test-tfq3-scope-host", "Generic Qwen admission and GLM-only nonmoe row-sign policy").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = scope, .filters = &.{"TFQ3 scope:"} })).step);
    const signs = b.step("test-tfq3-row-signs-host", "TFQ3 declarations, pre-upload refusals, encoding and reporting without devices");
    const admission_metal = b.createModule(.{ .root_source_file = b.path("zig/tfq3_admission_metal.zig"), .target = host });
    const admission = b.createModule(.{ .root_source_file = b.path("zig/tfq3_admission_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "metal", .module = admission_metal }} });
    admission.addImport("engine_api", native_modules.api);
    admission.addImport("flashnext_memory", b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/load_memory.zig"), .target = host }));
    signs.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = admission, .filters = &.{"TFQ3 row signs:"} })).step);
    const caps = b.createModule(.{ .root_source_file = b.path("zig/src/server/cli_capabilities.zig"), .target = host, .optimize = .debug, .link_libc = true });
    for (server_tests.import_table.keys(), server_tests.import_table.values()) |name, module| caps.addImport(name, module);
    for ([_]*std.Build.Module{ memory_cli, cuda, caps, b.createModule(.{ .root_source_file = b.path("zig/src/core/tfq3_format.zig"), .target = host }) }) |m| signs.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"TFQ3 row signs:"} })).step);
    b.step("test-info-config", "Info shares the checkpoint config reader and diagnostics").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{"issue 934:"} })).step);
    b.step("test-info-start-host", "Info prices omitted and automatic parallel exactly as serve requests them").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{ "info --context", "info prices a Qwen3.8-27B" } })).step);
    const cli_run = b.addRunArtifact(b.addTest(.{ .root_module = cli }));
    const cli_feedback = b.addRunArtifact(b.addTest(.{ .root_module = cli, .filters = &.{"the decode feedback switch"} }));
    if (b.top_level_steps.get("test-cuda-decode-feedback-host")) |feedback| feedback.step.dependOn(&cli_feedback.step);
    const models_cli = checkpointCli(b, host, test_optimize, false, native_modules.engines, mods.core);
    models_cli.root_source_file = b.path("zig/src/cli/models.zig");
    const models_run = b.addRunArtifact(b.addTest(.{ .root_module = models_cli }));
    b.step("test-models-host", "Model catalog, human table and JSON without devices").dependOn(&models_run.step);
    const cli_step = b.step("test-cli-host", "Checkpoint CLI parsing and CUDA start dispatch without devices");
    @import("oom_score.zig").tests(b, server_tests, cli_step);
    const admission_cli = checkpointCli(b, host, test_optimize, false, native_modules.engines, mods.core);
    admission_cli.root_source_file = b.path("zig/src/cli/pipeline_admission_test.zig");
    admission_cli.addImport("flashnext_memory", b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/load_memory.zig"), .target = host }));
    const admission_run = b.addRunArtifact(b.addTest(.{ .root_module = admission_cli }));
    const admission_step = b.step("test-cli-admission-host", "Diffusers admission through pull, info and models on synthetic trees");
    admission_step.dependOn(&admission_run.step);
    cli_step.dependOn(&admission_run.step);
    step.dependOn(&admission_run.step);
    // the registry gate also runs the CLI admission tests, so Linux and Windows CI always execute them
    if (b.top_level_steps.get("test-pipeline-registry-host")) |reg| reg.step.dependOn(&admission_run.step);
    cli_step.dependOn(&cli_run.step);
    cli_step.dependOn(&models_run.step);
    const dispatch_cli = checkpointCli(b, host, test_optimize, false, native_modules.engines, mods.core);
    dispatch_cli.root_source_file = b.path("zig/src/cli/cli_dispatch_test.zig");
    const dispatch_run = b.addRunArtifact(b.addTest(.{ .root_module = dispatch_cli }));
    b.step("test-cli-dispatch-host", "CLI subcommand dispatch for doctor, update, cluster wizard, and run").dependOn(&dispatch_run.step);
    cli_step.dependOn(&dispatch_run.step);
    step.dependOn(&dispatch_run.step);
    const ux_cli = checkpointCli(b, host, .debug, false, native_modules.engines, mods.core);
    ux_cli.root_source_file = b.path("zig/src/cli/cli_wiring_ux_test.zig");
    const ux_run = b.addRunArtifact(b.addTest(.{ .root_module = ux_cli }));
    b.step("test-cli-wiring-ux-host", "Interactive picker, refusal hints, fit recommend, and auto serve defaults CLI wiring").dependOn(&ux_run.step);
    cli_step.dependOn(&ux_run.step);
    step.dependOn(&ux_run.step);
    const cli_ops = b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{ "subnet matcher", "capped exponential backoff", "transient carrier drop", "authoritative hardware identity", "MTU minimum", "permanent config mismatches", "OS remediation hints", "renderDecision", "top CLI:", "top HUD:" } }));
    b.step("test-cli-ops-host", "CLI cluster reconnect diagnostics and top HUD host tests without devices").dependOn(&cli_ops.step);
    cli_step.dependOn(&cli_ops.step);
    step.dependOn(&cli_ops.step);
    const loop_cli = b.addRunArtifact(b.addTest(.{ .root_module = server_tests, .filters = &.{"--loop-cd-"} }));
    b.step("test-flashnext-loop-cli-host", "LoopCD flag parsing and request forwarding without devices").dependOn(&loop_cli.step);
    cli_step.dependOn(&loop_cli.step);
    step.dependOn(&cli_run.step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{"plan"} })).step); // plan's verdict tests in the plain `zig build test` gate
    @import("jacobian_lens_record_host.zig").steps(b, host, cuda, mods, native, server_tests, test_optimize);
}

/// Explicit model diagnostics; these tools do not qualify a checkpoint merely by compiling.
pub fn flashnextChecks(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, qwen_vision: *std.Build.Module, api: *std.Build.Module, opts: @import("options.zig").Cuda) void {
    const flashnext = flashnextModule(b, target, optimize, cuda, core, lanes, qwen_vision, api);
    // not installed: one embedding row through the captured _embed cubin
    const embed_check = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_embed_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    embed_check.addImport("cuda", cuda);
    embed_check.addImport("core", core);
    embed_check.addImport("flashnext", flashnext);
    const embed_run = b.addRunArtifact(b.addExecutable(.{ .name = "flashnext-embed", .root_module = embed_check }));
    const embed_model = opts.flashnext_model;
    const embed_kernels = opts.flashnext_kernels;
    const embed_token = opts.flashnext_token;
    if (embed_model != null and embed_kernels != null) embed_run.addArgs(&.{ embed_model.?, embed_kernels.?, embed_token });
    b.step("flashnext-embed", "Upload the Flash Next embedding table and run _embed for one token").dependOn(&embed_run.step);
    const prompt_check = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_prompt_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    prompt_check.addImport("cuda", cuda);
    prompt_check.addImport("core", core);
    prompt_check.addImport("flashnext", flashnext);
    const prompt_run = b.addRunArtifact(b.addExecutable(.{ .name = "flashnext-prompt", .root_module = prompt_check }));
    const prompt_ids = opts.flashnext_ids;
    const prompt_count = opts.flashnext_count;
    if (embed_model != null and embed_kernels != null and prompt_ids != null) prompt_run.addArgs(&.{ embed_model.?, embed_kernels.?, prompt_ids.?, prompt_count });
    b.step("flashnext-prompt", "Run one Flash Next prompt on the captured CUDA kernels").dependOn(&prompt_run.step);
    // not installed: our own glue against a captured set on one loaded engine (scores of every prompt row, replies)
    const compare_check = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_compare_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    compare_check.addImport("cuda", cuda);
    compare_check.addImport("flashnext", flashnext);
    const compare_run = b.addRunArtifact(b.addExecutable(.{ .name = "flashnext-compare", .root_module = compare_check }));
    if (embed_model != null and embed_kernels != null and prompt_ids != null) compare_run.addArgs(&.{ embed_model.?, embed_kernels.?, prompt_ids.? });
    b.step("flashnext-compare", "Our Flash Next glue against a captured set: every prompt row's scores, perplexity, greedy replies").dependOn(&compare_run.step);
    // not installed: the native block selection against Triton's lists (capture_sparse.sh's fixtures)
    const select_check = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_select_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    select_check.addImport("cuda", cuda);
    const select_run = b.addRunArtifact(b.addExecutable(.{ .name = "flashnext-select", .root_module = select_check }));
    if (opts.flashnext_fixtures) |dir| select_run.addArgs(&.{dir});
    b.step("flashnext-select", "fn_qsa_select against Triton's _select / _select_tiles lists on captured score rows").dependOn(&select_run.step);
    const learn_check = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_learn_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    learn_check.addImport("cuda", cuda);
    learn_check.addImport("flashnext", flashnext);
    const learn_exe = b.addExecutable(.{ .name = "flashnext-learn", .root_module = learn_check });
    const learn_run = b.addRunArtifact(learn_exe);
    if (embed_model != null and prompt_ids != null) learn_run.addArgs(&.{ embed_model.?, prompt_ids.? });
    b.step("flashnext-learn", "Trainer forward identity and all-path finite-difference gates").dependOn(&learn_run.step);
}

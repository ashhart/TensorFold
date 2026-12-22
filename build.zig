const metal_build = @import("zig/build/metal_targets.zig");
const std = @import("std");
const glm_expiry_build = @import("zig/build/glm_expiry.zig");
const builtin = @import("builtin");
const cuda_build = @import("zig/build/cuda.zig");
const dist_build = @import("zig/build/dist.zig");
const qwen27_build = @import("zig/build/qwen27.zig");
const core_checks = @import("zig/build/core_checks.zig");
const glm_checks = @import("zig/build/glm_checks.zig");
const merge_build = @import("zig/build/merge.zig");
const flashnext_checks = @import("zig/build/flashnext_checks.zig");
const hip_build = @import("zig/build/hip.zig");
const vulkan_build = @import("zig/build/vulkan.zig");
const xpu_build = @import("zig/build/xpu.zig");
const grammar_build = @import("zig/build/grammar.zig");
const counters_build = @import("zig/build/metal_counters.zig");
const exl3_build = @import("zig/build/exl3.zig");
const exlr8_build = @import("zig/build/exlr8.zig");
const server_build = @import("zig/build/server.zig");
const golden_build = @import("zig/build/golden.zig");
const contract_build = @import("zig/build/kernel_contract.zig");
const video_build = @import("zig/build/video.zig");
const sys_build = @import("zig/build/sys.zig");

comptime {
    const required = std.mem.trim(u8, @embedFile(".zig-version"), "\r\n");
    if (!std.mem.eql(u8, builtin.zig_version_string, required))
        @compileError("TensorFold's Zig engine requires Zig " ++ required);
}

const metal_lists = @import("zig/build/metal_source_lists.zig");
const kernels = metal_lists.kernels;
const generated = metal_lists.generated;
const kimi_dir = metal_lists.kimi_dir;
const kimi_kernels = metal_lists.kimi_kernels;
const nemotron_packed = metal_lists.nemotron_packed;

/// MLX's language version for mx.fast.metal_kernel on this macOS: 4.1 from 27, 4.0 on 26, 3.2 on 15, else 3.1.
const mlxMetalStd = metal_build.mlxMetalStd;

/// xcrun metal -c each source to .air with `flags`, then link them into `name`.metallib.
const metallib = metal_build.metallib;

/// The Kimi metallib: each source compiled with kimi_dir on the include path, the shared header a dependency.
const kimiMetallib = metal_build.kimiMetallib;

/// A module whose `bytes` is the metallib at `lib`, embedded at compile time.
const embedded = metal_build.embedded;

/// The page pool's own tests, and its checks under engine_api's paged store and lane host
fn poolChecks(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const pool = b.createModule(.{ .root_source_file = b.path("zig/src/core/kv_pool.zig"), .target = target, .optimize = .Debug });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const checks = b.createModule(.{ .root_source_file = b.path("zig/src/core/kv_pool_checks.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "kv_pool", .module = pool }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    const step = b.step("test-kv-pool", "The KV page pool: layout, leases, injected failures, the paged store and lane-host admission");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pool })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = checks })).step);
    test_step.dependOn(step);
}

pub fn build(b: *std.Build) void {
    @import("zig/build/fixed_cpu.zig").apply(b); // first: everything below compiles for the host it sets
    // -Dgpu: one server for one GPU, nothing else (zig/build/product.zig)
    if (@import("zig/build/product.zig").requested(b)) |gpu| {
        @import("zig/build/product.zig").build(b, gpu);
        return @import("zig/build/profile.zig").walk(b); // the one server's modules import the registry too
    }
    if (@import("zig/build/pure_engine.zig").requested(b)) {
        return @import("zig/build/pure_engine.zig").build(b);
    }
    @import("zig/build/table_rows.zig").steps(b);
    @import("zig/build/test_allocator.zig").checks(b);
    @import("zig/build/shared_filtered_tests.zig").checks(b);
    const selected_optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast or small (default fast)");
    @import("zig/build/slot_compactor_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/weight_readout_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/decode_graph_host.zig").steps(b, selected_optimize orelse .Debug);
    @import("zig/build/verify_seal_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/moe_expert_prefetch_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/espa_expert_stream_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/prefill_sched_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/packed_prefill_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/fair_scheduler_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/mode_sampling_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/kv_exponent_pack_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/boot_manifest_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/qwen35_cache_host.zig").tests(b);
    @import("zig/build/residency_host.zig").steps(b);
    @import("zig/build/tokenizer_host.zig").steps(b);
    @import("zig/build/cluster_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/oecp_cxl_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/kv_transfer_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/kv_compress_lossless_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/kv_offload_tier_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/sparse_relu2_fc2_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/kv_ring_window_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/workspace_draft_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/edit_copy_drafter_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/cow_prefix_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/bos_sink_guard_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/zero_trust_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/tier_hud_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/kv_defrag_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/hetero_tp_plan_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/prefix_index_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/cold_start_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/spec_horizon_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/kv_brain_store_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/adaptive_effort_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/reasoning_auto_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/turn_branch_ledger_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/lsc_context_host.zig").steps(b);
    @import("zig/build/swarm_router_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/roofline_banner_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/warm_pool_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/session_affinity_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/gdn_fast_wy_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/auto_serve_tuner_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/moe_grouped_fc1_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/ling_route_ref_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/lane_halt_host.zig").steps(b);
    @import("zig/build/verify_sink_host.zig").steps(b);
    @import("zig/build/lane_status_host.zig").steps(b);
    @import("zig/build/cache_replay.zig").steps(b);
    @import("zig/build/dsv41_shared.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/dsv41_cuda.zig").steps(b);
    @import("zig/build/dsv41_state.zig").steps(b);
    @import("zig/build/dsv41_handoff.zig").steps(b);
    @import("zig/build/dsv41_draft.zig").steps(b);
    @import("zig/build/dsv41_invariance_host.zig").steps(b, selected_optimize orelse .Debug);
    @import("zig/build/dsv41_assets.zig").steps(b);
    const target = b.standardTargetOptions(.{});
    @import("zig/build/hexagon.zig").steps(b, target);
    defer @import("zig/build/host_tests.zig").wire(b, target);
    @import("zig/build/copy_source.zig").steps(b);
    @import("zig/build/checkpoint_io_host.zig").steps(b, target);
    @import("zig/build/auto_fit_host.zig").steps(b, target);
    @import("zig/build/artifact_identity.zig").steps(b, target);
    if (target.result.os.tag == .macos) @import("zig/build/masked_values.zig").steps(b, target, .ReleaseSafe);
    const release_version = b.option([]const u8, "version", "Release version, exactly MAJOR.MINOR.PATCH");
    if (release_version) |v| if (!dist_build.validVersion(v)) @panic("-Dversion must be exactly MAJOR.MINOR.PATCH");
    const build_options = b.addOptions();
    // Keep the existing manifest version for developer builds; releases require an explicit override.
    const manifest = @import("build.zig.zon");
    build_options.addOption([]const u8, "version", release_version orelse manifest.version);
    build_options.addOption(bool, "is_release", release_version != null);
    build_options.addOption(u64, "mem_governor_budget", @import("zig/build/mem_governor_host.zig").configuredBudget(b));
    const slide_test_hooks = b.option(bool, "slide-test-hooks", "Living Weights test hooks, such as TF_SLIDE_FORGET_FAIL (never in a release)") orelse false;
    if (slide_test_hooks and release_version != null) @panic("-Dslide-test-hooks is for test builds: a -Dversion release never carries it");
    build_options.addOption(bool, "slide_test_hooks", slide_test_hooks);
    // One shared module: every consumer imports the same instance, so no compilation sees two roots for one file.
    const build_options_module = build_options.createModule();
    const optimize = selected_optimize orelse .fast;
    @import("zig/build/engram_io_host.zig").steps(b, b.graph.host, selected_optimize orelse .debug);
    @import("zig/build/csa2_prune_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/gumbel_verify_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/glp_steer_host.zig").steps(b, optimize);
    // Nemotron's draft vocabulary (zig/src/families/nemotron/draft_ids.txt), for every backend
    const ids_files = b.addWriteFiles();
    _ = ids_files.addCopyFile(b.path("zig/src/families/nemotron/draft_ids.txt"), "draft_ids.txt");
    const draft_ids = b.createModule(.{ .root_source_file = ids_files.add("draft_ids.zig", "pub const text = @embedFile(\"draft_ids.txt\");\n") });
    const test_step = b.step("test", "Unit tests (macOS includes available Metal device checks)");
    @import("zig/build/metal_vm_host.zig").steps(b, test_step, if (b.user_input_options.contains("optimize")) optimize else .Debug);
    @import("zig/build/moe_hetero_host.zig").steps(b, test_step, selected_optimize orelse .Debug);
    @import("zig/build/ue8m0_codec_host.zig").steps(b, test_step, if (b.user_input_options.contains("optimize")) optimize else .Debug);
    @import("zig/build/host_tests.zig").sharedReads(b);
    const uocr_prompt = b.createModule(.{
        .root_source_file = b.path("zig/src/families/uocr/prompt_plan.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    });
    const uocr_host = b.step("test-uocr-host", "Unlimited-OCR-2 grouped prompt plans without Metal or a GPU");
    uocr_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = uocr_prompt })).step);
    test_step.dependOn(uocr_host);
    @import("zig/build/nemotron_decode_host.zig").steps(b);
    @import("zig/build/draft_parity.zig").steps(b);
    @import("zig/build/gguf_host.zig").steps(b, test_step);
    @import("zig/build/metal_idle_residency_hold_host.zig").steps(b, test_step);
    @import("zig/build/fitq.zig").steps(b, test_step);
    @import("zig/build/multi_stream_spec_host.zig").steps(b, optimize, test_step);
    @import("zig/build/solospec_forge_host.zig").steps(b, optimize, test_step);
    @import("zig/build/tool_prewarm_host.zig").steps(b, optimize, test_step);
    @import("zig/build/batch_invariance_host.zig").steps(b, optimize, test_step);
    @import("zig/build/qsa_tc_index_host.zig").steps(b, optimize, test_step);
    @import("zig/build/wsp_readout.zig").steps(b, test_step);
    @import("zig/build/w4a16_gate_up_host.zig").tests(b, test_step);
    @import("zig/build/myelin_hive_routes_host.zig").steps(b, optimize, test_step);
    const sioq_host = b.step(
        "test-sioq-host",
        "SiOQ 9.0 indexed wrapper reader: wire refusals, zero-copy views and CRC on the host",
    );
    const sioq_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/sioq_loader_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
    });
    sioq_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sioq_mod, .filters = &.{"SiOQ"} })).step);
    test_step.dependOn(sioq_host);
    @import("zig/build/glm_ocr.zig").hostTests(b, test_step);
    @import("zig/build/dots_mocr.zig").hostTests(b, test_step);
    server_build.webHostTests(b, test_step);
    server_build.ollamaHostTests(b, test_step);
    @import("zig/build/myelin_hive_client_host.zig").steps(b, optimize, test_step);
    server_build.launchHostTests(b, test_step);
    server_build.confidentialXpuHostTests(b, test_step);
    @import("zig/build/qwen4.zig").steps(b, test_step);
    @import("zig/build/qwen4_ios.zig").steps(b, draft_ids);
    @import("zig/build/qwen4_loop4hc_host.zig").steps(b, test_step);
    @import("zig/build/qwen4_loop4hc_metal.zig").steps(b);
    @import("zig/build/qwen4_hc_cascade_host.zig").steps(b, test_step);
    @import("zig/build/qwen4_ssd_sparse_state_host.zig").steps(b, test_step);
    @import("zig/build/qwen4_metal_sf_plan_host.zig").steps(b, optimize, test_step);
    @import("zig/build/qwen4_metal_fitq_host.zig").steps(b, test_step);
    @import("zig/build/qwen4_mtp_qsa_host.zig").steps(b, optimize, test_step);
    @import("zig/build/qwen4_fused_router_host.zig").steps(b, optimize, test_step);
    @import("zig/build/qwen4_hc_cascade_metal.zig").steps(b);
    @import("zig/build/mlx_qwen4.zig").steps(b, optimize, test_step);
    @import("zig/build/cow_prefix_tree_host.zig").steps(b, optimize, test_step);
    @import("zig/build/fsr.zig").steps(b, test_step);
    @import("zig/build/kernel_symbols.zig").tests(b, test_step);
    @import("zig/build/checkpoint_security.zig").tests(b, test_step);
    @import("zig/build/stream_tool_host.zig").steps(b, optimize, test_step);
    const pipeline_registry_host = b.step("test-pipeline-registry-host", "Diffusers model_index.json admission, subcomponent trees and registry refusals on the host");
    pipeline_registry_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/pipeline_registry.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true }) })).step);
    test_step.dependOn(pipeline_registry_host);
    @import("zig/build/day0_image.zig").steps(b, test_step);
    @import("zig/build/quant_geometry_host.zig").steps(b, test_step);
    @import("zig/build/stream_tool_guard_host.zig").steps(b, test_step, optimize);
    @import("zig/build/glm_tfq3_host.zig").steps(b, test_step);
    @import("zig/build/prefill_between_host.zig").steps(b);
    @import("zig/build/decode_gap_host.zig").steps(b);
    @import("zig/build/create_defaults_host.zig").steps(b, test_step);
    @import("zig/build/stage.zig").steps(b, test_step);
    @import("zig/build/kv_canonical_host.zig").steps(b, optimize, test_step);
    @import("zig/build/glp.zig").tests(b, test_step);
    @import("zig/build/myelin_host.zig").tests(b, test_step);
    @import("zig/build/myelin_hive_daemon.zig").steps(b, optimize, test_step);
    @import("zig/build/glp_steer.zig").tests(b, test_step);
    @import("zig/build/glp_serve.zig").tests(b, test_step);
    @import("zig/build/steer.zig").tests(b, test_step);
    @import("zig/build/lens_host.zig").tests(b, test_step);
    @import("zig/build/sym_int8_qsa_host.zig").tests(b, test_step);
    @import("zig/build/dsv41_metal.zig").hostSteps(b);
    @import("zig/build/exl3_prompt_host.zig").add(b);
    @import("zig/build/exl3_walk_host.zig").add(b);
    @import("zig/build/exl3_small_m_host.zig").add(b);
    @import("zig/build/muse_glimmer_q4k_host.zig").add(b);
    const compile_kernels = b.step("compile-kernels-all", "Compile all registered CUDA fatbins and Metal runtime libraries without a GPU");
    @import("zig/build/step.zig").steps(b, test_step);
    const fitq_host = @import("zig/build/metal_fitq_host.zig").steps(b, test_step);
    if (b.graph.host.result.os.tag == .macos) {
        const step5_mods = metalEngineModules(b, b.graph.host, .Debug, draft_ids);
        const empty = b.addWriteFiles().add("step5-compile-only.metallib", "");
        step5_mods.sources.addImport("nemotron_packed_metallib", embedded(b, empty, "nemotron_packed.metallib"));
        @import("zig/build/metal_fitq_host.zig").compile(b, step5_mods.metal, step5_mods.engine, step5_mods.sources, fitq_host);
        @import("zig/build/glm_tfq3_host.zig").compileSteps(b, step5_mods.metal, step5_mods.engine);
        @import("zig/build/myelin_compile.zig").compileSteps(b, step5_mods.metal, step5_mods.engine);
        @import("zig/build/step5_host.zig").steps(b, step5_mods.metal, step5_mods.engine, step5_mods.lanes);
        @import("zig/build/qwen35_cache_host.zig").compileHost(b, step5_mods.metal, step5_mods.engine, step5_mods.lanes);
    } else if (target.result.os.tag == .macos) {
        const cross_mods = metalEngineModules(b, target, .Debug, draft_ids);
        @import("zig/build/forced_paths.zig").compileMetal(b, target, cross_mods);
        // Object-only checks need no Apple SDK link inputs.
        cross_mods.metal.frameworks.clearRetainingCapacity();
        cross_mods.metal.link_objects.clearRetainingCapacity();
        const empty = b.addWriteFiles().add("runtime-cross-no-shaders.metallib", "");
        cross_mods.sources.addImport("nemotron_packed_metallib", embedded(b, empty, "nemotron_packed.metallib"));
        @import("zig/build/metal_fitq_host.zig").compile(b, cross_mods.metal, cross_mods.engine, cross_mods.sources, fitq_host);
        @import("zig/build/glm_tfq3_host.zig").compileSteps(b, cross_mods.metal, cross_mods.engine);
        @import("zig/build/myelin_compile.zig").compileSteps(b, cross_mods.metal, cross_mods.engine);
        @import("zig/build/metal_prompt_sources.zig").steps(b, cross_mods.metal, cross_mods.engine, test_step);
        b.step("test-step5-host", "Step-5 portable geometry and shared verify recordings").dependOn(@import("zig/build/step5_host.zig").recordingTests(b));
    } else {
        const runtime_mods = metalEngineModules(b, b.graph.host, .Debug, draft_ids);
        const empty = b.addWriteFiles().add("runtime-coverage-no-shaders.metallib", "");
        runtime_mods.sources.addImport("nemotron_packed_metallib", embedded(b, empty, "nemotron_packed.metallib"));
        @import("zig/build/metal_fitq_host.zig").compile(b, runtime_mods.metal, runtime_mods.engine, runtime_mods.sources, fitq_host);
        glm_checks.drafterPolicyHost(b, runtime_mods.metal, runtime_mods.engine, test_step);
        @import("zig/build/glm_tfq3_host.zig").compileSteps(b, runtime_mods.metal, runtime_mods.engine);
        @import("zig/build/myelin_compile.zig").compileSteps(b, runtime_mods.metal, runtime_mods.engine);
        @import("zig/build/metal_prompt_sources.zig").hostSteps(b, runtime_mods.metal, runtime_mods.engine, test_step);
        @import("zig/build/qwen35_cache_host.zig").compileHost(b, runtime_mods.metal, runtime_mods.engine, runtime_mods.lanes);
        b.step("test-step5-host", "Step-5 portable geometry and shared verify recordings").dependOn(@import("zig/build/step5_host.zig").recordingTests(b));
    }
    @import("zig/build/h3_host.zig").tests(b, target, test_step);
    @import("zig/build/mistral_contrastive_host.zig").tests(b, test_step);
    @import("zig/build/h3_image_prompt.zig").tests(b, target, test_step);
    @import("zig/build/h3_image_decoder.zig").compileHost(b, target);
    @import("zig/build/h3_image_contract.zig").steps(b, target, optimize);
    @import("zig/build/h3_image_decoder.zig").hostSteps(b, target, optimize, test_step);
    @import("zig/build/h3_image_prompt_host.zig").steps(b, target, optimize, test_step);
    @import("zig/build/h3_image_vision.zig").steps(b, target, optimize, test_step);
    @import("zig/build/ling_host.zig").tests(b, target, test_step);
    @import("zig/build/maxwell_host.zig").tests(b, target, test_step);
    @import("zig/build/cosmos3_host.zig").tests(b, target, test_step);
    @import("zig/build/flashnext_loop_host.zig").tests(b, target, test_step);
    @import("zig/build/inkling2_host.zig").tests(b, target, test_step);
    @import("zig/build/inkling2_kv8_host.zig").tests(b, target, test_step);
    @import("zig/build/forced_paths.zig").hosts(b, test_step, target, optimize);
    @import("zig/build/ernie5_5_host.zig").tests(b, target, test_step);
    @import("zig/build/gigachat4_host.zig").tests(b, target, test_step);
    @import("zig/build/glm_ax_host.zig").tests(b, target, test_step);
    @import("zig/build/gpt_oss_host.zig").tests(b, test_step);
    @import("zig/build/digest.zig").steps(b, test_step, draft_ids, build_options);
    @import("zig/build/flashnext_budget.zig").steps(b, test_step);
    @import("zig/build/flashnext_batch_host.zig").tests(b, test_step);
    @import("zig/build/lfm3_host.zig").steps(b, test_step);
    @import("zig/build/molmo3_host.zig").steps(b, test_step);
    @import("zig/build/qwen3_asr_host.zig").steps(b, test_step);
    @import("zig/build/parakeet_tdt_host.zig").steps(b, test_step);
    @import("zig/build/cohere_asr_v2_host.zig").steps(b, test_step);
    if (b.graph.host.result.os.tag == .macos) {
        const budget_mods = metalEngineModules(b, b.graph.host, .Debug, draft_ids);
        const budget_empty = b.addWriteFiles().add("budget-compile-only.metallib", "");
        budget_mods.sources.addImport("nemotron_packed_metallib", embedded(b, budget_empty, "nemotron_packed.metallib"));
        @import("zig/build/metal_prompt_sources.zig").steps(b, budget_mods.metal, budget_mods.engine, test_step);
        @import("zig/build/fsr.zig").deviceSteps(b, budget_mods.metal, budget_mods.engine, budget_mods.sources);
        b.step("test-shared-head-cost-metal-host", "Metal family head-cost grants without device execution").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = budget_mods.engine, .filters = &.{"shared head costs:"} })).step);
        b.step("test-spark25-budget-metal-host", "Spark2.5's Metal load budget: shards, stacks and scratch against the limit, no device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = budget_mods.engine, .filters = &.{"spark metal budget:"} })).step);
        b.step("test-token-ids-metal-host", "Drafted and fed ids past the embedding refused before any device work").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = budget_mods.engine, .filters = &.{"token ids:"} })).step);
        @import("zig/build/flashnext_budget.zig").compileHost(b, budget_mods.metal, budget_mods.engine, budget_mods.lanes);
        @import("zig/build/residency_host.zig").compileHost(b, budget_mods.metal, budget_mods.engine, budget_mods.lanes, build_options_module);
        @import("zig/build/dsv41_metal.zig").steps(b, budget_mods.metal, budget_mods.sources, test_step);
        @import("zig/build/slide_host.zig").metal(b, budget_mods);
        @import("zig/build/moss_image_teacher_host.zig").compileMetal(b, budget_mods.metal, budget_mods.engine);
    }
    // every tracked path checks out on Windows too
    const names_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/portable_names.zig"), .target = target }) }));
    names_run.setCwd(b.path("."));
    names_run.has_side_effects = true; // it lists tracked trees: a reused pass can't see a name added since
    test_step.dependOn(&names_run.step);
    // the XPU server's stream admission, a pure function of the card's memory
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/native/xpu_admit.zig"), .target = target }) })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/limits.zig"), .target = target }) })).step);
    @import("zig/build/moss_image_teacher_host.zig").steps(b, test_step);
    // MOSS-Image's schedule against torch's, host computations on every platform
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/moss_image/schedule.zig"), .target = target }) })).step);
    @import("zig/build/diffusion_host.zig").steps(b, test_step);
    @import("zig/build/metal_cost_host.zig").compile(b, draft_ids);
    if (b.graph.host.result.os.tag != .macos) {
        const admission_target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
        const admission_mods = metalEngineModules(b, admission_target, .Debug, draft_ids);
        // This foreign target emits an object only; the host has no Apple frameworks to resolve at link time.
        admission_mods.metal.frameworks.clearRetainingCapacity();
        var admission_link: usize = 0;
        while (admission_link < admission_mods.metal.link_objects.items.len) {
            const object = admission_mods.metal.link_objects.items[admission_link];
            if (object == .system_lib and std.mem.eql(u8, object.system_lib.name, "objc")) {
                _ = admission_mods.metal.link_objects.orderedRemove(admission_link);
            } else admission_link += 1;
        }
        const admission_empty = b.addWriteFiles().add("admission-compile-only.metallib", "");
        admission_mods.sources.addImport("nemotron_packed_metallib", embedded(b, admission_empty, "nemotron_packed.metallib"));
        @import("zig/build/residency_host.zig").compileTarget(b, admission_target, admission_mods.metal, admission_mods.engine, admission_mods.lanes, build_options_module);
        @import("zig/build/muse_glimmer_q4k_host.zig").compileMetal(b, admission_target, admission_mods.metal, admission_mods.engine, admission_mods.lanes);
    }
    if (b.graph.host.result.os.tag != .macos) @import("zig/build/persistence_host.zig").steps(b, draft_ids);
    const cost_cases = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/cost_rule_cases.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const cost_run = b.addRunArtifact(cost_cases);
    b.step("test-cost-rule", "CPU scripted window and interleaved head timing").dependOn(&cost_run.step);
    test_step.dependOn(&cost_run.step);
    const identity_cases = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/cost_identity.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const identity_run = b.addRunArtifact(identity_cases);
    b.step("test-cost-identity", "Streamed window-cost identity matches legacy bytes with bounded memory").dependOn(&identity_run.step);
    test_step.dependOn(&identity_run.step);
    merge_build.targets(b, target, optimize); // tensorfold merge's tests and tf-merge-check, host only on every OS
    const voice_tool = b.createModule(.{ .root_source_file = b.path("zig/src/server/drama_voice_tool.zig"), .target = target, .optimize = optimize });
    _ = server_build.addTo(b, voice_tool, target, optimize);
    const voice_exe = b.addExecutable(.{ .name = "drama3-voice", .root_module = voice_tool });
    b.step("drama3-voice", "Attested Drama voice files from reference WAVs, coded by drama3-generate --encode").dependOn(&b.addInstallArtifact(voice_exe, .{}).step);
    // the dashboard page is text, so its test runs on every OS and Linux CI sees it (it ran only on macOS)
    const dashboard = b.createModule(.{ .root_source_file = b.path("zig/src/server/dashboard_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = dashboard })).step);
    // the backend options are declared for every target, so one build script may pass the same flags on every OS
    const cuda_options = @import("zig/build/options.zig").cuda(b);
    @import("zig/build/gpu_compile.zig").steps(b, cuda_options.nvcc, compile_kernels);
    const gpu_target_test = b.step("test-gpu-targets", "The GPU compile gate's complete CUDA and Apple target table");
    gpu_target_test.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/gpu_targets.zig"), .target = b.graph.host }) })).step);
    // their selftests read checkpoints through mmap, which Windows lacks
    if (target.result.os.tag != .windows) {
        @import("zig/build/h3_image_decoder_cuda.zig").steps(b, target, optimize, cuda_options, test_step);
        @import("zig/build/h3_image_prompt_cuda.zig").steps(b, target, optimize, cuda_options, test_step);
    }
    const tp_options = @import("zig/build/options.zig").tp(b);
    const metal_lib = b.option([]const u8, "metal-lib", "Library (.a or .so) exporting the ObjC/Metal C ABI for Linux arm64 Metal builds");
    test_step.dependOn(metal_build.determinismStep(b, optimize));
    switch (target.result.os.tag) {
        .macos => metalTargets(b, target, optimize, draft_ids, build_options, test_step, null),
        .linux => if (metal_lib != null) metalTargets(b, target, optimize, draft_ids, build_options, test_step, metal_lib) else cuda_build.targets(b, target, optimize, draft_ids, build_options, cuda_options),
        .windows => cuda_build.targets(b, target, optimize, draft_ids, build_options, cuda_options),
        else => {},
    }
    @import("zig/build/gemma4_backward.zig").tests(b, test_step);
    @import("zig/build/hy4_flash.zig").tests(b, test_step);
    @import("zig/build/loader_corpus.zig").tests(b, test_step);
    const gemma4_host_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
    gemma4_host_sources.addAnonymousImport("nemotron_packed_metallib", .{ .root_source_file = b.addWriteFiles().add("gemma4-host-empty.metallib", "") });
    const gemma4_contract_host = @import("zig/build/gemma4_host.zig").tests(b, gemma4_host_sources);
    gemma4_contract_host.dependOn(@import("zig/build/glm_rows_contract.zig").host(b, gemma4_host_sources));
    if (b.graph.host.result.os.tag == .macos) {
        const gemma4_host_mods = metalEngineModules(b, b.graph.host, .Debug, draft_ids);
        gemma4_host_mods.sources.addImport("nemotron_packed_metallib", embedded(b, b.addWriteFiles().add("gemma4-compile-empty.metallib", ""), "nemotron_packed.metallib"));
        @import("zig/build/gemma4_host.zig").compileHost(b, gemma4_host_mods.metal, gemma4_host_mods.engine, gemma4_host_mods.lanes, gemma4_host_mods.sources);
        @import("zig/build/qwen27_host.zig").compileHost(b, gemma4_host_mods.metal, gemma4_host_mods.engine, gemma4_host_mods.lanes, build_options_module);
        @import("zig/build/glm_disk_host.zig").steps(b, gemma4_host_mods.metal, gemma4_host_mods.engine, gemma4_host_mods.lanes, test_step);
        @import("zig/build/prefill_widths_metal.zig").compileHost(b, gemma4_host_mods.engine, gemma4_host_mods.lanes);
        @import("zig/build/prefill_widths_metal.zig").rest(b, gemma4_host_mods.engine, gemma4_host_mods.lanes);
    }
    @import("zig/build/qwen27_host.zig").tests(b, test_step, build_options_module);
    @import("zig/build/prefill_widths_metal.zig").tests(b, test_step);
    const xgrammar = grammar_build.option(b);
    dist_build.targets(b, draft_ids, build_options, release_version, xgrammar);
    @import("zig/build/standalone_dist.zig").targets(b, release_version);
    @import("zig/build/release_paths_step.zig").tests(b, test_step);
    @import("zig/build/sessions.zig").add(b, test_step);
    @import("zig/build/device.zig").steps(b, test_step);
    @import("zig/build/sessions_writes.zig").steps(b);
    @import("zig/build/tp.zig").add(b, target, optimize, test_step, tp_options);
    @import("zig/build/tp_check.zig").add(b, target, test_step);
    @import("zig/build/gradient_host.zig").add(b);
    @import("zig/build/glm_pdl_scan.zig").add(b);
    @import("zig/build/graph_host.zig").add(b);
    @import("zig/build/graph_tp_host.zig").steps(b, optimize);
    @import("zig/build/nemochonk_cuda.zig").steps(b, target, optimize, build_options_module);
    @import("zig/build/living_tools_host.zig").steps(b);
    cuda_build.hostTests(b, draft_ids, build_options, test_step, target.result.os.tag != .macos and metal_lib == null, selected_optimize orelse .debug);
    @import("zig/build/flashnext_loop_host.zig").group(b);
    const loop_order = b.step("test-cuda-loop-order-host", "Legacy visit and cache-slot parity for the published CUDA loop configs");
    for ([_][]const u8{
        "test-nanbeige43-cuda-host",
        "test-qwen35-loop-host",
        "test-flashnext-loop-adapter-host",
        "test-flashnext-loop-graphs-host",
    }) |name| loop_order.dependOn(&b.top_level_steps.get(name).?.step);
    @import("zig/build/pull_tests.zig").compile(b, target, draft_ids);
    @import("zig/build/env_defaults.zig").steps(b, draft_ids, test_step);
    @import("zig/build/no_backend_host.zig").steps(b, test_step);
    if (target.result.os.tag != .macos) @import("zig/build/qwen3_cuda.zig").steps(b, target, optimize, cuda_options, test_step);
    xpu_build.hostTests(b, test_step);
    @import("zig/build/inkling2_xpu.zig").hostTests(b, test_step);
    @import("zig/build/inkling2_mini_base.zig").steps(b, test_step);
    @import("zig/build/cuda_vmm_sleep_host.zig").steps(b, test_step);
    @import("zig/build/draft_metadata.zig").steps(b, test_step, draft_ids);
    if (target.result.os.tag == .linux or target.result.os.tag == .windows) {
        // the engine seam's tests (lane_host.zig and its siblings); macOS runs them from its own api module
        const lanes_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .debug, .link_libc = true });
        const api_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes_mod }} });
        _ = @import("zig/build/shard_helper.zig").attach(b, test_step, b.addTest(.{ .root_module = api_mod }), 4);
        const lane_admit = b.step("test-lane-admit-host", "Lane host refusals at admission, ahead of the busy-lane hold");
        lane_admit.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api_mod, .filters = &.{ "never fit", "refuse-equipped" } })).step);
        test_step.dependOn(lane_admit);
        const cuda_admit = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_admit.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "engine_api", .module = api_mod }} });
        const cuda_admit_step = b.step("test-cuda-admit-host", "CUDA admission: a non-paged refusal is wired, a window-only family has none");
        cuda_admit_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda_admit })).step);
        test_step.dependOn(cuda_admit_step);
    }
    poolChecks(b, b.graph.host, test_step);
    core_checks.naxHost(b);
    core_checks.tuneHostTests(b, b.graph.host, test_step);
    @import("zig/build/autotune_host.zig").steps(b, optimize, test_step);
    @import("zig/src/core/autotune/governor_host.zig").steps(b, optimize, test_step);
    core_checks.realtimeVoiceHostTests(b, b.graph.host, test_step);
    core_checks.verifyHostTests(b, b.graph.host, test_step);
    core_checks.benchHostTests(b, b.graph.host, test_step);
    core_checks.doctorApplePmpHostTests(b, b.graph.host, test_step);
    core_checks.fusedEpilogueHost(b, test_step);
    @import("zig/build/solospec_host.zig").tests(b, test_step);
    @import("zig/build/vision_cache_host.zig").tests(b, test_step);
    @import("zig/build/kv_brain_host.zig").tests(b, test_step);
    @import("zig/build/mem_governor_host.zig").tests(b, selected_optimize, test_step);
    @import("zig/build/mem_governor_host.zig").servingTests(b, selected_optimize);
    const with_hip = b.option(bool, "hip", "Enable the opt-in HIP backend and its host/device targets") orelse false;
    const hip_options = hip_build.options(b); // declared on every target (#1165), used only with -Dhip=true
    hip_build.loaderTests(b, test_step);
    hip_build.headerTests(b, test_step);
    @import("zig/build/nemotron_parse.zig").hostTests(b, test_step);
    if (with_hip) hip_build.steps(b, target, optimize, build_options, test_step, hip_options);
    const with_vulkan = b.option(bool, "vulkan", "Enable the opt-in Vulkan backend and its host/device targets") orelse false;
    @import("zig/build/vulkan_greedy_words.zig").tests(b, test_step);
    const vulkan_options = vulkan_build.options(b); // declared on every target, used only with -Dvulkan=true
    vulkan_build.sourceTests(b, test_step);
    if (with_vulkan) {
        vulkan_build.steps(b, target, optimize, test_step, vulkan_options);
        @import("zig/build/vulkan_model.zig").steps(b, target, optimize, test_step, vulkan_options, build_options);
    }
    if (metal_lib == null) exlr8_build.hostTests(b, target, test_step);
    @import("zig/build/exl3_quant.zig").hostTargets(b, target, optimize, test_step);
    @import("zig/build/gemma4_exlr8.zig").hostTests(b, test_step);
    xpu_build.steps(b, target, optimize, build_options);
    video_build.steps(b, target, test_step);
    const lanes_cpu = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    const comb_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/comb.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    }) });
    b.step("test-comb-host", "Comb topology, target acceptance and allocation failure without a GPU").dependOn(&b.addRunArtifact(comb_tests).step);
    const disk_cpu = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/glm_disk_tests.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes_cpu }},
    }) });
    const learn_recovery = b.step("test-learn-recovery", "CPU learned-state recovery and admission tests");
    for (@import("zig/build/shard_helper.zig").attach(b, learn_recovery, disk_cpu, 4)) |run| test_step.dependOn(&run.step);
    @import("zig/build/qwen27_required.zig").tests(b, lanes_cpu);
    glm_expiry_build.steps(b, test_step, lanes_cpu);
    const warning = b.addExecutable(.{ .name = "learned-warning-test", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/learned_warning_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes_cpu }},
    }) });
    const warning_run = b.addRunArtifact(warning);
    test_step.dependOn(&warning_run.step);
    b.step("test-learn-warning", "CPU production-log refusal, backoff and recovery test").dependOn(&warning_run.step);
    grammar_build.steps(b, target, xgrammar, lanes_cpu);
    grammar_build.hostTests(b, test_step, lanes_cpu);
    contract_build.hostTests(b, gemma4_contract_host);
    @import("zig/build/startup_states_timing.zig").step(b);
    // the CPU-only fake server and engine-less CLI (zig build server-cpu), behind zig/tests/server/build.sh
    @import("zig/build/server.zig").cpuArtefacts(b, b.graph.host, optimize, build_options);
    @import("zig/build/mcdma_pair.zig").add(b, target);
    @import("zig/build/cache_index_timing.zig").step(b);
    @import("zig/build/host_draw_timing.zig").step(b);
    @import("zig/build/gpu_draw_host.zig").step(b);
    @import("zig/build/ane_wavefront_host.zig").steps(b, selected_optimize orelse .debug);
    // the chat template's nesting, step, stack and memory limits (core/template/limits_test.zig), on every host
    const template_limits = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    b.step("test-template-limits-host", "Chat template nesting, render steps, stack and memory limits without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = template_limits, .filters = &.{"security:"} })).step);
    @import("zig/build/cuda_round_attribution_host.zig").wire(b, test_step);
    @import("zig/build/template_prefix.zig").add(b, test_step);
    @import("zig/build/cpu.zig").steps(b, target, optimize, build_options, cuda_options.strip, test_step);
    @import("zig/build/peer_fabric.zig").steps(b);
    @import("zig/build/myelin_hive_cli_host.zig").steps(b, optimize, test_step);
    @import("zig/build/mem_governor_host.zig").wire(b);
    @import("zig/build/ane_cache_host.zig").steps(b, selected_optimize orelse .debug);
    sys_build.wire(b);
    @import("zig/build/checkpoint_config.zig").tests(b);
    @import("zig/build/checkpoint_config.zig").wire(b);
    @import("zig/build/save_guard.zig").wire(b);
    @import("zig/build/cpu_contract.zig").steps(b, test_step);
    @import("zig/build/seal_kv_tcq_host.zig").wire(b, test_step);
    @import("zig/build/tier_residency_host.zig").wire(b, optimize, test_step);
    @import("zig/build/bf16_round.zig").wire(b, test_step);
    @import("zig/build/kv_compress_lossless_host.zig").wire(b);
    @import("zig/build/proxy_lm_head_host.zig").steps(b, test_step, optimize);
    @import("zig/build/tfq3_format.zig").wire(b, test_step);
    @import("zig/build/utq.zig").wire(b, test_step);
    @import("zig/build/chunked_write.zig").wire(b, test_step);
    @import("zig/build/qwen35_layers.zig").wire(b, test_step);
    @import("zig/build/dev_tools.zig").wire(b, target);
    @import("zig/build/profile.zig").wire(b, test_step);
    @import("zig/build/gpu_preflight_host.zig").steps(b, test_step, optimize);
    @import("zig/build/myelin_hive_engine_host.zig").steps(b, optimize, test_step);
    @import("zig/build/model_helpers_host.zig").steps(b);
    @import("zig/build/inflight_prefix_host.zig").steps(b, test_step);
    @import("zig/build/draft_tree_budget_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/spec_arbiter_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/exact_lm_prune_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/vocab_shortlist_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/pack_integrity_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/prefix_tree_cow_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/sampled_block_verify_host.zig").steps(b, selected_optimize orelse .debug);
    @import("zig/build/formal_rollback_verify_host.zig").steps(b, selected_optimize orelse .debug, test_step);
    @import("zig/build/host_ci.zig").steps(b);
    @import("zig/build/shared_filtered_tests.zig").wire(b);
    @import("zig/build/test_reads.zig").wire(b); // tests declare the files they read
    @import("zig/build/test_allocator.zig").wire(b);
    @import("zig/build/env_graph.zig").write(b); // last: every step and import is wired
}

/// The native Metal server build is owned by its own module, like cuda.zig's.
const nativeServer = @import("zig/build/metal_server.zig").nativeServer;

/// macOS: the metallib, the Metal runtime's test programs and the engine over Metal.
const metalTargets = metal_build.metalTargets;

/// The server and distribution use the same embedded-source Metal engine.
const metalEngineModules = metal_build.metalEngineModules;

pub const distMetalServer = metal_build.distMetalServer;

test {
    _ = dist_build;
}

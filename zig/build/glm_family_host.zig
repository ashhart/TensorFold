//! Existing GLM family recording controls on the CPU runtime.
const std = @import("std");

pub fn steps(b: *std.Build, cuda: *std.Build.Module, glm: *std.Build.Module, mods: anytype, step: *std.Build.Step) void {
    const pruned = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM pruned:"} }));
    b.step("test-glm-pruned-host", "Pruned expert admission, router geometry and stored tensor bounds without devices").dependOn(&pruned.step);
    step.dependOn(&pruned.step);
    const loop = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM-5.4 config:"} }));
    b.step("test-glm-loop-config-host", "GLM-5.4's released config, its layer runs and every refusal by field, without devices").dependOn(&loop.step);
    step.dependOn(&loop.step);
    const loop_cuda = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM-5.4 CUDA loop"} }));
    b.step("test-glm-loop-cuda-plan-host", "GLM-5.4 CUDA loop plan, MLA launch shapes and lane model, planted routing faults").dependOn(&loop_cuda.step);
    step.dependOn(&loop_cuda.step);
    @import("glm_loop_cuda_host.zig").step(b, glm, step);
    @import("metal_glm_loop.zig").hostStep(b, mods.lanes, step);
    const pack_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/glm/pack_quantized.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = mods.core },
            .{ .name = "glm_dsa_config", .module = glm.import_table.get("glm_dsa_config").? },
        },
    });
    const packed_run = b.addRunArtifact(b.addTest(.{
        .root_module = pack_module,
        .filters = &.{"GLM pack-quantized:"},
    }));
    b.step("test-glm-pack-quantized-host", "GLM INT4 g32 checkpoint admission and exact BF16 host oracle")
        .dependOn(&packed_run.step);
    step.dependOn(&packed_run.step);
    const scratch = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/tfq6_scratch_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{.{ .name = "cuda", .module = cuda }},
    }), .filters = &.{ "CUDA TFQ v6: scratch", "CUDA TFQ v6: failed scratch" } }));
    b.step("test-tfq6-scratch-host", "TFQ scratch growth completion and rollback with arena-owned CUDA buffers").dependOn(&scratch.step);
    step.dependOn(&scratch.step);
    const images = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/glm/slot_images_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "lanes", .module = mods.lanes }},
    }), .filters = &.{"GLM image preflight:"} }));
    b.step("test-glm-image-preflight-host", "GLM image preflight before command-buffer creation").dependOn(&images.step);
    step.dependOn(&images.step);
    const mtp_shared = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "shared head costs:", "GLM sampler rule:", "GLM sampler PROB" } }));
    b.step("test-glm-mtp-shared-host", "Shared MTP dispatch, retry guards and exact sampler rules without a GPU").dependOn(&mtp_shared.step);
    const sampler_prob = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM sampler PROB output"} }));
    const sampler_prob_step = b.step("test-glm-sampler-prob-host", "GLM CUDA sampler output pointer and storage without a GPU");
    sampler_prob_step.dependOn(&sampler_prob.step);
    step.dependOn(&sampler_prob.step);
    // GLM CUDA's startup watcher (named phases, a warning while NCCL init or a load blocks), from cuda.zig's room
    b.step("test-startup-watch-host", "Blocked startup phase warnings without a driver or communicator").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"startup watcher:"} })).step);
    const repetition = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM repetition:"} }));
    b.step("test-glm-repetition-host", "Full-prefix repetition history, target rows and TP refusal without devices").dependOn(&repetition.step);
    const disk = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "GLM live-half disk:", "GLM disk image:", "GLM disk ranks:", "live half:" } }));
    b.step("test-glm-live-half-disk-host", "GLM whole/live-half image shapes, headers, canonical payload and rank routing").dependOn(&disk.step);
    b.step("test-glm-disk-header-host", "Family form preflight before foreground and read-ahead state payloads").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm.import_table.get("engine_api").?, .filters = &.{"rows header:"} })).step);
    b.step("test-glm-legacy-disk-image-host", "Serialize a deterministic whole-form GLM image for byte comparison").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM legacy disk:"} })).step);
    const host = b.graph.host;
    const mtp_chain = b.createModule(.{ .root_source_file = b.path("zig/glm_mtp_chain_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "cuda", .module = cuda } } });
    mtp_chain.addCSourceFile(.{ .file = b.path("zig/glm_mtp_pick_host.cpp"), .flags = &.{ "-std=c++17", "-O2", "-ffp-contract=off" } });
    const mtp_chain_run = b.addRunArtifact(b.addTest(.{ .root_module = mtp_chain, .filters = &.{"GLM MTP chain:"} }));
    b.step("test-glm-mtp-chain-host", "GLM MTP pick staging and exact rank-scan IDs without devices").dependOn(&mtp_chain_run.step);
    step.dependOn(&mtp_chain_run.step);
    const mtp_contract = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/glm_mtp_pick_registration_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm_cuda", .module = glm }, .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const mtp_contract_run = b.addRunArtifact(b.addTest(.{ .root_module = mtp_contract, .filters = &.{"GLM MTP registration:"} }));
    b.step("test-glm-mtp-chain-contract-host", "Actual MTP rank-pick contract constructor and launch declarations").dependOn(&mtp_contract_run.step);
    step.dependOn(&mtp_contract_run.step);
    const mtp_settings = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM cost identity:"} }));
    b.step("test-glm-mtp-chain-settings-host", "GLM MTP timing keys distinguish device and host chains").dependOn(&mtp_settings.step);
    step.dependOn(&mtp_settings.step);
    @import("page_disk_host.zig").files(b, mods, step);
    const gather_post = b.step("test-glm-gather-post-host", "Actual RoCE post ABI, shape refusals and GLM rank agreement without a GPU");
    for ([_]*std.Build.Module{ cuda, glm }) |m| gather_post.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "GLM gather post:", "RoCE sumF32:" } })).step);

    const decode_contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_glm_decode_host.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) }));
    b.step("test-glm-decode-contract-host", "GLM gather/shared CUDA contract shapes, controls and FP64 accumulator stress").dependOn(&decode_contract.step);
    const shared_host = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM shared expert:"} }));
    b.step("test-glm-shared-expert-host", "GLM production fork/join, private scratch and strict opt-out").dependOn(&shared_host.step);
    const page_disk = b.createModule(.{ .root_source_file = b.path("zig/src/core/prompt_page_disk_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = mods.lanes }} });
    const page_disk_run = b.addRunArtifact(b.addTest(.{ .root_module = page_disk, .filters = &.{"page disk:"} }));
    b.step("test-page-disk-host", "Paged disk eviction/restore, identity isolation, corruption and multi-turn exact replay without GPU").dependOn(&page_disk_run.step);
    step.dependOn(&page_disk_run.step);
    const page_shared = b.createModule(.{ .root_source_file = b.path("zig/src/core/prompt_page_shared_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = mods.lanes }} });
    const page_shared_run = b.addRunArtifact(b.addTest(.{ .root_module = page_shared, .filters = &.{"page shared:"} }));
    b.step("test-page-shared-host", "Prompt cuts shared between paged stores: exact resume, isolation, damage and pressure without GPU").dependOn(&page_shared_run.step);
    step.dependOn(&page_shared_run.step);

    const prefill_ledger = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM prefill ledger:"} }));
    b.step("test-glm-prefill-ledger-host", "GLM cold-prefill parser, rank agreement and poll-only recording without a GPU").dependOn(&prefill_ledger.step);
    step.dependOn(&prefill_ledger.step);
    const coverage = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "GLM prefill ledger: paired MTP", "GLM prefill ledger: joint FFN", "GLM prefill ledger: paired image" } }));
    b.step("test-glm-prefill-coverage-host", "Real paired body boundary assertions without device execution").dependOn(&coverage.step);
    @import("glm_wide_expert_host.zig").steps(b, cuda, glm, mods.core, step);
    @import("glm_priced_windows_host.zig").steps(b, cuda, glm, mods.lanes, step);
    const pdl = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM PDL policy:"} }));
    b.step("test-glm-pdl-policy-host", "GLM PDL environment and compute-capability launch policy without a GPU").dependOn(&pdl.step);
    const glm_env = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM strict env:"} }));
    b.step("test-glm-env-host", "GLM's strict environment census and default-off Metal draft controls without a GPU").dependOn(&glm_env.step);
    step.dependOn(&glm_env.step);
    step.dependOn(&pdl.step);
    const exl3 = b.createModule(.{ .root_source_file = b.path("zig/glm_exl3_prompt_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "cuda", .module = cuda } } });
    const exl3_run = b.addRunArtifact(b.addTest(.{ .root_module = exl3, .filters = &.{"GLM EXL3 prompt:"} }));
    b.step("test-glm-exl3-prompt-host", "Actual EXL3 whole prompt calls, shared-slot ABI and scratch without a GPU").dependOn(&exl3_run.step);
    step.dependOn(&exl3_run.step);
    inline for (.{ .{ "test-glm-link-transport-host", "zig/glm_link_transport_host.zig" }, .{ "test-glm-logit-gather-host", "zig/glm_logit_gather_host.zig" }, .{ "test-glm-sampler-many-host", "zig/glm_sampler_many_host.zig" }, .{ "test-glm-kv-uncached-host", "zig/glm_kv_uncached_host.zig" }, .{ "test-glm-lane-costs-host", "zig/glm_lane_costs_host.zig" } }) |entry| {
        const checks = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path(entry[1]),
            .target = host,
            .optimize = .debug,
            .link_libc = true,
            .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "cuda", .module = cuda } },
        }) }));
        b.step(entry[0], "GLM startup prices, transport and uncached KV through recording calls").dependOn(&checks.step);
        step.dependOn(&checks.step);
    }
    const witness = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"execution witness: GLM"} }));
    b.step("test-execution-witness-glm-host", "GLM's witness path, expert width and rank agreement without a GPU").dependOn(&witness.step);
    step.dependOn(&witness.step);
    b.step("test-glm-relay-host", "GLM relay options before device setup").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM relay integration:"} })).step);
    // bi leaves every owner's slots as the relay's, so the unchanged glue folds the same bits (uneven pieces too)
    const parity = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM bi parity:"} }));
    b.step("test-glm-bi-parity-host", "bi parity with the ring relay's slots and fold, without a GPU").dependOn(&parity.step);
    step.dependOn(&parity.step);
    const warm = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/cuda_warm_peers_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "heat", .module = mods.heat } } });
    const warm_run = b.addRunArtifact(b.addTest(.{ .root_module = warm, .filters = &.{"GLM warm peers:"} }));
    b.step("test-glm-warm-peers-host", "Selected GLM warm-up peers and NCCL posting failures without devices").dependOn(&warm_run.step);
    step.dependOn(&warm_run.step);
    const kda = b.step("test-kda-host", "Shared KDA launch ABI against its frozen predecessor, without CUDA execution");
    kda.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"shared KDA:"} })).step);
    const kda_header = b.createModule(.{ .root_source_file = b.path("zig/kda_header_host.zig"), .target = host, .optimize = .debug, .imports = &.{.{ .name = "cuda", .module = cuda }} });
    const kda_header_run = b.addRunArtifact(b.addTest(.{ .root_module = kda_header }));
    kda.dependOn(&kda_header_run.step);
    step.dependOn(&kda_header_run.step);
    const startup = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/cuda_start_test.zig"), .target = host, .optimize = .debug });
    const startup_run = b.addRunArtifact(b.addTest(.{ .root_module = startup }));
    b.step("test-glm-startup-host", "Page refusals propagate through rank liveness before engine construction").dependOn(&startup_run.step);
    step.dependOn(&startup_run.step);
    const thin_run = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM thin weights:"} }));
    b.step("test-glm-thin-weights-host", "TF_GLM_LAYERS's admission bytes by tensor from synthetic shard headers").dependOn(&thin_run.step);
    step.dependOn(&thin_run.step);
    b.step("test-glm-tp3-host", "Uneven KDA head shares through actual projection and load planning, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM TP3:"} })).step);
    b.step("test-glm-exl3-host", "GLM EXL3 admission, mixed-width expert loading and scratch sizing, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "GLM EXL3:", "GLM FITQ:" } })).step);
    b.step("test-glm-cuda-tfq3-host", "GLM CUDA TFQ3 detection, BF16/FP8 non-MoE fallback, and DraftHead checks without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"CUDA TFQ3:"} })).step);
    const tfq3_prompt = b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"CUDA TFQ3: prompt"} }));
    b.step("test-glm-tfq3-prefill-host", "TFQ3 prompt launch geometry, chunk offsets and CUDA error handling").dependOn(&tfq3_prompt.step);
    step.dependOn(&tfq3_prompt.step);
    // TF_GLM_INDEX_CUDA: the launch rules, and (its own slower step) glm_index_*.cuh as host C++ against plain models
    const index_run = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM index:"} }));
    b.step("test-glm-index-host", "GLM's prompt indexer launch rules without devices").dependOn(&index_run.step);
    step.dependOn(&index_run.step);
    const index_emulate = b.addExecutable(.{ .name = "glm-index-emulate", .root_module = b.createModule(.{ .target = host, .optimize = .ReleaseFast, .link_libcpp = true }) });
    index_emulate.root_module.addCSourceFile(.{ .file = b.path("tools/glm_index_emulate/emulate.cpp"), .flags = &.{ "-std=c++20", "-O3" } });
    index_emulate.root_module.addIncludePath(b.path("tools/glm_index_emulate"));
    // The glue headers reach common/ by its quoted path (common/reduce.cuh, common/vec.cuh).
    index_emulate.root_module.addIncludePath(b.path("zig/kernels/cuda"));
    const index_emulated = b.addRunArtifact(index_emulate);
    index_emulated.expectExitCode(0);
    b.step("test-glm-index-emulate", "GLM's prompt indexer kernels as host C++ against a plain top-K and a model of tf_glm_scores").dependOn(&index_emulated.step);
    const direct_gather = b.step("test-glm-rev25-host", "GLM index and direct-gather host bytes and opt-in environment coverage");
    const direct_emulated = b.addRunArtifact(index_emulate);
    direct_emulated.addArg("--rev25");
    direct_emulated.expectExitCode(0);
    direct_gather.dependOn(&direct_emulated.step);
    direct_gather.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "GLM index:", "GLM strict env:", "TF_GLM_INDEX_SPLIT:", "GLM direct gather:" } })).step);
    const kv8_run = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM FP8 KV:"} }));
    b.step("test-glm-fp8-kv-host", "GLM latent cache layout, mode agreement and recorded CUDA launches without devices").dependOn(&kv8_run.step);
    const regions_run = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "GLM KV split:", "TF_GLM_KV_SPLIT:", "GLM strict env:" } }));
    const regions_step = b.step("test-glm-regions-host", "GLM KV split ownership, wire, settings and recorded launches without a GPU");
    regions_step.dependOn(&regions_run.step);
    regions_step.dependOn(&startup_run.step);
    step.dependOn(&kv8_run.step);
    const graphs_run = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM graphs:"} }));
    const graphs_step = b.step("test-glm-graphs-host", "TF_GLM_GRAPHS keys: what replays, what moves a graph in place, what takes another");
    graphs_step.dependOn(&graphs_run.step);
    // the keys again in ReleaseSafe, on this step alone (the package's other host tests stay Debug)
    const glm_safe = @import("cuda_engines.zig").glmCuda(b, b.graph.host, .ReleaseSafe, cuda, mods.core, mods.lanes, mods.heat, mods.api);
    graphs_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm_safe, .filters = &.{"GLM graphs:"} })).step);
    step.dependOn(&graphs_run.step);
    const profile_run = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM prompt profile:"} }));
    b.step("test-glm-prompt-profile-host", "Paired prompt-stage event timing, overlap, failure and disabled controls without devices").dependOn(&profile_run.step);
    step.dependOn(&profile_run.step);
    const pages = b.createModule(.{ .root_source_file = b.path("zig/glm_pages_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "cuda", .module = cuda }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "core", .module = mods.core } } });
    const pages_run = b.addRunArtifact(b.addTest(.{ .root_module = pages, .filters = &.{"GLM pages:"} }));
    b.step("test-glm-pages-host", "Actual GLM page ownership, refusal and rollback without devices").dependOn(&pages_run.step);
    step.dependOn(&pages_run.step);
    const api = glm.import_table.get("engine_api").?; // the family's own (the shared store's types): one module, one set of types
    const admit_mod = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_admit.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "engine_api", .module = api }} });
    const adapter = b.createModule(.{ .root_source_file = b.path("zig/src/native/prompt_pages.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "core", .module = mods.core }, .{ .name = "engine_api", .module = api } } });
    const shared_starts = b.addRunArtifact(b.addTest(.{ .root_module = adapter, .filters = &.{"shared request starts:"} }));
    b.step("test-glm-shared-starts-adapter-host", "Snapshot-owned off-grid tails through the actual shared page adapter").dependOn(&shared_starts.step);
    step.dependOn(&shared_starts.step);
    const shared_setup = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/glm_lanes_tests.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm_cuda", .module = glm }, .{ .name = "cuda", .module = cuda }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "core", .module = mods.core } } });
    const shared_setup_run = b.addRunArtifact(b.addTest(.{ .root_module = shared_setup, .filters = &.{"GLM shared starts setup:"} }));
    b.step("test-glm-shared-starts-setup-host", "Actual one-rank NCCL setup without a device or rendezvous file").dependOn(&shared_setup_run.step);
    step.dependOn(&shared_setup_run.step);
    const image_cache = b.createModule(.{ .root_source_file = b.path("zig/glm_image_cache_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "cuda", .module = cuda }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "core", .module = mods.core }, .{ .name = "prompt_pages", .module = adapter } } });
    const image_cache_run = b.addRunArtifact(b.addTest(.{ .root_module = image_cache }));
    b.step("test-glm-image-cache-host", "Image-content prefix reuse over the shared store and suffix rows across both ranks without devices").dependOn(&image_cache_run.step);
    step.dependOn(&image_cache_run.step);
    const page_contract = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_glm_controls_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm_cuda", .module = glm }, .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const page_contract_run = b.addRunArtifact(b.addTest(.{ .root_module = page_contract, .filters = &.{"GLM page contract:"} }));
    b.step("test-glm-page-contract-host", "GLM paged contract case and planted-control inventory without devices").dependOn(&page_contract_run.step);
    step.dependOn(&page_contract_run.step);
    const admission = b.createModule(.{ .root_source_file = b.path("zig/glm_admission_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "cuda_admit", .module = admit_mod } } });
    const admission_run = b.addRunArtifact(b.addTest(.{ .root_module = admission, .filters = &.{"GLM CUDA admission:"} }));
    b.step("test-glm-admission-host", "Real GLM admission capabilities through the lane worker without GPU work").dependOn(&admission_run.step);
    step.dependOn(&admission_run.step);
    const admit_refuse_run = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM CUDA admission:"} }));
    b.step("test-glm-admit-refuse-host", "GLM's window and page admission refusals before any pass or rank step, without a GPU").dependOn(&admit_refuse_run.step);
    step.dependOn(&admit_refuse_run.step);
    const bridge = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_glm_page_disk.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm_cuda", .module = glm }, .{ .name = "cuda", .module = cuda }, .{ .name = "engine_api", .module = api } } });
    const page_native = b.createModule(.{ .root_source_file = b.path("zig/glm_page_disk_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "page_bridge", .module = bridge }, .{ .name = "engine_api", .module = api }, .{ .name = "glm", .module = glm }, .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const page_native_run = b.addRunArtifact(b.addTest(.{ .root_module = page_native, .filters = &.{"page disk GLM:"} }));
    b.step("test-page-disk-glm-host", "Actual GLM raw page and shared-prefix state disk codec, with byte and refusal controls").dependOn(&page_native_run.step);
    step.dependOn(&page_native_run.step);
    const copies = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_snaps.zig"), .target = host, .optimize = .debug, .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "core", .module = mods.core } } });
    const snapshots = b.createModule(.{ .root_source_file = b.path("zig/glm_snapshot_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core }, .{ .name = "engine_api", .module = api }, .{ .name = "copies", .module = copies } } });
    const snapshots_run = b.addRunArtifact(b.addTest(.{ .root_module = snapshots }));
    const shared_bytes = b.createModule(.{ .root_source_file = b.path("zig/glm_shared_starts_host.zig"), .target = host, .optimize = .debug, .link_libc = true });
    shared_bytes.import_table = snapshots.import_table.clone(b.allocator) catch @panic("out of memory");
    _ = shared_bytes.import_table.swapRemove("copies");
    shared_bytes.addImport("lanes", mods.lanes);
    shared_bytes.addImport("prompt_pages", adapter);
    const shared_bytes_run = b.addRunArtifact(b.addTest(.{ .root_module = shared_bytes, .filters = &.{"GLM shared starts:"} }));
    b.step("test-glm-shared-starts-bytes-host", "Actual off-grid GLM snapshot bytes, page identity and deferred lifetime").dependOn(&shared_bytes_run.step);
    step.dependOn(&shared_bytes_run.step);
    const shared_check = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/glm_shared_starts_tests.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm_cuda", .module = glm }, .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const shared_plan = b.addRunArtifact(b.addTest(.{ .root_module = shared_check, .filters = &.{"GLM shared starts plan:"} }));
    b.step("test-glm-shared-starts-plan-host", "One-GB10 subset settings refuse full loads and incomplete state coverage").dependOn(&shared_plan.step);
    step.dependOn(&shared_plan.step);
    const memory_model = b.addExecutable(.{ .name = "glm-shared-starts-memory", .root_module = b.createModule(.{ .root_source_file = b.path("zig/glm_shared_starts_memory_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "check", .module = shared_check }, .{ .name = "glm_cuda", .module = glm }, .{ .name = "cuda", .module = cuda } } }) });
    const memory_run = b.addRunArtifact(memory_model);
    b.step("check-glm-shared-starts-memory-host", "Actual constructor geometry and NVFP4 packing with an address-only driver").dependOn(&memory_run.step);
    step.dependOn(&memory_run.step);
    b.step("test-glm-snapshots-host", "Prompt-sized GLM state copies, page budgets and rank ordering without devices").dependOn(&snapshots_run.step);
    step.dependOn(&snapshots_run.step);
    b.step("test-glm-warm-host", "GLM warm policy, drafter spans and cold-cut invariants without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM warm turns:"} })).step);
    const resident = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "resident slots:", "GLM snapshots: TF_GLM_KEPT_SLOT defaults" } }));
    b.step("test-glm-kept-slot-host", "Resident layout partition, strict opt-out parsing and rank agreement without devices").dependOn(&resident.step);
    step.dependOn(&resident.step);
    b.step("test-glm-prompt-settings-host", "Actual opt-in settings and rank agreement on the CPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "prompt K experiment", "TF_GLM_PAIR_EXPERTS", "TF_GLM_PREFILL_OVERLAP", "startup switches", "nvfp4 paired prompt staging bytes", "plan sizes as the Python" } })).step);
    b.step("test-glm-dsa-columns-host", "GLM DSA output-column sharding, environment and gather planning without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "GLM strict env:", "GLM DSA columns:", "GLM DSA column transport:", "GLM DSA load:", "GLM TFQ6:" } })).step);
    const preflight = b.createModule(.{
        .root_source_file = b.path("zig/glm_dsa_preflight_host.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
    });
    var preflight_imports = glm.import_table.iterator();
    while (preflight_imports.next()) |entry| preflight.addImport(entry.key_ptr.*, entry.value_ptr.*);
    const preflight_run = b.addRunArtifact(b.addTest(.{
        .root_module = preflight,
        .filters = &.{"GLM DSA preflight allocation:"},
        .test_runner = .{ .path = b.path("zig/glm_dsa_preflight_runner.zig"), .mode = .simple },
    }));
    b.step("test-glm-dsa-preflight-host", "Real DSA header refusals precede every CUDA weight allocation").dependOn(&preflight_run.step);
    step.dependOn(&preflight_run.step);
    const request_starts = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"glm request starts:"} }));
    b.step("test-glm-request-starts-host", "GLM message-start prompt cuts and shared-KV opt-in admission without devices").dependOn(&request_starts.step);
    b.step("test-glm-shared-page-policy-host", "Existing GLM shared-page policy and deferred snapshot metadata").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"TF_KV_SHARE:"} })).step);
    const mm_record = b.createModule(.{ .root_source_file = b.path("zig/test_support/glm_mm_cuda.zig"), .target = host, .optimize = .debug });
    const mm_actual = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/cuda_mm.zig"), .target = host, .optimize = .debug, .imports = &.{.{ .name = "cuda", .module = mm_record }} });
    const mm_policy = b.createModule(.{ .root_source_file = b.path("zig/glm_mm_policy_host.zig"), .target = host, .optimize = .debug, .imports = &.{ .{ .name = "cuda", .module = mm_record }, .{ .name = "mm", .module = mm_actual } } });
    b.step("test-glm-mm-policy-host", "Actual prompt K policy dispatch without GPU work").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mm_policy })).step);
    const drafter_host = b.createModule(.{ .root_source_file = b.path("zig/glm_dflash_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "cuda", .module = cuda } } });
    b.step("test-glm-dflash-host", "DFlash rank buffers, partial loader ownership and pending records on the CPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = drafter_host, .filters = &.{"glm dflash:"} })).step);
    const drafter_round = b.createModule(.{ .root_source_file = b.path("zig/glm_dflash_round_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "cuda", .module = cuda } } });
    b.step("test-glm-dflash-round-host", "Actual DFlash2 round copies, waits and proposals through recording CUDA calls").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = drafter_round })).step);
    const packed_host = b.createModule(.{ .root_source_file = b.path("zig/glm_packed_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm", .module = glm }, .{ .name = "core", .module = mods.core } } });
    b.step("test-glm-packed-host", "Packed GLM launch records, cap parsing and native loader on the CPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = packed_host, .filters = &.{"glm packed:"} })).step);
    const ring_host = b.createModule(.{ .root_source_file = b.path("zig/glm_ring_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "glm", .module = glm } } });
    b.step("test-glm-ring-host", "Actual GLM MTP rollback pool through recording CUDA copies").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ring_host, .filters = &.{"glm ring:"} })).step);
    const taps_tp = b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{ "GLM prompt taps:", "GLM prefill overlap:" } }));
    b.step("test-glm-prompt-taps-host", "DFlash2 prompt taps hold every row at TP>1 through recording copies and emulated NCCL").dependOn(&taps_tp.step);
    step.dependOn(&taps_tp.step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm })).step);
    const prompt_host = b.createModule(.{ .root_source_file = b.path("zig/exl3_prompt_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "glm", .module = glm }, .{ .name = "lanes", .module = mods.lanes } } });
    const prompt_run = b.addRunArtifact(b.addTest(.{ .root_module = prompt_host, .filters = &.{"exl3 prompt:"} }));
    prompt_run.has_side_effects = true;
    b.step("test-exl3-prompt-host", "Actual common prompt dispatch and scratch with recording CUDA calls").dependOn(&prompt_run.step);
    b.step("test-glm-keep-seqs-host", "TF_GLM_KEEP_SEQS: a released slot's sequence kept or freed, without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"GLM keep seqs:"} })).step);
    b.step("test-glm-multifill-host", "TF_GLM_MULTI_FILL: the piece plan, its admits and the pass's wire packet").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = glm, .filters = &.{"multifill"} })).step);
}

pub fn compile(b: *std.Build, target: std.Build.ResolvedTarget, cuda: *std.Build.Module, mods: anytype, comptime makeGlm: anytype) void {
    const shared_check = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/glm_shared_starts_tests.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm_cuda", .module = makeGlm(b, target, .debug, cuda, mods.core, mods.lanes, mods.heat, mods.api) }, .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const shared_object = b.addObject(.{ .name = "glm-shared-starts-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/glm_shared_starts_compile.zig"), .target = target, .optimize = .debug, .imports = &.{.{ .name = "check", .module = shared_check }} }) });
    _ = shared_object.getEmittedBin();
    b.step("compile-glm-shared-starts-host", "Analyze the actual shared request-start device check without a GPU").dependOn(&shared_object.step);
    const contract = b.addObject(.{ .name = "tfq3-prompt-contract-compile", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/tfq3_prompt_compile.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } },
    }) });
    b.step("compile-tfq3-prompt-contract", "Compile the TFQ3 prompt CUDA contract without a device").dependOn(&contract.step);
    const fp8_gate = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/glm_ref_fp8.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm_cuda", .module = makeGlm(b, target, .debug, cuda, mods.core, mods.lanes, mods.heat, mods.api) }, .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const fp8_object = b.addObject(.{ .name = "glm-fp8-gate-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/glm_fp8_gate_compile.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "gate", .module = fp8_gate }} }) });
    _ = fp8_object.getEmittedBin();
    b.step("compile-glm-fp8-gate-host", "Compile synthetic FP8 write/read and FP64 device checks with inert images, never execute").dependOn(&fp8_object.step);
    const glm_open = b.addObject(.{ .name = "glm-open-check", .root_module = b.createModule(.{ .root_source_file = b.path("zig/glm_open_compile.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "glm", .module = makeGlm(b, target, .debug, cuda, mods.core, mods.lanes, mods.heat, mods.api) }} }) });
    _ = glm_open.getEmittedBin();
    b.step("compile-glm-native-open", "Compile the actual GLM Linux open body with empty GPU images").dependOn(&glm_open.step);
    const ledger = b.addObject(.{ .name = "glm-prefill-ledger-check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/glm_prefill_ledger_compile.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "glm", .module = makeGlm(b, target, .debug, cuda, mods.core, mods.lanes, mods.heat, mods.api) }},
    }) });
    _ = ledger.getEmittedBin();
    b.step("compile-glm-prefill-ledger-host", "Compile actual GLM cold-prefill and close bodies without GPU execution").dependOn(&ledger.step);
    const prompt_gate = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/glm_mm_fixed_tests.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm_cuda", .module = makeGlm(b, target, .debug, cuda, mods.core, mods.lanes, mods.heat, mods.api) }, .{ .name = "cuda", .module = cuda } } });
    const prompt_gate_compile = b.addObject(.{ .name = "glm-prompt-gate-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/glm_prompt_gate_compile.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "gate", .module = prompt_gate }} }) });
    _ = prompt_gate_compile.getEmittedBin();
    b.step("compile-glm-prompt-gate-host", "Compile the actual device prompt comparison gate with inert images").dependOn(&prompt_gate_compile.step);
    const dsa_gate = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/glm_dsa_columns_tests.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "glm_cuda", .module = makeGlm(b, target, .debug, cuda, mods.core, mods.lanes, mods.heat, mods.api) }, .{ .name = "cuda", .module = cuda } } });
    const dsa_compile = b.addObject(.{ .name = "glm-dsa-columns-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/glm_dsa_columns_compile.zig"), .target = target, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "gate", .module = dsa_gate }} }) });
    _ = dsa_compile.getEmittedBin();
    b.step("compile-glm-dsa-columns-host", "Compile the real DSA full/half projection and gather contract with inert images").dependOn(&dsa_compile.step);
}

//! Recording controls for served family rounds, copies, graph shapes and startup warmups.
const std = @import("std");

pub fn steps(b: *std.Build, cuda: *std.Build.Module, mods: anytype, step: *std.Build.Step) void {
    @import("cuda_round_attribution_host.zig").compile(b, mods);
    const host = b.graph.host;
    const disk_probe = b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"cuda_disk_test"} });
    b.step("test-qwen35-disk-probe-host", "Qwen CUDA disk probe windows and image round trips without a device").dependOn(&b.addRunArtifact(disk_probe).step);
    const adopt_bodies = b.addObject(.{ .name = "qwen35-adopt-draft-cache", .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen35_adopt_draft_cache_bodies.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "cuda", .module = cuda }, .{ .name = "lanes", .module = mods.lanes } } }) });
    _ = adopt_bodies.getEmittedBin();
    b.step("check-qwen35-draft-cache-bodies", "Emit the real modified drafter startup without GPU execution").dependOn(&adopt_bodies.step);

    b.step("test-qwen35-draft-cache-host", "Actual drafter quantization cache byte parity and refusal controls").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"drafter quant cache:"} })).step);
    const staged_attn_bodies = b.addObject(.{ .name = "qwen35-adopt-staged-attn", .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen35_adopt_staged_attn_bodies.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "cuda", .module = cuda }, .{ .name = "lanes", .module = mods.lanes } } }) });
    _ = staged_attn_bodies.getEmittedBin();
    b.step("check-qwen35-staged-attn-bodies", "Emit the real modified drafter startup without GPU execution").dependOn(&staged_attn_bodies.step);
    const tap_gather_bodies = b.addObject(.{ .name = "qwen35-adopt-tap-gather", .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen35_adopt_tap_gather_bodies.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "cuda", .module = cuda }, .{ .name = "lanes", .module = mods.lanes } } }) });
    _ = tap_gather_bodies.getEmittedBin();
    b.step("check-qwen35-tap-gather-bodies", "Emit the real modified drafter startup without GPU execution").dependOn(&tap_gather_bodies.step);

    const handoff_geometry = b.createModule(.{ .root_source_file = b.path("zig/handoff_geometry_cuda_host.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "engine_api", .module = mods.qwen35.import_table.get("engine_api").? }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "fabric", .module = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = host }) } } });
    const handoff_run = b.addRunArtifact(b.addTest(.{ .root_module = handoff_geometry, .filters = &.{"handoff geometry:"} }));
    b.step("test-handoff-geometry-cuda-host", "Published configs against the CUDA producer geometry gate without devices").dependOn(&handoff_run.step);
    step.dependOn(&handoff_run.step);
    const keep_fail = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/kv_share_keep_test.zig"), .target = host }) }));
    const keep_core = b.addRunArtifact(b.addTest(.{ .root_module = mods.core, .filters = &.{"a failed keep leaves"} }));
    const keep_step = b.step("test-kv-share-keep-failure-host", "Store-backed prompt keeps fail the pass on table-write errors");
    keep_step.dependOn(&keep_core.step);
    keep_step.dependOn(&keep_fail.step);
    step.dependOn(&keep_core.step);
    step.dependOn(&keep_fail.step);
    const head_prune = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"DFlash head pruning:"} }));
    head_prune.has_side_effects = true;
    b.step("test-qwen35-draft-head-host", "Bounded draft trees retain identical ids, parents and chances").dependOn(&head_prune.step);
    step.dependOn(&head_prune.step);
    @import("forced_paths.zig").qwenHost(b, cuda, mods, step);
    @import("prefill_ledger_host.zig").steps(b, cuda, mods.qwen35, step);
    const sm110 = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"SM110"} }));
    b.step("test-qwen35-sm110-host", "SM110 startup refusals without device or weight loading").dependOn(&sm110.step);
    step.dependOn(&sm110.step);
    const sm70 = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"SM70"} }));
    b.step("test-qwen35-sm70-host", "SM70 startup refusals and the FP16 opt-in without device or weight loading").dependOn(&sm70.step);
    step.dependOn(&sm70.step);
    const sm110_driver = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/driver_sm110_host_test.zig"),
        .target = host,
        .link_libc = true,
    }), .filters = &.{"SM110 CUDA driver:"} }));
    b.step("test-cuda-driver-sm110-host", "SM110 CUDA device matching without loading a driver").dependOn(&sm110_driver.step);
    step.dependOn(&sm110_driver.step);
    const loop_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/loop_schedule_test.zig"), .target = host, .imports = &.{.{ .name = "core", .module = mods.core }} }) }));
    const loop_step = b.step("test-qwen35-loop-host", "Loop configuration and execution slots without devices");
    loop_step.dependOn(&loop_tests.step);
    const looped_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/looped_adapter_test.zig"), .target = host, .imports = &.{.{ .name = "core", .module = mods.core }} }) }));
    loop_step.dependOn(&looped_tests.step);
    const looped_schedule_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/looped_schedule_test.zig"), .target = host, .imports = &.{.{ .name = "core", .module = mods.core }} }) }));
    loop_step.dependOn(&looped_schedule_tests.step);
    step.dependOn(&looped_schedule_tests.step);
    const id_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/looped_identity_test.zig"), .target = host }) }));
    loop_step.dependOn(&id_tests.step);
    step.dependOn(&id_tests.step);
    const mem_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/looped_memory_test.zig"), .target = host }) }));
    loop_step.dependOn(&mem_tests.step);
    step.dependOn(&mem_tests.step);
    const looped_fold_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/looped_fold_test.zig"), .target = host }) }));
    loop_step.dependOn(&looped_fold_tests.step);
    step.dependOn(&looped_fold_tests.step);
    step.dependOn(&looped_tests.step);
    const rollback = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/qwen_loop_mtp_check.zig"), .target = host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = mods.lanes }} });
    const rollback_run = b.addRunArtifact(b.addTest(.{ .root_module = rollback }));
    loop_step.dependOn(&rollback_run.step);
    step.dependOn(&rollback_run.step);
    step.dependOn(&loop_tests.step);
    const loop_table = b.createModule(.{ .root_source_file = b.path("zig/qwen35_loop_config_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "qwen_vision", .module = mods.qwen_vision } } });
    const loop_table_run = b.addRunArtifact(b.addTest(.{ .root_module = loop_table, .filters = &.{"SenseNova loop config table:"} }));
    loop_step.dependOn(&loop_table_run.step);
    step.dependOn(&loop_table_run.step);
    const serial_mod = b.createModule(.{ .root_source_file = b.path("zig/qwen35_looped_serial_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const serial_run = b.addRunArtifact(b.addTest(.{ .root_module = serial_mod }));
    loop_step.dependOn(&serial_run.step);
    step.dependOn(&serial_run.step);
    @import("prefill_widths_cuda.zig").tests(b, cuda, mods, step);
    const metal_scope = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/config.zig"), .target = host }), .filters = &.{ "Metal 2B format scope:", "admit the affine 2B", "admit untied heads" } }));
    b.step("test-qwen35-metal-scope-host", "Metal 2B format admission without device or Metal compiler").dependOn(&metal_scope.step);
    @import("load_prefetch_host.zig").tests(b, mods.core, step);
    const captured = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/aot_identity.zig"), .target = host, .link_libc = true }), .filters = &.{"persistence identity: captured CUDA"} }));
    const wiring = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/nemotron_key_wiring_test.zig"), .target = host }) }));
    const source_keys = b.step("test-cuda-persistence-source-host", "Captured CUDA source keys and Nemotron key wiring without loading a driver");
    source_keys.dependOn(&captured.step);
    source_keys.dependOn(&wiring.step);
    step.dependOn(&captured.step);
    step.dependOn(&wiring.step);

    b.step("test-qwen35-request-starts-host", "Request-start and shared-KV startup refusal without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"request starts:"} })).step);
    b.step("test-qwen-pdl-policy-host", "Qwen3.8 PDL environment and compute-capability launch policy without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{ "Qwen PDL policy:", "a Qwen launch keeps", "TF_QWEN_PDL changes only" } })).step);
    b.step("test-memory-pressure-host", "Shared memory-pressure governor, admission and cache shedding without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.api, .filters = &.{"memory pressure:"} })).step);
    b.step("test-qwen35-shapes-host", "Captured window buckets for one and 2-8 rows, and the MT2 and w2 envelopes, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{ "one-row and 2-8-row", "MT2 dispatch", "w2 dispatch" } })).step);
    @import("minimax_cuda.zig").hostTests(b, host, cuda, mods.core, mods.lanes, step);
    @import("idol_cuda.zig").hostTests(b, cuda, mods.core, step);
    @import("inkling2.zig").hostTests(b, host, cuda, mods.core, mods.lanes, step);
    @import("ricursive_cuda.zig").hostTests(b, host, cuda, mods.core, mods.lanes, step);
    @import("cuda_groups_host.zig").host(b, cuda, mods, step);
    const wide_group = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen wide group:"} }));
    b.step("test-qwen35-wide-group-host", "Wide NVFP4 verification groups and fallback controls without devices").dependOn(&wide_group.step);
    step.dependOn(&wide_group.step);
    const prefill = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{ "Qwen stepped prefill:", "Qwen whole prefill:", "Qwen prefill opening:", "a yielded pass keeps its completed prefix", "MTP suffix filtering", "MTP tap boundary", "partial tap capture", "qwen3_5 prompt tail:" } }));
    b.step("test-qwen35-prefill-host", "Stepped, whole, opening and interrupted prompt lifecycle without devices").dependOn(&prefill.step);
    step.dependOn(&prefill.step);
    const warm_turns = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen warm turns:"} }));
    b.step("test-qwen35-warm-turns-host", "Qwen3.5's warm turn wait and usable ends declared for both CUDA entry points without devices").dependOn(&warm_turns.step);
    step.dependOn(&warm_turns.step);
    const draft_config = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen DFlash2 config:"} }));
    b.step("test-qwen35-draft-config-host", "DFlash2 attention declarations agree with the CUDA kernels before loading").dependOn(&draft_config.step);
    step.dependOn(&draft_config.step);
    const copy_match = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen copy match:"} }));
    const copy_match_step = b.step("test-qwen35-copy-match-host", "The dense 27B's copy match beside DSpine, DFlash2 and without a drafter");
    copy_match_step.dependOn(&copy_match.step);
    step.dependOn(&copy_match.step);
    const dspine = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"DSpine"} }));
    const dspine_core = b.addRunArtifact(b.addTest(.{ .root_module = mods.core, .filters = &.{"DSpine"} }));
    const dspine_lanes = b.addRunArtifact(b.addTest(.{ .root_module = mods.lanes, .filters = &.{"DSpine"} }));
    const dspine_step = b.step("test-qwen35-dspine-host", "DSpine admission and its exact-sender table walk without devices");
    dspine_step.dependOn(&dspine.step);
    dspine_step.dependOn(&dspine_core.step);
    dspine_step.dependOn(&dspine_lanes.step);
    step.dependOn(&dspine.step);
    step.dependOn(&dspine_core.step);
    step.dependOn(&dspine_lanes.step);
    const ct_admit = b.createModule(.{ .root_source_file = b.path("zig/qwen35_modelopt_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "living", .module = mods.living }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "qwen_vision", .module = mods.qwen_vision }, .{ .name = "engine_api", .module = mods.qwen35.import_table.get("engine_api").? }, .{ .name = "stage", .module = mods.qwen35.import_table.get("stage").? } } });
    const loop_geometry = b.addRunArtifact(b.addTest(.{ .root_module = ct_admit }));
    loop_step.dependOn(&loop_geometry.step);
    step.dependOn(&loop_geometry.step);
    const ct_run = b.addRunArtifact(b.addTest(.{ .root_module = ct_admit }));
    b.step("test-qwen35-modelopt-admission-host", "Synthetic stored-format admission and full-precision loading without devices").dependOn(&ct_run.step);
    step.dependOn(&ct_run.step);
    const embedding_offload = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{ "rows stay on the card", "unsupported formats reject only explicit residency", "mapped embedding support", "mapped BF16 row preparation", "failed pinned allocation", "automatic pinned allocation failure", "automatic offload follows", "NVFP4 admission detection covers", "ModelOpt reserveParts admission", "compressed-tensors index detects Unsloth", "mapped ModelOpt BF16 embedding subtracts", "MTP admission sizes" } }));
    b.step("test-qwen35-embedding-offload-host", "Embedding residency policy, NVFP4 detection, exact ModelOpt workspace and MTP memory accounting without a GPU").dependOn(&embedding_offload.step);
    step.dependOn(&embedding_offload.step);
    const mo_experts = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen ModelOpt experts:"} }));
    b.step("test-qwen35-modelopt-experts-host", "Each NVFP4 expert part through core's reader, Qwen's own scale refusal").dependOn(&mo_experts.step);
    step.dependOn(&mo_experts.step);
    const lever7 = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"REV295"} }));
    b.step("test-qwen35-lever7-host", "REV295 xs, active-table and graph behavior without devices").dependOn(&lever7.step);
    step.dependOn(&lever7.step);
    const share_faults = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen share faults:"} }));
    b.step("test-qwen35-share-faults-host", "TF_QWEN_KV_SHARE's pages through failed allocations, lanes, promises, uploads and copies without devices").dependOn(&share_faults.step);
    const admission = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/cuda_exl3_loader_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const admission_run = b.addRunArtifact(b.addTest(.{ .root_module = admission, .filters = &.{"EXL3 admission:"} }));
    b.step("test-qwen35-exl3-admission-host", "Synthetic EXL3 tensors and dry-run refusals before upload").dependOn(&admission_run.step);
    step.dependOn(&admission_run.step);
    step.dependOn(@import("mesh.zig").qwenCudaDeclTest(b)); // the dense Qwen3.5 shares against the mesh declarations
    const late = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/cuda_engine_tail_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes } } });
    const late_run = b.addRunArtifact(b.addTest(.{ .root_module = late, .filters = &.{"EXL3 late init:"} }));
    b.step("test-qwen35-exl3-owner-host", "Real EXL3 owners survive no late allocation or warm failure").dependOn(&late_run.step);
    step.dependOn(&late_run.step);
    const fitq_owner = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/cuda_fitq_owner_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "engine_api", .module = mods.qwen35.import_table.get("engine_api").? } } });
    const fitq_owner_run = b.addRunArtifact(b.addTest(.{ .root_module = fitq_owner, .filters = &.{"FITQ "} }));
    b.step("test-qwen35-fitq-owner-host", "The real FITQ kit through late startup failures and its shared storage plan").dependOn(&fitq_owner_run.step);
    step.dependOn(&fitq_owner_run.step);
    const fitq_contract = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/cuda_fitq_contract_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "qwen_vision", .module = mods.qwen_vision }, .{ .name = "engine_api", .module = mods.qwen35.import_table.get("engine_api").? } } });
    const fitq_contract_run = b.addRunArtifact(b.addTest(.{ .root_module = fitq_contract, .filters = &.{"FITQ contract:"} }));
    b.step("test-qwen35-fitq-contract-host", "FITQ folders: detection, and the dry run refusing what the dense kit cannot serve").dependOn(&fitq_contract_run.step);
    step.dependOn(&fitq_contract_run.step);
    const formats = b.createModule(.{ .root_source_file = b.path("zig/qwen35_formats_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "qwen_vision", .module = mods.qwen_vision } } });
    const formats_run = b.addRunArtifact(b.addTest(.{ .root_module = formats, .filters = &.{"format coexistence:"} }));
    b.step("test-qwen35-formats-host", "MLX, ModelOpt and EXL3 admission and actual embedding dispatch without devices").dependOn(&formats_run.step);
    step.dependOn(&formats_run.step);
    const layers = b.createModule(.{ .root_source_file = b.path("zig/qwen35_layers_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes }, .{ .name = "qwen_vision", .module = mods.qwen_vision } } });
    const layers_run = b.addRunArtifact(b.addTest(.{ .root_module = layers, .filters = &.{"qwen35 layers:"} }));
    b.step("test-qwen35-layers-host", "Qwen3.5's layer pattern through every backend's config entry point without devices").dependOn(&layers_run.step);
    step.dependOn(&layers_run.step);
    const rules = b.createModule(.{
        .root_source_file = b.path("zig/qwen35_rules_host.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },        .{ .name = "core", .module = mods.core },
            .{ .name = "lanes", .module = mods.lanes }, .{ .name = "qwen_vision", .module = mods.qwen_vision },
        },
    });
    const rules_run = b.addRunArtifact(b.addTest(.{ .root_module = rules, .filters = &.{"qwen35 rules:"} }));
    const rules_about = "Qwen3.5's computed-part rows through every backend's config entry point without devices";
    b.step("test-qwen35-rules-host", rules_about).dependOn(&rules_run.step);
    step.dependOn(&rules_run.step);
    @import("glm_contract_host.zig").host(b, cuda, mods.core, step);
    @import("ricursive_tp2.zig").hostTests(b, cuda, mods.core, mods.lanes, step);
    @import("dory.zig").host(b, @import("dory.zig").module(b, host, .debug, cuda, mods.core, mods.lanes), step);
    @import("muse.zig").host(b, @import("muse.zig").module(b, host, .debug, cuda, mods.core, mods.lanes), step);
    const attention = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{ "Qwen attention path:", "useTiles sets MT2", "w2 dispatch keeps", "TF_EXPLAIN CUDA" } }));
    b.step("test-qwen35-attention-path-host", "Contiguous and paged CUDA attention selection and graph identity without devices").dependOn(&attention.step);
    step.dependOn(&attention.step);
    const pages_filter = &.{"Qwen pages default:"};
    const pages_default = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = pages_filter }));
    const pages_about = "TF_QWEN_KV_PAGES and _ALL unset as on main, --parallel a cap only with pages";
    b.step("test-qwen35-pages-default-host", pages_about).dependOn(&pages_default.step);
    step.dependOn(&pages_default.step);
    const prompt_layout = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen prompt layout:"} }));
    b.step("test-qwen35-prompt-layout-host", "Actual whole and paged CUDA prompt ABI and stride calculations without devices").dependOn(&prompt_layout.step);
    step.dependOn(&prompt_layout.step);
    const prompt_coop = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen prompt coop:"} }));
    b.step("test-qwen35-prompt-coop-host", "The cooperative prompt attention's block shape per chunk and its shared memory without devices").dependOn(&prompt_coop.step);
    step.dependOn(&prompt_coop.step);
    const merge_wide = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen merge wide:"} }));
    const merge_wide_step = b.step("test-qwen35-merge-wide-host", "Which launch a decode attention merge takes with TF_QWEN_MERGE_WIDE unset and set, and its contract cases' reach, without devices");
    merge_wide_step.dependOn(&merge_wide.step);
    step.dependOn(&merge_wide.step);
    const merge_cases = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_qwen_merge_wide_cases.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "qwen35", .module = mods.qwen35 }} });
    const merge_cases_run = b.addRunArtifact(b.addTest(.{ .root_module = merge_cases }));
    merge_wide_step.dependOn(&merge_cases_run.step);
    step.dependOn(&merge_cases_run.step);
    const reuse_pages = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen paged reuse:"} }));
    b.step("test-qwen35-reuse-pages-host", "Paged prompt-state saves and restores into host or device copies without devices").dependOn(&reuse_pages.step);
    step.dependOn(&reuse_pages.step);
    const kept_spares = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen kept spares:"} }));
    b.step("test-qwen35-kept-spares-host", "Kept states' spare pinned buffers: reuse once drained, the cap and teardown, without devices").dependOn(&kept_spares.step);
    step.dependOn(&kept_spares.step);
    const mlp_seg = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen MLP one launch:"} }));
    b.step("test-qwen35-mlp-seg-host", "Which decode windows run the MLP gate and up projections as one launch, without devices").dependOn(&mlp_seg.step);
    step.dependOn(&mlp_seg.step);
    const lazy_saves = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen lazy saves:"} }));
    b.step("test-qwen35-lazy-saves-host", "Kept states whose rows stay in their cache: images and restores equal an eager copy's, without devices").dependOn(&lazy_saves.step);
    step.dependOn(&lazy_saves.step);
    const merged_starts = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen merged starts:"} }));
    b.step("test-qwen35-merged-starts-host", "Request-start chunks joined into one forward: which chunks join, where a merge ends, without devices").dependOn(&merged_starts.step);
    step.dependOn(&merged_starts.step);
    const pending = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen pending keeps:"} }));
    pending.setEnvironmentVariable("TF_QWEN_KEEP_LATE", "1"); // deferred keeps are opt-in; the step tests them
    b.step("test-qwen35-pending-host", "Kept paths of every length inside the pending buffer and the log without devices").dependOn(&pending.step);
    step.dependOn(&pending.step);
    const proposal = b.createModule(.{ .root_source_file = b.path("zig/proposal_router_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes } } });
    b.step("test-proposal-router-host", "Optional common proposal routing, legacy parity and lifecycle").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = proposal, .filters = &.{"proposal router:"} })).step);

    const proposal_rows = b.createModule(.{ .root_source_file = b.path("zig/proposal_rows_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = mods.core }} });
    b.step("test-proposal-rows-host", "Exact stored proposal rows, padding, mapping and refusal").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = proposal_rows, .filters = &.{"proposal rows:"} })).step);
    b.step("test-proposal-head-cuda-host", "Common proposal projection and keyed draw recording without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"proposal rows:"} })).step);
    const proposal_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const proposal_affine = b.createModule(.{ .root_source_file = b.path("zig/src/core/affine_mm.zig"), .target = host, .optimize = .debug, .imports = &.{.{ .name = "metal", .module = proposal_metal }} });
    const proposal_encoder = b.createModule(.{ .root_source_file = b.path("zig/proposal_metal_host.zig"), .target = host, .optimize = .debug, .imports = &.{ .{ .name = "metal", .module = proposal_metal }, .{ .name = "core", .module = mods.core }, .{ .name = "affine_mm", .module = proposal_affine } } });
    b.step("compile-proposal-metal-host", "Compile the existing shared affine encoder without executing Metal").dependOn(&b.addObject(.{ .name = "proposal-affine-host", .root_module = proposal_encoder }).step);
    const timing_probe = b.addExecutable(.{ .name = "qwen-round-timing-probe", .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen35_round_timing_probe.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "lanes", .module = mods.lanes } } }) });
    const timing_options = b.addOptions();
    timing_options.addOptionPath("probe", timing_probe.getEmittedBin());
    const timing_host = b.createModule(.{ .root_source_file = b.path("zig/qwen35_round_timing_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "lanes", .module = mods.lanes } } });
    timing_host.addOptions("round_timing_options", timing_options);
    const timing_run = b.addRunArtifact(b.addTest(.{ .root_module = timing_host }));
    b.step("test-qwen35-round-timing-host", "Enabled-only CUDA round receipts through real host acceptance, without devices").dependOn(&timing_run.step);
    step.dependOn(&timing_run.step);
    const prompt_moe = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"prompt MoE precision:"} }));
    b.step("test-qwen35-prompt-moe-host", "Prompt expert arithmetic stays separate from verify capacity without devices").dependOn(&prompt_moe.step);
    step.dependOn(&prompt_moe.step);
    const stages = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen stage:"} }));
    b.step("test-qwen35-stage-host", "Pipeline stage geometry: the stages' weights and state sum to one engine's").dependOn(&stages.step);
    step.dependOn(&stages.step);
    const int8_contract = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_w4a8_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    int8_contract.addCSourceFile(.{ .file = b.path("zig/tests/cuda/w4a8_normalize_host.c"), .flags = &.{ "-std=c11", "-ffp-contract=off" } });
    int8_contract.addCSourceFile(.{ .file = b.path("zig/tests/cuda/w4a8_store_host.cpp"), .flags = &.{ "-std=c++17", "-fno-exceptions", "-fno-rtti" } });
    int8_contract.addCSourceFile(.{ .file = b.path("zig/tests/cuda/w4a8_quantize_host.cpp"), .flags = &.{ "-std=c++17", "-ffp-contract=off", "-fno-exceptions", "-fno-rtti" } });
    const int8_contract_run = b.addRunArtifact(b.addTest(.{ .root_module = int8_contract, .filters = &.{"w4a8 host:"} }));
    b.step("test-w4a8-contract-host", "Finite normalization, independent W4A8 references and numerical controls without CUDA").dependOn(&int8_contract_run.step);
    step.dependOn(&int8_contract_run.step);
    const attn_contract = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_q35_attn_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    const attn_contract_run = b.addRunArtifact(b.addTest(.{ .root_module = attn_contract, .filters = &.{"q35 contract host:"} }));
    b.step("test-qwen35-attn-contract-host", "Actual short and long TC attention adapter launches without devices").dependOn(&attn_contract_run.step);
    step.dependOn(&attn_contract_run.step);
    const int8_prompt = b.createModule(.{ .root_source_file = b.path("zig/qwen35_prompt_int8_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 } } });
    const int8_run = b.addRunArtifact(b.addTest(.{ .root_module = int8_prompt, .filters = &.{"prompt int8:"} }));
    b.step("test-qwen35-prompt-int8-host", "Prompt int8 allocation and actual projection recording without devices").dependOn(&int8_run.step);
    step.dependOn(&int8_run.step);
    const pair = b.createModule(.{ .root_source_file = b.path("zig/qwen35_prompt_pair_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 } } });
    const pair_step = b.step("test-qwen35-prompt-pair-host", "Qwen3.8 large-prompt a/b gate and actual launch bindings without devices");
    for ([_]*std.Build.Step.Run{ b.addRunArtifact(b.addTest(.{ .root_module = pair, .filters = &.{"prompt pair:"} })), b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"Qwen3.8 pair shape:"} })) }) |run| {
        pair_step.dependOn(&run.step);
        step.dependOn(&run.step);
    }
    const precision = b.createModule(.{ .root_source_file = b.path("zig/qwen35_draft_precision_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "lanes", .module = mods.lanes } } });
    const precision_run = b.addRunArtifact(b.addTest(.{ .root_module = precision, .filters = &.{"Draft precision:"} }));
    b.step("test-qwen35-draft-precision-host", "Draft arithmetic roles and canonical native launches without devices").dependOn(&precision_run.step);
    step.dependOn(&precision_run.step);
    const frames = b.createModule(.{ .root_source_file = b.path("zig/qwen35_draft_frames_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "lanes", .module = mods.lanes } } });
    const frames_run = b.addRunArtifact(b.addTest(.{ .root_module = frames, .filters = &.{"Draft frames:"} }));
    b.step("test-qwen35-draft-frames-host", "Fixed frame schedules, returned byte records and controls without devices").dependOn(&frames_run.step);
    step.dependOn(&frames_run.step);
    const gpu_accept = b.createModule(.{ .root_source_file = b.path("zig/qwen35_gpu_accept_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes } } });
    const gpu_accept_run = b.addRunArtifact(b.addTest(.{ .root_module = gpu_accept, .filters = &.{"Qwen GPU accept:"} }));
    gpu_accept_run.setCwd(b.path(".")); // the walk of the family's sources below is relative to this root
    gpu_accept_run.has_side_effects = true; // it reads the qwen3_5 family's sources while it runs
    b.step("test-qwen35-gpu-accept-host", "The verify round's acceptance contract and its GPU tree-round wiring without devices").dependOn(&gpu_accept_run.step);
    step.dependOn(&gpu_accept_run.step);
    const stack_symbols = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_stack_symbols_host.zig"), .target = host, .link_libc = true, .imports = &.{.{ .name = "core", .module = mods.core }} });
    b.step("test-qwen35-stack-symbols-host", "The stack's new symbols' own numerical specs without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = stack_symbols })).step);
    const images = b.createModule(.{ .root_source_file = b.path("zig/qwen35_images_host.zig"), .target = host, .link_libc = true, .imports = &.{.{ .name = "qwen35", .module = mods.qwen35 }} });
    b.step("test-qwen35-images-host", "The image planes' staging ABI at the device's row offsets without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = images })).step);
    const pdl_scan = b.createModule(.{ .root_source_file = b.path("zig/tests/pdl_kernel_scan.zig"), .target = host });
    const launch_args = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_q35_launch_args_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "cuda", .module = cuda }, .{ .name = "pdl_kernel_scan", .module = pdl_scan } } });
    const launch_args_run = b.addRunArtifact(b.addTest(.{ .root_module = launch_args }));
    launch_args_run.setCwd(b.path("."));
    launch_args_run.has_side_effects = true; // it reads the q35 sources and .cu kernels while it runs
    const x3ld_pdl = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_x3ld_pdl_host.zig"), .target = host, .optimize = .debug, .imports = &.{.{ .name = "pdl_kernel_scan", .module = pdl_scan }} });
    const x3ld_pdl_run = b.addRunArtifact(b.addTest(.{ .root_module = x3ld_pdl }));
    x3ld_pdl_run.setCwd(b.path("."));
    x3ld_pdl_run.has_side_effects = true;
    const launch_args_step = b.step("test-qwen35-launch-args-host", "The q35 attention launches' argument lists against the .cu kernels' signatures without devices");
    launch_args_step.dependOn(&launch_args_run.step);
    launch_args_step.dependOn(&x3ld_pdl_run.step);
    step.dependOn(&launch_args_run.step);
    step.dependOn(&x3ld_pdl_run.step);
    const startup = b.createModule(.{ .root_source_file = b.path("zig/cuda_startup_costs_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = mods.lanes }} });
    b.step("test-cuda-startup-costs-host", "Eager measured CUDA costs and transactional failure controls without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = startup })).step);

    const mtp_policy = b.createModule(.{ .root_source_file = b.path("zig/nemotron_mtp_policy_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "nemotron", .module = mods.nemotron }, .{ .name = "lanes", .module = mods.lanes } } });
    const mtp_run = b.addRunArtifact(b.addTest(.{ .root_module = mtp_policy, .filters = &.{"mtp policy:"} }));
    b.step("test-nemotron-mtp-policy-host", "Nemotron controls through shared rounds, resumes and handoff without a GPU").dependOn(&mtp_run.step);
    b.step("test-nemotron-restored-head-host", "Actual Nemotron cache restore, bind and captured draft dispatch without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{"restored head:"} })).step);
    b.step("test-nemotron-draw-host", "Batched MTP and target draws without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{ "batched draws:", "shared draw:" } })).step);
    b.step("test-nemotron-subset-head-host", "Actual subset-head ownership and row gathering without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{"subset head:"} })).step);
    b.step("test-nemotron-tp-jobs-host", "Nemotron TP=2 job messages and header reads over a fake link").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{"Nemotron TP jobs:"} })).step);
    const zero_skip = b.addRunArtifact(b.addTest(.{ .root_module = mods.nemotron, .filters = &.{"lora zero skip:"} }));
    b.step("test-lora-zero-skip-exact", "TF_LORA_ZERO_SKIP off serves main's dense learned-change kernel; strict 0/1, fake driver").dependOn(&zero_skip.step);
    step.dependOn(&zero_skip.step);
    step.dependOn(&mtp_run.step);
    const decode_host = b.createModule(.{ .root_source_file = b.path("zig/qwen35_decode_host.zig"), .target = host, .optimize = .debug, .imports = &.{.{ .name = "core", .module = mods.core }} });
    b.step("test-qwen35-decode-records-host", "Optimized Qwen decode launch records on the CPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = decode_host })).step);
    b.step("test-shared-lane-regressions-host", "Every shared lane regression without device libraries").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.lanes })).step);
    b.step("test-qwen35-draft-trees-host", "Grown trees through the actual shared draft frame and wrapper").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen35_draft_frame_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes } } }), .filters = &.{"Qwen CUDA contracts:"} })).step);
    const trace_root = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/cuda_draft_trace_test.zig"), .target = host, .optimize = .debug, .imports = &.{.{ .name = "lanes", .module = mods.lanes }} });
    const trace_run = b.addRunArtifact(b.addTest(.{ .root_module = trace_root }));
    b.step("test-qwen35-dflash-trace-host", "Exact opt-in draft proposal and accepted-path JSONL without devices").dependOn(&trace_run.step);
    @import("solospec_runtime_host.zig").cudaTests(b, cuda, mods, step);
    step.dependOn(&trace_run.step);
    const copies = b.createModule(.{ .root_source_file = b.path("zig/qwen35_copies_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = mods.lanes }, .{ .name = "qwen35", .module = mods.qwen35 } } });
    const copies_run = b.addRunArtifact(b.addTest(.{ .root_module = copies, .filters = &.{"Suffix copies:"} }));
    copies_run.has_side_effects = true;
    b.step("test-qwen35-copies-host", "CUDA family copy facts and shared lane equality, no GPU or shaders").dependOn(&copies_run.step);
    const rounds = b.createModule(.{ .root_source_file = b.path("zig/qwen35_rounds_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes } } });
    const rounds_run = b.addRunArtifact(b.addTest(.{ .root_module = rounds, .filters = &.{"Verify width calibration:"} }));
    rounds_run.has_side_effects = true;
    b.step("test-qwen35-rounds-host", "CUDA 64-row metadata and shared register-slot plans without devices").dependOn(&rounds_run.step);
    const shared = b.createModule(.{ .root_source_file = b.path("zig/qwen35_shared_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes } } });
    const shared_run = b.addRunArtifact(b.addTest(.{ .root_module = shared, .filters = &.{"Shared verification:"} }));
    shared_run.has_side_effects = true;
    b.step("test-qwen35-shared-host", "Shared CUDA slots and rollback without device execution").dependOn(&shared_run.step);
    const recurrent = b.createModule(.{ .root_source_file = b.path("zig/src/core/recurrent_workspace.zig"), .target = host, .optimize = .debug });
    b.step("test-recurrent-workspace-host", "Recurrent scratch queue domains, epochs, leases and allocation failures").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = recurrent })).step);
    const policy = b.createModule(.{ .root_source_file = b.path("zig/src/core/recurrent_workspace.zig"), .target = host, .optimize = .fast });
    const book = b.addExecutable(.{ .name = "recurrent-bookkeeping", .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/recurrent_bookkeeping.zig"), .target = host, .optimize = .fast, .link_libc = true, .imports = &.{.{ .name = "recurrent", .module = policy }} }) });
    b.step("compile-recurrent-bookkeeping-host", "Build the CPU-only lease bookkeeping probe; no automatic run").dependOn(&b.addInstallArtifact(book, .{}).step);
    const context_hold = b.createModule(.{ .root_source_file = b.path("zig/qwen35_context_hold_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes } } });
    const context_hold_run = b.addRunArtifact(b.addTest(.{ .root_module = context_hold, .filters = &.{"Context hold:"} }));
    b.step("test-qwen35-context-hold-host", "Context-gated proposal durations, actual CUDA frame launches, N15 and original off callbacks").dependOn(&context_hold_run.step);
    step.dependOn(&context_hold_run.step);
    const draft_frame = b.createModule(.{ .root_source_file = b.path("zig/qwen35_draft_frame_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "core", .module = mods.core }, .{ .name = "lanes", .module = mods.lanes } } });
    b.step("test-qwen35-frame-invalidation-host", "A failed shared frame invalidates held tokens and grown trees").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = draft_frame, .filters = &.{"Draft frames: the real hold adapter"} })).step);
    const frame_run = b.addRunArtifact(b.addTest(.{ .root_module = draft_frame, .filters = &.{"Draft frames:"} }));
    frame_run.has_side_effects = true;
    b.step("test-qwen35-draft-frame-host", "Batched CUDA drafter frame bookkeeping and lane equality without devices").dependOn(&frame_run.step);
    const cache = b.createModule(.{ .root_source_file = b.path("zig/qwen35_cost_cache_host.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "qwen35", .module = mods.qwen35 }, .{ .name = "lanes", .module = mods.lanes } } });
    const cost_run1 = b.addRunArtifact(b.addTest(.{ .root_module = cache, .filters = &.{"window cost cache:"} }));
    b.step("test-qwen35-cost-cache-host", "Real width-loop cache misses and hits without a GPU").dependOn(&cost_run1.step);
    step.dependOn(&cost_run1.step);
    const verify_contract = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_verify_host.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = mods.core } } });
    b.step("test-qwen35-verify-contract-host", "Wider affine verify contracts, FP64 and exact gate controls without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = verify_contract })).step);
    const verify = b.createModule(.{
        .root_source_file = b.path("zig/qwen35_verify_explain_host.zig"),
        .target = host,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "qwen35", .module = mods.qwen35 },
            .{ .name = "core", .module = mods.core },
        },
    });
    b.step("test-qwen35-verify-host", "Actual verify matmul launches, row buckets and weight-pass counts without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = verify })).step);
    const live = b.createModule(.{ .root_source_file = b.path("zig/qwen35_live_host.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "qwen35", .module = mods.qwen35 } } });
    const live_run = b.addRunArtifact(b.addTest(.{ .root_module = live }));
    live_run.has_side_effects = true;
    b.step("test-qwen35-live-host", "Live CUDA launch buckets and startup warmups without devices").dependOn(&live_run.step);
    const mtp_coupled = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"MTP coupled:"} }));
    b.step("test-qwen35-mtp-coupled-host", "Target-coupled keyed-Gumbel MTP draft draws across solo, tree and batched rounds without devices").dependOn(&mtp_coupled.step);
    step.dependOn(&mtp_coupled.step);
    const mtp_selection = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"MTP drafter selection:"} }));
    b.step("test-qwen35-mtp-selection-host", "MTP/DFlash2 drafter admission and explicit unsupported-format refusal without devices").dependOn(&mtp_selection.step);
    step.dependOn(&mtp_selection.step);
    const mtp_lifecycle = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"MTP context lifecycle:"} }));
    b.step("test-qwen35-mtp-lifecycle-host", "MTP stream release and pooled context reset after interruption without devices").dependOn(&mtp_lifecycle.step);
    step.dependOn(&mtp_lifecycle.step);
    const mtp_memory = b.addRunArtifact(b.addTest(.{ .root_module = mods.qwen35, .filters = &.{ "MTP startup peak", "MTP on a pool lane: admission includes the target tap ring exactly once", "MTP admission sizes" } }));
    b.step("test-qwen35-mtp-memory-host", "MTP startup device-memory accounting and overflow guards without a GPU").dependOn(&mtp_memory.step);
    step.dependOn(&mtp_memory.step);
    const probe_release = b.addTest(.{ .root_module = mods.qwen35, .filters = &.{"the probe releases its stream once"} });
    b.step("test-qwen35-probe-release-host", "The Qwen CUDA disk probe frees its stream with the engine allocator on every path").dependOn(&b.addRunArtifact(probe_release).step);
}

pub fn registerCopyFamilies(b: *std.Build, native: *std.Build.Module, step: *std.Build.Step) void {
    const refusal_mod = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_refusal.zig"), .target = b.graph.host, .link_libc = true });
    var imports = native.import_table.iterator();
    while (imports.next()) |item| refusal_mod.addImport(item.key_ptr.*, item.value_ptr.*);
    const loop_refusals = b.addRunArtifact(b.addTest(.{ .root_module = refusal_mod, .filters = &.{"SenseNova loop:"} }));
    b.step("test-qwen35-loop-refusal-host", "SenseNova Loop startup refusals without a device").dependOn(&loop_refusals.step);
    step.dependOn(&loop_refusals.step);
    const adapter_refusals = b.addRunArtifact(b.addTest(.{ .root_module = refusal_mod, .filters = &.{ "--loop-adapter keeps", "--loop-cd-", "--learn-conversations opens" } }));
    b.step("test-verify-sink-refusal-host", "The native CUDA startup refuses TF_VERIFY_SINK_AUDIT by name, malformed or unwired").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = refusal_mod, .filters = &.{"verify sink startup:"} })).step);
    b.step("test-flashnext-loop-refusal-host", "Flash Next --loop-adapter startup refusals (prompt cache, disk states) without a device").dependOn(&adapter_refusals.step);
    step.dependOn(&adapter_refusals.step);
    b.step("test-glm-formats-host", "CUDA GLM EXL3 offer reaches the published family registry without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"GLM capabilities:"} })).step);
    b.step("test-request-starts-host", "Opt-in CUDA message starts without GPU execution").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"request starts:"} })).step);
    const warm_rules = b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"CUDA warm rules:"} }));
    b.step("test-cuda-warm-rules-host", "A family's warm rules and its own quiet wait without devices").dependOn(&warm_rules.step);
    step.dependOn(&warm_rules.step);
    b.step("test-glm-window-prices-host", "GLM timed lone and unchanged shared price values without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"GLM window prices:"} })).step);
    const aliases = b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{ "CUDA aliases:", "kolibri1_1 opens", "every model_type the registry knows" } }));
    b.step("test-cuda-aliases-host", "CUDA aliases open their family and are listed for capabilities without a GPU").dependOn(&aliases.step);
    step.dependOn(&aliases.step);
    const family_copies = b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"CUDA lane copies:"} }));
    b.step("test-family-copies-host", "Actual CUDA family copy policies through the lane core").dependOn(&family_copies.step);
    b.step("test-glm-copies-host", "GLM copy facts, confidence and costs through the production lane core").dependOn(&family_copies.step);
    step.dependOn(&family_copies.step);
    b.step("test-native-stream-admission-host", "CUDA lifecycle caps and prepaid stream memory without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{ "CUDA lifecycle:", "CUDA cache default:" } })).step);
}

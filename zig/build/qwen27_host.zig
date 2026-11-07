//! Host regressions use no shaders, model or GPU execution.
const std = @import("std");
pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const real_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    const recording = b.createModule(.{ .root_source_file = b.path("zig/qwen27_quant_metal.zig"), .target = b.graph.host, .imports = &.{.{ .name = "real_metal", .module = real_metal }} });
    const quant_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const quant = b.createModule(.{ .root_source_file = b.path("zig/qwen27_quant_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "kernel_sources", .module = quant_sources } } });
    _ = @import("qwen27.zig").engineModules(b, b.graph.host, recording, quant_sources, quant);
    const quant_test = b.addTest(.{ .root_module = quant, .filters = &.{"qwen27 quant:"} });
    const quant_run = b.addRunArtifact(quant_test);
    test_step.dependOn(&quant_run.step);
    b.step("test-qwen27-quant-host", "Prepared head cache identity and prompt row capacity without a GPU").dependOn(&quant_run.step);
    const mixed = b.createModule(.{ .root_source_file = b.path("zig/qwen27_mixed_host.zig"), .target = b.graph.host, .imports = &.{.{ .name = "contract", .module = @import("kernel_contract.zig").module(b, b.graph.host, .debug) }} });
    mixed.addImport("core", mixed);
    b.step("test-qwen27-mixed-host", "The production attention projection stage has no slice dispatch").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mixed, .filters = &.{"qwen27 mixed:"} })).step);
    const loop_cfg = b.createModule(.{ .root_source_file = b.path("zig/sensenova_loop_config_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    loop_cfg.addImport("core", loop_cfg);
    const loop_cfg_run = b.addRunArtifact(b.addTest(.{ .root_module = loop_cfg, .filters = &.{"SenseNova loop config table:"} }));
    test_step.dependOn(&loop_cfg_run.step);
    b.step("test-sensenova-loop-config-host", "SenseNova loop config table through config reader and Metal admission without a GPU").dependOn(&loop_cfg_run.step);
    const draft_cfg = b.createModule(.{ .root_source_file = b.path("zig/qwen27_dflash_config_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    draft_cfg.addImport("core", draft_cfg);
    const draft_cfg_run = b.addRunArtifact(b.addTest(.{ .root_module = draft_cfg }));
    test_step.dependOn(&draft_cfg_run.step);
    b.step("test-qwen27-dflash-config-host", "DFlash drafter configs read alone and against the admitted parent, from config.json").dependOn(&draft_cfg_run.step);
    const contracts = b.createModule(.{ .root_source_file = b.path("zig/dflash_contracts_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    contracts.addImport("core", contracts);
    const contracts_run = b.addRunArtifact(b.addTest(.{ .root_module = contracts }));
    test_step.dependOn(&contracts_run.step);
    b.step("test-dflash-contracts-host", "Shared dflash checkpoint and affine contracts on the host").dependOn(&contracts_run.step);
    const tree_contract = b.createModule(.{ .root_source_file = b.path("zig/src/core/tree_round.zig"), .target = b.graph.host, .optimize = .debug });
    const recording_metal = b.createModule(.{ .root_source_file = b.path("zig/qwen27_dflash_argmax_metal.zig"), .target = b.graph.host });
    const recording_tree = b.createModule(.{ .root_source_file = b.path("zig/src/core/tree_round_gpu.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{ .{ .name = "metal", .module = recording_metal }, .{ .name = "tree_round", .module = tree_contract }, .{ .name = "tree_round_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/tree_round_sources.zig") }) } } });
    const recording_core = b.createModule(.{ .root_source_file = b.path("zig/qwen27_dflash_argmax_core.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "tree_round", .module = tree_contract }, .{ .name = "tree_round_gpu", .module = recording_tree } } });
    recording_core.addImport("core", recording_core);
    const dflash_argmax = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen27_dflash_argmax_host.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{ .{ .name = "metal", .module = recording_metal }, .{ .name = "core", .module = recording_core } } }) }));
    b.step("test-qwen27-dflash-argmax-host", "DFlash2 matcher keeps main's one-pass argmax without a device").dependOn(&dflash_argmax.step);
    test_step.dependOn(&dflash_argmax.step);
    const phase_trace = b.createModule(.{ .root_source_file = b.path("zig/src/metal/phase_trace.zig"), .target = b.graph.host });
    b.step("test-qwen27-phase-trace-host", "Timestamp arithmetic and disabled trace without GPU work").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = phase_trace })).step);
    const flight_fallback = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/flight_fallback.zig"), .target = b.graph.host }) }));
    b.step("test-qwen27-flight-fallback-host", "A queued decode flight that cannot stage takes the sync step, without a GPU").dependOn(&flight_fallback.step);
    test_step.dependOn(&flight_fallback.step);
    const metrics = b.createModule(.{ .root_source_file = b.path("zig/src/metal/pass_metrics.zig"), .target = b.graph.host });
    b.step("test-qwen27-pass-metrics-host", "Pass timing and forwarding allocator without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = metrics })).step);
    const submission = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/submission.zig"), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = real_metal }} });
    const submission_step = b.step("test-qwen27-metal4-host", "Check Qwen27 queue selection and record Metal submission without shaders");
    submission_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = submission })).step);
    if (b.graph.host.result.os.tag == .macos) {
        const command = b.createModule(.{ .root_source_file = b.path("zig/src/metal/command.zig"), .target = b.graph.host, .link_libc = true });
        command.linkSystemLibrary("objc", .{});
        submission_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = command, .filters = &.{"Metal submission:"} })).step);
    }
    const mtp_flags = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_mtp_flags.zig"), .target = b.graph.host }) }));
    test_step.dependOn(&mtp_flags.step);
    const mtp_topk = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_topk.zig"), .target = b.graph.host });
    const mtp_pick = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/mtp_pick.zig"), .target = b.graph.host, .imports = &.{.{ .name = "bf16_topk", .module = mtp_topk }} }) }));
    test_step.dependOn(&mtp_pick.step);
    const mtp_host = b.step("test-qwen27-mtp-flags-host", "--mtp-drafts refusals, the GPU pick's tie rule and the fused absorb's order without a GPU");
    mtp_host.dependOn(&mtp_flags.step);
    mtp_host.dependOn(&mtp_pick.step);
    mtp_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/mtp_widths.zig"), .target = b.graph.host }) })).step);
    const window = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_window.zig"), .target = b.graph.host });
    const taps = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/tap_gather.zig"), .target = b.graph.host });
    const pricing_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host });
    const shared_alloc = b.step("test-qwen27-shared-allocation-host", "All lane scheduling and recorder regressions without shaders");
    if (b.top_level_steps.get("test-lone-copy-host")) |lone_copy| {
        for (lone_copy.step.dependencies.items) |dep| shared_alloc.dependOn(dep);
    } else {
        _ = @import("shard_helper.zig").attach(b, shared_alloc, b.addTest(.{ .root_module = pricing_lanes }), 4);
    }
    const allocated = b.createModule(.{ .root_source_file = b.path("zig/qwen27_allocation_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = pricing_lanes }} });
    const window_step = b.step("test-qwen27-window-host", "Device width, copied trees and counted zero-grant drafting without shaders");
    for ([_]*std.Build.Module{ window, taps, allocated }) |m| window_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    const rows = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_rows_test.zig"), .target = b.graph.host });
    b.step("test-qwen27-prompt-rows-host", "Device-aware prompt rows beside owned decoding streams without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = rows, .filters = &.{"qwen27 rows:"} })).step);
    const ane_policy = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/ane_policy.zig"), .target = b.graph.host });
    b.step("test-qwen27-ane-policy-host", "Neural Engine opt-in and tensor-unit chip policy without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ane_policy })).step);
    const draws_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host });
    const draws = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_draws_test.zig"), .target = b.graph.host, .imports = &.{.{ .name = "lanes", .module = draws_lanes }} });
    const draws_run = b.addRunArtifact(b.addTest(.{ .root_module = draws, .filters = &.{"qwen27 draws:"} }));
    test_step.dependOn(&draws_run.step);
    b.step("test-qwen27-draws-host", "A sampled window's rows drawn on host threads equal the walk's tokens and first error").dependOn(&draws_run.step);
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "metal", .module = metal }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"qwen27 speed:"} }));
    run.has_side_effects = true;
    b.step("test-qwen27-speed-host", "Prompt tap guards, attention admission and cache failure ownership").dependOn(&run.step);
    const fake = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_metal.zig"), .target = b.graph.host });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen27_speed_core.zig"), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = fake }} });
    core.addImport("core", core);
    const pass = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_pass_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core } } });
    b.step("test-qwen27-pass-host", "Count actual draft scratch allocations without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pass, .filters = &.{"qwen27 pass:"} })).step);
    const memory = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_memory_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core } } });
    const memory_run = b.addRunArtifact(b.addTest(.{ .root_module = memory, .filters = &.{"qwen27 memory:"} }));
    test_step.dependOn(&memory_run.step);
    b.step("test-qwen27-memory-host", "Prompt scratch and working-set fit without a GPU").dependOn(&memory_run.step);
    const sources = b.createModule(.{ .root_source_file = b.addWriteFiles().add("qwen27-fake-source.zig", "pub const core_deltanet = \"\";\n"), .target = b.graph.host });
    const delta = b.createModule(.{ .root_source_file = b.path("zig/src/core/deltanet_kernels.zig"), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = fake }} });
    delta.addImport("kernel_sources", sources);
    const keep_module = b.createModule(.{
        .root_source_file = b.path("zig/src/qwen27_keep_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core }, .{ .name = "core_delta", .module = delta } },
    });
    const bank_module = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_bank_test.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core }, .{ .name = "core_delta", .module = delta } } });
    b.step("test-qwen27-bank-host", "Actual DeltaNet bank ownership with a recording device, no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = bank_module, .filters = &.{"qwen27 bank:"} })).step);
    const keep = b.addRunArtifact(b.addTest(.{ .root_module = keep_module, .filters = &.{"qwen27 speed:"} }));
    keep.has_side_effects = true;
    b.step("test-qwen27-keep-host", "Actual shared round keep with a recording Metal facade").dependOn(&keep.step);
    var names: std.ArrayList([]const u8) = .empty;
    tryNames(b, &names, @embedFile("../src/families/qwen27/gdn_test.zig"));
    tryNames(b, &names, @embedFile("../src/families/qwen27/attention_plan.zig"));
    tryNames(b, &names, @embedFile("../src/families/qwen27/attention_test.zig"));
    const plans = b.addRunArtifact(b.addTest(.{ .root_module = keep_module, .filters = names.items }));
    plans.has_side_effects = true;
    b.step("test-qwen27-plans-host", "Shared GDN and attention plans with no shaders or GPU").dependOn(&plans.step);

    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host });
    const equal = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen27_lanes_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    }), .filters = &.{"qwen27 speed:"} }));
    equal.has_side_effects = true;
    b.step("test-qwen27-equality-host", "Shared lanes drafted, resumed and concurrent equality on the fake target").dependOn(&equal.step);
    const resume_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const resume_api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = resume_lanes }} });
    const prompt_stats = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_prefill_stats_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = resume_lanes }, .{ .name = "engine_api", .module = resume_api } } });
    const prompt_stats_run = b.addRunArtifact(b.addTest(.{ .root_module = prompt_stats, .filters = &.{"qwen27 prefill stats:"} }));
    prompt_stats_run.has_side_effects = true;
    test_step.dependOn(&prompt_stats_run.step);
    b.step("test-qwen27-prefill-stats-host", "Completed prompt passes through the lane host and server mailbox without a GPU").dependOn(&prompt_stats_run.step);
    const idle_extents = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/idle_release_test.zig"), .target = b.graph.host, .link_libc = true });
    const idle_step = b.step("test-qwen27-idle-release-host", "Exact serialized extents, quiet release, restore failures and pre-admission hooks without a GPU");
    idle_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = idle_extents })).step);
    // the Metal bridge's purgeable states, as numbers the Metal ABI defines: testable without a Mac
    idle_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/metal/purgeable.zig"), .target = b.graph.host }) })).step);

    idle_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = resume_api, .filters = &.{"weight release:"} })).step);
    test_step.dependOn(idle_step);
    const resume_rules = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_resume.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{.{ .name = "engine_api", .module = resume_api }} });
    b.step("test-qwen27-resume-host", "Slot 0's in-place resume and rewind point: the cache's rule, with no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = resume_rules, .filters = &.{"qwen27 resume:"} })).step);
    if (b.graph.host.result.os.tag != .macos) {
        const ids_files = b.addWriteFiles();
        _ = ids_files.addCopyFile(b.path("zig/src/families/nemotron/draft_ids.txt"), "draft_ids.txt");
        const draft_ids = b.createModule(.{
            .root_source_file = ids_files.add("draft_ids.zig", "pub const text = @embedFile(\"draft_ids.txt\");\n"),
        });
        const mods = @import("metal_targets.zig").metalEngineModules(b, b.graph.host, .Debug, draft_ids);
        const api = mods.engine.import_table.get("engine_api").?;
        const ring_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/qwen27/gpu_ring_host.zig"),
            .target = b.graph.host,
            .link_libc = true,
            .imports = &.{
                .{ .name = "tensorfold", .module = mods.engine },
                .{ .name = "lanes", .module = mods.lanes },
                .{ .name = "engine_api", .module = api },
            },
        }) }));
        b.step("test-qwen27-gpu-ring-host", "Qwen27 Metal GPU next-token draw policy and lanes gpu_tokens parity on the CPU").dependOn(&ring_host.step);
        test_step.dependOn(&ring_host.step);
        dspineHost(b, dspineRecording(b));
        fullCacheHost(b, mods.engine, api, mods.metal, mods.living);
        b.step("test-sensenova-mtp-scratch-host", "SenseNova MTP scratch allocation sizes on the host").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mods.engine, .filters = &.{"mtp scratch"} })).step);
        const mac = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
        const mac_mods = @import("metal_targets.zig").metalEngineModules(b, mac, .Debug, draft_ids);
        mac_mods.metal.frameworks.clearRetainingCapacity();
        mac_mods.metal.link_objects.clearRetainingCapacity();
        const empty = b.addWriteFiles().add("qwen27-mtp-compile-only.metallib", "");
        mac_mods.sources.addImport("nemotron_packed_metallib", @import("metal_targets.zig").embedded(b, empty, "nemotron_packed.metallib"));
        const mac_api = mac_mods.engine.import_table.get("engine_api").?;
        const mac_host = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_served.zig"), .target = mac, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = mac_mods.metal }, .{ .name = "tensorfold", .module = mac_mods.engine }, .{ .name = "engine_api", .module = mac_api }, .{ .name = "living", .module = mac_mods.living } } });
        handoffCompile(b, mac, mac_mods.metal, mac_mods.engine, mac_api, mac_host);
        const mtp_object = b.addObject(.{ .name = "qwen27-sensenova-mtp-compile", .root_module = b.createModule(.{
            .root_source_file = b.path("zig/qwen27_speed_compile.zig"),
            .target = mac,
            .optimize = .debug,
            .link_libc = true,
            .imports = &.{ .{ .name = "metal", .module = mac_mods.metal }, .{ .name = "tensorfold", .module = mac_mods.engine }, .{ .name = "engine_api", .module = mac_api }, .{ .name = "qwen27_served", .module = mac_host } },
        }) });
        _ = mtp_object.getEmittedBin();
        b.step("check-qwen27-sensenova-mtp-host", "Compile the real SenseNova MTP transformer as a Darwin object without linking or shaders").dependOn(&mtp_object.step);
    }
    // slot 0's hand-off rules (#1594 step 2b) in zig build test on every OS: the Metal fixture's tests need macOS
    const handoff_rules = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_resume_remote_test.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{.{ .name = "engine_api", .module = resume_api }} });
    const handoff_run = b.addRunArtifact(b.addTest(.{ .root_module = handoff_rules }));
    test_step.dependOn(&handoff_run.step);
    b.step("test-qwen27-handoff-rules-host", "Standing handoff resume rules without a GPU").dependOn(&handoff_run.step);
}

pub fn compileHost(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module, build_options: ?*std.Build.Step.Options) void {
    const ownership = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_engine.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "tensorfold", .module = engine }} });
    b.step("test-qwen-dense-route-host", "Existing 2B route and untied 9B and 27B route without weights").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ownership, .filters = &.{"a qwen3_5 checkpoint opens"} })).step);
    var dense_names: std.ArrayList([]const u8) = .empty;
    inline for (.{ "config_test.zig", "weights_test.zig", "geometry_test.zig" }) |file| tryNames(b, &dense_names, @embedFile("../src/families/qwen27/" ++ file));
    inline for (.{ "dflash_checkpoint.zig", "dflash_projection.zig", "dflash_affine.zig" }) |file| tryNames(b, &dense_names, @embedFile("../src/core/" ++ file));
    tryNames(b, &dense_names, @embedFile("../src/families/qwen3_5/config.zig"));
    b.step("test-qwen-dense-geometry-host", "Dense config and full-size packed headers without shaders or a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = dense_names.items })).step);
    dspineHost(b, engine);
    const api = engine.import_table.get("engine_api") orelse b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    // memory_controller.zig imports living: the engine's own, as residency_host.zig gives its host module
    const living = engine.import_table.get("living") orelse b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = b.graph.host, .link_libc = true });
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_served.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "living", .module = living } } });
    handoffComparisons(b, metal, engine, api, host);
    handoffCompile(b, b.graph.host, metal, engine, api, host);
    b.step("test-qwen27-outgrown-host", "A paged slot out of KV pages ends its stream with length; the round goes on").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host, .filters = &.{"qwen27 outgrown:"} })).step);
    b.step("test-qwen27-reply-cache-host", "Served reply keeps retain a reusable history within the cache caps").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host, .filters = &.{ "qwen27 reply cache:", "a reply's end keeps its prompt's born", "qwen27 hand-off:" } })).step);
    const startup_test = b.addTest(.{ .root_module = host, .filters = &.{ "qwen27 startup:", "qwen27 MTP:" } });
    const startup_step = b.step("test-qwen27-startup-host", "Startup draft stream counts, suffixes and the MTP head's own block without a GPU");
    const costs = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_costs.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine } } });
    startup_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = costs, .filters = &.{"qwen27 startup:"} })).step);
    for ([_]?[]const u8{ null, "1" }) |value| {
        const run = b.addRunArtifact(startup_test);
        if (value) |v| run.setEnvironmentVariable("TF_Q27_DRAFT_SLOTS", v) else run.removeEnvironmentVariable("TF_Q27_DRAFT_SLOTS");
        run.has_side_effects = true;
        startup_step.dependOn(&run.step);
    }
    if (build_options) |opts| host.addOptions("build_options", opts);
    // pair refusals are decided before a model loads: the host's own tests run on CPU alone
    const served = b.step("test-qwen27-served-host", "Rank 1's named refusal and the pair's --vision refusal, no shaders or GPU");
    const served_run = b.addRunArtifact(b.addTest(.{ .root_module = host }));
    served_run.has_side_effects = true; // a rerun must re-execute the tests, not replay a cached pass
    served.dependOn(&served_run.step);
    const floor_logs = b.createModule(.{ .root_source_file = b.path("zig/qwen27_floor_logs.zig"), .target = b.graph.host });
    const floor_root = b.createModule(.{ .root_source_file = b.path("zig/qwen27_floor_entry_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen27_served", .module = host }, .{ .name = "tensorfold", .module = engine }, .{ .name = "qwen_weights_diagnostics", .module = floor_logs } } });
    if (b.graph.host.result.os.tag == .macos) floor_root.linkSystemLibrary("objc", .{});
    const floor_test = b.addTest(.{ .root_module = floor_root, .test_runner = .{ .path = b.path("zig/qwen_vision_weights_runner.zig"), .mode = .simple } });
    const floor_step = b.step("test-qwen27-prompt-floor-host", "Actual startup and lane constructor floor diagnostics without devices");
    for ([_][]const u8{ "16", "128" }) |value| {
        const run = b.addRunArtifact(floor_test);
        run.setEnvironmentVariable("TF_PROMPT_ROWS", value);
        run.has_side_effects = true;
        floor_step.dependOn(&run.step);
    }
    const minimax = b.createModule(.{ .root_source_file = b.path("zig/src/native/minimax_m3.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    b.step("test-minimax-info-host", "MiniMax logprob offers against its actual wrapped backend without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = minimax, .filters = &.{"MiniMax capabilities:"} })).step);
    const boundary = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen27_bank_boundary_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "tensorfold", .module = engine }, .{ .name = "metal", .module = metal } } }), .filters = &.{"qwen27 bank boundary:"} });
    b.step("test-qwen27-bank-boundary-host", "Runner pending-keep guards with no device or shader execution").dependOn(&b.addRunArtifact(boundary).step);
    const facts = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_metal_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    b.step("test-qwen27-facts-host", "Actual native window and copy facts with initialized recording fields").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = facts, .filters = &.{ "qwen27 window:", "draft sources: Metal Qwen27" } })).step);
    const grants = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_shared_policy_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    b.step("test-qwen27-grants-host", "Native shared draft policy counts granted and proposed nodes without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = grants })).step);
    const tree_host = b.addTest(.{ .root_module = engine, .filters = &.{"qwen27 window:"} });
    b.step("test-qwen27-draft-tree-host", "Real selector 31-node tree and verify parents without a GPU").dependOn(&b.addRunArtifact(tree_host).step);
    const object = b.addObject(.{ .name = "qwen27-speed-compile", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen27_speed_compile.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "qwen27_served", .module = host } },
    }) });
    _ = object.getEmittedBin();
    b.step("check-qwen27-speed-host", "Compile the actual Qwen27 startup and encoding without shaders").dependOn(&object.step);
}

fn tryNames(b: *std.Build, names: *std.ArrayList([]const u8), text: []const u8) void {
    var rest = text;
    while (std.mem.indexOf(u8, rest, "test \"")) |at| {
        rest = rest[at + 6 ..];
        const end = std.mem.indexOfScalar(u8, rest, '"').?;
        names.append(b.allocator, rest[0..end]) catch @panic("OOM");
        rest = rest[end + 1 ..];
    }
}gressions use no shaders, model or GPU execution.
const std = @import("std");
pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const real_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    const recording = b.createModule(.{ .root_source_file = b.path("zig/qwen27_quant_metal.zig"), .target = b.graph.host, .imports = &.{.{ .name = "real_metal", .module = real_metal }} });
    const quant_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const quant = b.createModule(.{ .root_source_file = b.path("zig/qwen27_quant_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "kernel_sources", .module = quant_sources } } });
    _ = @import("qwen27.zig").engineModules(b, b.graph.host, recording, quant_sources, quant);
    const quant_test = b.addTest(.{ .root_module = quant, .filters = &.{"qwen27 quant:"} });
    const quant_run = b.addRunArtifact(quant_test);
    test_step.dependOn(&quant_run.step);
    b.step("test-qwen27-quant-host", "Prepared head cache identity and prompt row capacity without a GPU").dependOn(&quant_run.step);
    const metrics = b.createModule(.{ .root_source_file = b.path("zig/src/metal/pass_metrics.zig"), .target = b.graph.host });
    b.step("test-qwen27-pass-metrics-host", "Pass timing and forwarding allocator without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = metrics })).step);
    const window = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_window.zig"), .target = b.graph.host });
    const taps = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/tap_gather.zig"), .target = b.graph.host });
    const pricing_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host });
    b.step("test-qwen27-shared-allocation-host", "All lane scheduling and recorder regressions without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pricing_lanes })).step);
    const allocated = b.createModule(.{ .root_source_file = b.path("zig/qwen27_allocation_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = pricing_lanes }} });
    const window_step = b.step("test-qwen27-window-host", "Device width, copied trees and counted zero-grant drafting without shaders");
    for ([_]*std.Build.Module{ window, taps, allocated }) |m| window_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    const rows = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_rows_test.zig"), .target = b.graph.host });
    b.step("test-qwen27-prompt-rows-host", "Device-aware prompt rows beside owned decoding streams without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = rows, .filters = &.{"qwen27 rows:"} })).step);
    const ane_policy = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/ane_policy.zig"), .target = b.graph.host });
    b.step("test-qwen27-ane-policy-host", "Neural Engine opt-in and tensor-unit chip policy without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ane_policy })).step);
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "metal", .module = metal }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"qwen27 speed:"} }));
    run.has_side_effects = true;
    b.step("test-qwen27-speed-host", "Prompt tap guards, attention admission and cache failure ownership").dependOn(&run.step);
    const fake = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_metal.zig"), .target = b.graph.host });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen27_speed_core.zig"), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = fake }} });
    const pass = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_pass_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core } } });
    b.step("test-qwen27-pass-host", "Count actual draft scratch allocations without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pass, .filters = &.{"qwen27 pass:"} })).step);
    const memory = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_memory_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core } } });
    const memory_run = b.addRunArtifact(b.addTest(.{ .root_module = memory, .filters = &.{"qwen27 memory:"} }));
    test_step.dependOn(&memory_run.step);
    b.step("test-qwen27-memory-host", "Prompt scratch and working-set fit without a GPU").dependOn(&memory_run.step);
    const sources = b.createModule(.{ .root_source_file = b.addWriteFiles().add("qwen27-fake-source.zig", "pub const core_deltanet = \"\";\n"), .target = b.graph.host });
    const delta = b.createModule(.{ .root_source_file = b.path("zig/src/core/deltanet_kernels.zig"), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = fake }} });
    delta.addImport("kernel_sources", sources);
    const keep_module = b.createModule(.{
        .root_source_file = b.path("zig/src/qwen27_keep_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core }, .{ .name = "core_delta", .module = delta } },
    });
    const bank_module = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_bank_test.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core }, .{ .name = "core_delta", .module = delta } } });
    b.step("test-qwen27-bank-host", "Actual DeltaNet bank ownership with a recording device, no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = bank_module, .filters = &.{"qwen27 bank:"} })).step);
    const keep = b.addRunArtifact(b.addTest(.{ .root_module = keep_module, .filters = &.{"qwen27 speed:"} }));
    keep.has_side_effects = true;
    b.step("test-qwen27-keep-host", "Actual shared round keep with a recording Metal facade").dependOn(&keep.step);
    var names: std.ArrayList([]const u8) = .empty;
    tryNames(b, &names, @embedFile("../src/families/qwen27/gdn_test.zig"));
    tryNames(b, &names, @embedFile("../src/families/qwen27/attention_plan.zig"));
    const plans = b.addRunArtifact(b.addTest(.{ .root_module = keep_module, .filters = names.items }));
    plans.has_side_effects = true;
    b.step("test-qwen27-plans-host", "Shared GDN and attention plans with no shaders or GPU").dependOn(&plans.step);

    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host });
    const equal = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen27_lanes_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    }), .filters = &.{"qwen27 speed:"} }));
    equal.has_side_effects = true;
    b.step("test-qwen27-equality-host", "Shared lanes drafted, resumed and concurrent equality on the fake target").dependOn(&equal.step);
    const resume_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const resume_api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = resume_lanes }} });
    const prompt_stats = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_prefill_stats_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = resume_lanes }, .{ .name = "engine_api", .module = resume_api } } });
    const prompt_stats_run = b.addRunArtifact(b.addTest(.{ .root_module = prompt_stats, .filters = &.{"qwen27 prefill stats:"} }));
    prompt_stats_run.has_side_effects = true;
    test_step.dependOn(&prompt_stats_run.step);
    b.step("test-qwen27-prefill-stats-host", "Completed prompt passes through the lane host and server mailbox without a GPU").dependOn(&prompt_stats_run.step);
    const resume_rules = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_resume.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{.{ .name = "engine_api", .module = resume_api }} });
    b.step("test-qwen27-resume-host", "Slot 0's in-place resume and rewind point: the cache's rule, with no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = resume_rules, .filters = &.{"qwen27 resume:"} })).step);
}

pub fn compileHost(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module) void {
    const ownership = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_engine.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "tensorfold", .module = engine }} });
    b.step("test-qwen-dense-route-host", "Existing 2B route and untied 9B and 27B route without weights").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ownership, .filters = &.{"a qwen3_5 checkpoint opens"} })).step);
    var dense_names: std.ArrayList([]const u8) = .empty;
    inline for (.{ "config_test.zig", "weights_test.zig", "checkpoint.zig", "projection.zig", "affine.zig", "geometry_test.zig" }) |file| tryNames(b, &dense_names, @embedFile("../src/families/qwen27/" ++ file));
    tryNames(b, &dense_names, @embedFile("../src/families/qwen3_5/config.zig"));
    b.step("test-qwen-dense-geometry-host", "Dense config and full-size packed headers without shaders or a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = dense_names.items })).step);
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_served.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    // pair refusals are decided before a model loads: the host's own tests run on CPU alone
    const served = b.step("test-qwen27-served-host", "Rank 1's named refusal and the pair's --vision refusal, no shaders or GPU");
    const served_run = b.addRunArtifact(b.addTest(.{ .root_module = host }));
    served_run.has_side_effects = true; // a rerun must re-execute the tests, not replay a cached pass
    served.dependOn(&served_run.step);
    const floor_logs = b.createModule(.{ .root_source_file = b.path("zig/qwen27_floor_logs.zig"), .target = b.graph.host });
    const floor_root = b.createModule(.{ .root_source_file = b.path("zig/qwen27_floor_entry_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen27_served", .module = host }, .{ .name = "tensorfold", .module = engine }, .{ .name = "qwen_weights_diagnostics", .module = floor_logs } } });
    if (b.graph.host.result.os.tag == .macos) floor_root.linkSystemLibrary("objc", .{});
    const floor_test = b.addTest(.{ .root_module = floor_root, .test_runner = .{ .path = b.path("zig/qwen_vision_weights_runner.zig"), .mode = .simple } });
    const floor_step = b.step("test-qwen27-prompt-floor-host", "Actual startup and lane constructor floor diagnostics without devices");
    for ([_][]const u8{ "16", "128" }) |value| {
        const run = b.addRunArtifact(floor_test);
        run.setEnvironmentVariable("TF_PROMPT_ROWS", value);
        run.has_side_effects = true;
        floor_step.dependOn(&run.step);
    }
    const minimax = b.createModule(.{ .root_source_file = b.path("zig/src/native/minimax_m3.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    b.step("test-minimax-info-host", "MiniMax logprob offers against its actual wrapped backend without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = minimax, .filters = &.{"MiniMax capabilities:"} })).step);
    const boundary = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen27_bank_boundary_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "tensorfold", .module = engine }, .{ .name = "metal", .module = metal } } }), .filters = &.{"qwen27 bank boundary:"} });
    b.step("test-qwen27-bank-boundary-host", "Runner pending-keep guards with no device or shader execution").dependOn(&b.addRunArtifact(boundary).step);
    const facts = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_metal_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    b.step("test-qwen27-facts-host", "Actual native window and copy facts with initialized recording fields").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = facts, .filters = &.{ "qwen27 window:", "draft sources: Metal Qwen27" } })).step);
    const grants = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_shared_policy_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    b.step("test-qwen27-grants-host", "Native shared draft policy counts granted and proposed nodes without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = grants })).step);
    const tree_host = b.addTest(.{ .root_module = engine, .filters = &.{"qwen27 window:"} });
    b.step("test-qwen27-draft-tree-host", "Real selector 31-node tree and verify parents without a GPU").dependOn(&b.addRunArtifact(tree_host).step);
    const object = b.addObject(.{ .name = "qwen27-speed-compile", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen27_speed_compile.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "qwen27_served", .module = host } },
    }) });
    _ = object.getEmittedBin();
    b.step("check-qwen27-speed-host", "Compile the actual Qwen27 startup and encoding without shaders").dependOn(&object.step);
}

fn tryNames(b: *std.Build, names: *std.ArrayList([]const u8), text: []const u8) void {
    var rest = text;
    while (std.mem.indexOf(u8, rest, "test \"")) |at| {
        rest = rest[at + 6 ..];
        const end = std.mem.indexOfScalar(u8, rest, '"').?;
        names.append(b.allocator, rest[0..end]) catch @panic("OOM");
        rest = rest[end + 1 ..];
    }
}
st regressions use no shaders, model or GPU execution.
const std = @import("std");
pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const real_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    const recording = b.createModule(.{ .root_source_file = b.path("zig/qwen27_quant_metal.zig"), .target = b.graph.host, .imports = &.{.{ .name = "real_metal", .module = real_metal }} });
    const quant_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const quant = b.createModule(.{ .root_source_file = b.path("zig/qwen27_quant_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "kernel_sources", .module = quant_sources } } });
    _ = @import("qwen27.zig").engineModules(b, b.graph.host, recording, quant_sources, quant);
    const quant_test = b.addTest(.{ .root_module = quant, .filters = &.{"qwen27 quant:"} });
    const quant_run = b.addRunArtifact(quant_test);
    test_step.dependOn(&quant_run.step);
    b.step("test-qwen27-quant-host", "Prepared head cache identity and prompt row capacity without a GPU").dependOn(&quant_run.step);
    const metrics = b.createModule(.{ .root_source_file = b.path("zig/src/metal/pass_metrics.zig"), .target = b.graph.host });
    b.step("test-qwen27-pass-metrics-host", "Pass timing and forwarding allocator without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = metrics })).step);
    const window = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_window.zig"), .target = b.graph.host });
    const taps = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/tap_gather.zig"), .target = b.graph.host });
    const pricing_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host });
    b.step("test-qwen27-shared-allocation-host", "All lane scheduling and recorder regressions without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pricing_lanes })).step);
    const allocated = b.createModule(.{ .root_source_file = b.path("zig/qwen27_allocation_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = pricing_lanes }} });
    const window_step = b.step("test-qwen27-window-host", "Device width, copied trees and counted zero-grant drafting without shaders");
    for ([_]*std.Build.Module{ window, taps, allocated }) |m| window_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    const rows = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_rows_test.zig"), .target = b.graph.host });
    b.step("test-qwen27-prompt-rows-host", "Device-aware prompt rows beside owned decoding streams without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = rows, .filters = &.{"qwen27 rows:"} })).step);
    const ane_policy = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/ane_policy.zig"), .target = b.graph.host });
    b.step("test-qwen27-ane-policy-host", "Neural Engine opt-in and tensor-unit chip policy without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ane_policy })).step);
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "metal", .module = metal }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"qwen27 speed:"} }));
    run.has_side_effects = true;
    b.step("test-qwen27-speed-host", "Prompt tap guards, attention admission and cache failure ownership").dependOn(&run.step);
    const fake = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_metal.zig"), .target = b.graph.host });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen27_speed_core.zig"), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = fake }} });
    const pass = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_pass_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core } } });
    b.step("test-qwen27-pass-host", "Count actual draft scratch allocations without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pass, .filters = &.{"qwen27 pass:"} })).step);
    const memory = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_memory_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core } } });
    const memory_run = b.addRunArtifact(b.addTest(.{ .root_module = memory, .filters = &.{"qwen27 memory:"} }));
    test_step.dependOn(&memory_run.step);
    b.step("test-qwen27-memory-host", "Prompt scratch and working-set fit without a GPU").dependOn(&memory_run.step);
    const sources = b.createModule(.{ .root_source_file = b.addWriteFiles().add("qwen27-fake-source.zig", "pub const core_deltanet = \"\";\n"), .target = b.graph.host });
    const delta = b.createModule(.{ .root_source_file = b.path("zig/src/core/deltanet_kernels.zig"), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = fake }} });
    delta.addImport("kernel_sources", sources);
    const keep_module = b.createModule(.{
        .root_source_file = b.path("zig/src/qwen27_keep_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core }, .{ .name = "core_delta", .module = delta } },
    });
    const bank_module = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_bank_test.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core }, .{ .name = "core_delta", .module = delta } } });
    b.step("test-qwen27-bank-host", "Actual DeltaNet bank ownership with a recording device, no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = bank_module, .filters = &.{"qwen27 bank:"} })).step);
    const keep = b.addRunArtifact(b.addTest(.{ .root_module = keep_module, .filters = &.{"qwen27 speed:"} }));
    keep.has_side_effects = true;
    b.step("test-qwen27-keep-host", "Actual shared round keep with a recording Metal facade").dependOn(&keep.step);
    var names: std.ArrayList([]const u8) = .empty;
    tryNames(b, &names, @embedFile("../src/families/qwen27/gdn_test.zig"));
    tryNames(b, &names, @embedFile("../src/families/qwen27/attention_plan.zig"));
    const plans = b.addRunArtifact(b.addTest(.{ .root_module = keep_module, .filters = names.items }));
    plans.has_side_effects = true;
    b.step("test-qwen27-plans-host", "Shared GDN and attention plans with no shaders or GPU").dependOn(&plans.step);

    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host });
    const equal = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen27_lanes_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    }), .filters = &.{"qwen27 speed:"} }));
    equal.has_side_effects = true;
    b.step("test-qwen27-equality-host", "Shared lanes drafted, resumed and concurrent equality on the fake target").dependOn(&equal.step);
    const resume_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const resume_api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = resume_lanes }} });
    const prompt_stats = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_prefill_stats_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = resume_lanes }, .{ .name = "engine_api", .module = resume_api } } });
    const prompt_stats_run = b.addRunArtifact(b.addTest(.{ .root_module = prompt_stats, .filters = &.{"qwen27 prefill stats:"} }));
    prompt_stats_run.has_side_effects = true;
    test_step.dependOn(&prompt_stats_run.step);
    b.step("test-qwen27-prefill-stats-host", "Completed prompt passes through the lane host and server mailbox without a GPU").dependOn(&prompt_stats_run.step);
    const resume_rules = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_resume.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{.{ .name = "engine_api", .module = resume_api }} });
    b.step("test-qwen27-resume-host", "Slot 0's in-place resume and rewind point: the cache's rule, with no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = resume_rules, .filters = &.{"qwen27 resume:"} })).step);
}

pub fn compileHost(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module) void {
    const ownership = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_engine.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "tensorfold", .module = engine }} });
    b.step("test-qwen-dense-route-host", "Existing 2B route and untied 9B and 27B route without weights").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ownership, .filters = &.{"a qwen3_5 checkpoint opens"} })).step);
    var dense_names: std.ArrayList([]const u8) = .empty;
    inline for (.{ "config_test.zig", "weights_test.zig", "checkpoint.zig", "projection.zig", "affine.zig", "geometry_test.zig" }) |file| tryNames(b, &dense_names, @embedFile("../src/families/qwen27/" ++ file));
    tryNames(b, &dense_names, @embedFile("../src/families/qwen3_5/config.zig"));
    b.step("test-qwen-dense-geometry-host", "Dense config and full-size packed headers without shaders or a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = dense_names.items })).step);
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_served.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    // pair refusals are decided before a model loads: the host's own tests run on CPU alone
    const served = b.step("test-qwen27-served-host", "Rank 1's named refusal and the pair's --vision refusal, no shaders or GPU");
    const served_run = b.addRunArtifact(b.addTest(.{ .root_module = host }));
    served_run.has_side_effects = true; // a rerun must re-execute the tests, not replay a cached pass
    served.dependOn(&served_run.step);
    const floor_logs = b.createModule(.{ .root_source_file = b.path("zig/qwen27_floor_logs.zig"), .target = b.graph.host });
    const floor_root = b.createModule(.{ .root_source_file = b.path("zig/qwen27_floor_entry_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen27_served", .module = host }, .{ .name = "tensorfold", .module = engine }, .{ .name = "qwen_weights_diagnostics", .module = floor_logs } } });
    if (b.graph.host.result.os.tag == .macos) floor_root.linkSystemLibrary("objc", .{});
    const floor_test = b.addTest(.{ .root_module = floor_root, .test_runner = .{ .path = b.path("zig/qwen_vision_weights_runner.zig"), .mode = .simple } });
    const floor_step = b.step("test-qwen27-prompt-floor-host", "Actual startup and lane constructor floor diagnostics without devices");
    for ([_][]const u8{ "16", "128" }) |value| {
        const run = b.addRunArtifact(floor_test);
        run.setEnvironmentVariable("TF_PROMPT_ROWS", value);
        run.has_side_effects = true;
        floor_step.dependOn(&run.step);
    }
    const minimax = b.createModule(.{ .root_source_file = b.path("zig/src/native/minimax_m3.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    b.step("test-minimax-info-host", "MiniMax logprob offers against its actual wrapped backend without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = minimax, .filters = &.{"MiniMax capabilities:"} })).step);
    const boundary = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen27_bank_boundary_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "tensorfold", .module = engine }, .{ .name = "metal", .module = metal } } }), .filters = &.{"qwen27 bank boundary:"} });
    b.step("test-qwen27-bank-boundary-host", "Runner pending-keep guards with no device or shader execution").dependOn(&b.addRunArtifact(boundary).step);
    const facts = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_metal_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    b.step("test-qwen27-facts-host", "Actual native window and copy facts with initialized recording fields").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = facts, .filters = &.{ "qwen27 window:", "draft sources: Metal Qwen27" } })).step);
    const grants = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_shared_policy_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    b.step("test-qwen27-grants-host", "Native shared draft policy counts granted and proposed nodes without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = grants })).step);
    const tree_host = b.addTest(.{ .root_module = engine, .filters = &.{"qwen27 window:"} });
    b.step("test-qwen27-draft-tree-host", "Real selector 31-node tree and verify parents without a GPU").dependOn(&b.addRunArtifact(tree_host).step);
    const object = b.addObject(.{ .name = "qwen27-speed-compile", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen27_speed_compile.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "qwen27_served", .module = host } },
    }) });
    _ = object.getEmittedBin();
    b.step("check-qwen27-speed-host", "Compile the actual Qwen27 startup and encoding without shaders").dependOn(&object.step);
}

fn tryNames(b: *std.Build, names: *std.ArrayList([]const u8), text: []const u8) void {
    var rest = text;
    while (std.mem.indexOf(u8, rest, "test \"")) |at| {
        rest = rest[at + 6 ..];
        const end = std.mem.indexOfScalar(u8, rest, '"').?;
        names.append(b.allocator, rest[0..end]) catch @panic("OOM");
        rest = rest[end + 1 ..];
    }
}
st regressions use no shaders, model or GPU execution.
const std = @import("std");
pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const real_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    const recording = b.createModule(.{ .root_source_file = b.path("zig/qwen27_quant_metal.zig"), .target = b.graph.host, .imports = &.{.{ .name = "real_metal", .module = real_metal }} });
    const quant_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const quant = b.createModule(.{ .root_source_file = b.path("zig/qwen27_quant_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = recording }, .{ .name = "kernel_sources", .module = quant_sources } } });
    _ = @import("qwen27.zig").engineModules(b, b.graph.host, recording, quant_sources, quant);
    const quant_test = b.addTest(.{ .root_module = quant, .filters = &.{"qwen27 quant:"} });
    const quant_run = b.addRunArtifact(quant_test);
    test_step.dependOn(&quant_run.step);
    b.step("test-qwen27-quant-host", "Prepared head cache identity and prompt row capacity without a GPU").dependOn(&quant_run.step);
    const metrics = b.createModule(.{ .root_source_file = b.path("zig/src/metal/pass_metrics.zig"), .target = b.graph.host });
    b.step("test-qwen27-pass-metrics-host", "Pass timing and forwarding allocator without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = metrics })).step);
    const window = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_window.zig"), .target = b.graph.host });
    const taps = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/tap_gather.zig"), .target = b.graph.host });
    const pricing_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host });
    b.step("test-qwen27-shared-allocation-host", "All lane scheduling and recorder regressions without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pricing_lanes })).step);
    const allocated = b.createModule(.{ .root_source_file = b.path("zig/qwen27_allocation_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = pricing_lanes }} });
    const window_step = b.step("test-qwen27-window-host", "Device width, copied trees and counted zero-grant drafting without shaders");
    for ([_]*std.Build.Module{ window, taps, allocated }) |m| window_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    const rows = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_rows_test.zig"), .target = b.graph.host });
    b.step("test-qwen27-prompt-rows-host", "Device-aware prompt rows beside owned decoding streams without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = rows, .filters = &.{"qwen27 rows:"} })).step);
    const ane_policy = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/ane_policy.zig"), .target = b.graph.host });
    b.step("test-qwen27-ane-policy-host", "Neural Engine opt-in and tensor-unit chip policy without shaders").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ane_policy })).step);
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "metal", .module = metal }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"qwen27 speed:"} }));
    run.has_side_effects = true;
    b.step("test-qwen27-speed-host", "Prompt tap guards, attention admission and cache failure ownership").dependOn(&run.step);
    const fake = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_speed_metal.zig"), .target = b.graph.host });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen27_speed_core.zig"), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = fake }} });
    const pass = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_pass_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core } } });
    b.step("test-qwen27-pass-host", "Count actual draft scratch allocations without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pass, .filters = &.{"qwen27 pass:"} })).step);
    const memory = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_memory_test.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core } } });
    const memory_run = b.addRunArtifact(b.addTest(.{ .root_module = memory, .filters = &.{"qwen27 memory:"} }));
    test_step.dependOn(&memory_run.step);
    b.step("test-qwen27-memory-host", "Prompt scratch and working-set fit without a GPU").dependOn(&memory_run.step);
    const sources = b.createModule(.{ .root_source_file = b.addWriteFiles().add("qwen27-fake-source.zig", "pub const core_deltanet = \"\";\n"), .target = b.graph.host });
    const delta = b.createModule(.{ .root_source_file = b.path("zig/src/core/deltanet_kernels.zig"), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = fake }} });
    delta.addImport("kernel_sources", sources);
    const keep_module = b.createModule(.{
        .root_source_file = b.path("zig/src/qwen27_keep_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core }, .{ .name = "core_delta", .module = delta } },
    });
    const bank_module = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_bank_test.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "core", .module = core }, .{ .name = "core_delta", .module = delta } } });
    b.step("test-qwen27-bank-host", "Actual DeltaNet bank ownership with a recording device, no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = bank_module, .filters = &.{"qwen27 bank:"} })).step);
    const keep = b.addRunArtifact(b.addTest(.{ .root_module = keep_module, .filters = &.{"qwen27 speed:"} }));
    keep.has_side_effects = true;
    b.step("test-qwen27-keep-host", "Actual shared round keep with a recording Metal facade").dependOn(&keep.step);
    var names: std.ArrayList([]const u8) = .empty;
    tryNames(b, &names, @embedFile("../src/families/qwen27/gdn_test.zig"));
    tryNames(b, &names, @embedFile("../src/families/qwen27/attention_plan.zig"));
    const plans = b.addRunArtifact(b.addTest(.{ .root_module = keep_module, .filters = names.items }));
    plans.has_side_effects = true;
    b.step("test-qwen27-plans-host", "Shared GDN and attention plans with no shaders or GPU").dependOn(&plans.step);

    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host });
    const equal = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen27_lanes_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "lanes", .module = lanes }},
    }), .filters = &.{"qwen27 speed:"} }));
    equal.has_side_effects = true;
    b.step("test-qwen27-equality-host", "Shared lanes drafted, resumed and concurrent equality on the fake target").dependOn(&equal.step);
    const resume_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const resume_api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = resume_lanes }} });
    const prompt_stats = b.createModule(.{ .root_source_file = b.path("zig/src/qwen27_prefill_stats_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = resume_lanes }, .{ .name = "engine_api", .module = resume_api } } });
    const prompt_stats_run = b.addRunArtifact(b.addTest(.{ .root_module = prompt_stats, .filters = &.{"qwen27 prefill stats:"} }));
    prompt_stats_run.has_side_effects = true;
    test_step.dependOn(&prompt_stats_run.step);
    b.step("test-qwen27-prefill-stats-host", "Completed prompt passes through the lane host and server mailbox without a GPU").dependOn(&prompt_stats_run.step);
    const resume_rules = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_resume.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{.{ .name = "engine_api", .module = resume_api }} });
    b.step("test-qwen27-resume-host", "Slot 0's in-place resume and rewind point: the cache's rule, with no GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = resume_rules, .filters = &.{"qwen27 resume:"} })).step);
}

pub fn compileHost(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module) void {
    const ownership = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_engine.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "tensorfold", .module = engine }} });
    b.step("test-qwen-dense-route-host", "Existing 2B route and untied 9B and 27B route without weights").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ownership, .filters = &.{"a qwen3_5 checkpoint opens"} })).step);
    var dense_names: std.ArrayList([]const u8) = .empty;
    inline for (.{ "config_test.zig", "weights_test.zig", "checkpoint.zig", "projection.zig", "affine.zig", "geometry_test.zig" }) |file| tryNames(b, &dense_names, @embedFile("../src/families/qwen27/" ++ file));
    tryNames(b, &dense_names, @embedFile("../src/families/qwen3_5/config.zig"));
    b.step("test-qwen-dense-geometry-host", "Dense config and full-size packed headers without shaders or a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = dense_names.items })).step);
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_served.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    // pair refusals are decided before a model loads: the host's own tests run on CPU alone
    const served = b.step("test-qwen27-served-host", "Rank 1's named refusal and the pair's --vision refusal, no shaders or GPU");
    const served_run = b.addRunArtifact(b.addTest(.{ .root_module = host }));
    served_run.has_side_effects = true; // a rerun must re-execute the tests, not replay a cached pass
    served.dependOn(&served_run.step);
>>>>>>> 0945dd765 (qwen27: serve the 27B pair, refuse what a pair cannot keep, and die with the peer)
    const floor_logs = b.createModule(.{ .root_source_file = b.path("zig/qwen27_floor_logs.zig"), .target = b.graph.host });
    const floor_root = b.createModule(.{ .root_source_file = b.path("zig/qwen27_floor_entry_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "qwen27_served", .module = host }, .{ .name = "tensorfold", .module = engine }, .{ .name = "qwen_weights_diagnostics", .module = floor_logs } } });
    if (b.graph.host.result.os.tag == .macos) floor_root.linkSystemLibrary("objc", .{});
    const floor_test = b.addTest(.{ .root_module = floor_root, .test_runner = .{ .path = b.path("zig/qwen_vision_weights_runner.zig"), .mode = .simple } });
    const floor_step = b.step("test-qwen27-prompt-floor-host", "Actual startup and lane constructor floor diagnostics without devices");
    for ([_][]const u8{ "16", "128" }) |value| {
        const run = b.addRunArtifact(floor_test);
        run.setEnvironmentVariable("TF_PROMPT_ROWS", value);
        run.has_side_effects = true;
        floor_step.dependOn(&run.step);
    }
    const minimax = b.createModule(.{ .root_source_file = b.path("zig/src/native/minimax_m3.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api } } });
    b.step("test-minimax-info-host", "MiniMax logprob offers and draft reservation against its actual wrapped backend without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = minimax, .filters = &.{ "MiniMax capabilities:", "minimax_m3 budget: drafting reserves shared taps and every stream" } })).step);
    const boundary = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen27_bank_boundary_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "tensorfold", .module = engine }, .{ .name = "metal", .module = metal } } }), .filters = &.{"qwen27 bank boundary:"} });
    b.step("test-qwen27-bank-boundary-host", "Runner pending-keep guards with no device or shader execution").dependOn(&b.addRunArtifact(boundary).step);
    const facts = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_metal_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    b.step("test-qwen27-facts-host", "Actual native window and copy facts with initialized recording fields").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = facts, .filters = &.{ "qwen27 window:", "draft sources: Metal Qwen27" } })).step);
    const grants = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_shared_policy_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    b.step("test-qwen27-grants-host", "Native shared draft policy counts granted and proposed nodes without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = grants })).step);
    const tree_host = b.addTest(.{ .root_module = engine, .filters = &.{"qwen27 window:"} });
    b.step("test-qwen27-draft-tree-host", "Real selector 31-node tree and verify parents without a GPU").dependOn(&b.addRunArtifact(tree_host).step);
    const object = b.addObject(.{ .name = "qwen27-speed-compile", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/qwen27_speed_compile.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "qwen27_served", .module = host } },
    }) });
    _ = object.getEmittedBin();
    b.step("check-qwen27-speed-host", "Compile the actual Qwen27 startup and encoding without shaders").dependOn(&object.step);
}

fn handoffCompile(b: *std.Build, target: std.Build.ResolvedTarget, metal: *std.Build.Module, engine: *std.Build.Module, api: *std.Build.Module, host: *std.Build.Module) void {
    const comparison_object = b.addObject(.{ .name = "handoff-comparison-compile", .root_module = b.createModule(.{ .root_source_file = b.path("zig/handoff_comparison_compile.zig"), .target = target, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "qwen27_served", .module = host }, .{ .name = "fabric", .module = engine.import_table.get("fabric").? } } }) });
    _ = comparison_object.getEmittedBin();
    b.step("check-handoff-comparison-host", "Compile all comparison executable modes without shaders or devices").dependOn(&comparison_object.step);
}

fn handoffComparisons(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module, api: *std.Build.Module, host: *std.Build.Module) void {
    const comparisons = b.createModule(.{ .root_source_file = b.path("zig/handoff_comparison_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "qwen27_served", .module = host }, .{ .name = "fabric", .module = engine.import_table.get("fabric").? } } });
    b.step("test-handoff-comparison-host", "Exact handoff comparisons and pinned geometry without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = comparisons, .filters = &.{"handoff comparison:"} })).step);
}

/// The production served cache policy, without the served suite's GPU startup paths.
fn fullCacheHost(
    b: *std.Build,
    engine: *std.Build.Module,
    api: *std.Build.Module,
    metal: *std.Build.Module,
    living: *std.Build.Module,
) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/native/qwen27_full_cache_host_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "tensorfold", .module = engine },
            .{ .name = "engine_api", .module = api },
            .{ .name = "metal", .module = metal },
            .{ .name = "living", .module = living },
        },
    });
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_served.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "living", .module = living } } });
    handoffComparisons(b, metal, engine, api, host);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const step = b.step("test-qwen27-reply-cache-host", "Served full-cache warm and history resumes without GPU work");
    step.dependOn(&run.step);
}

fn tryNames(b: *std.Build, names: *std.ArrayList([]const u8), text: []const u8) void {
    var rest = text;
    while (std.mem.indexOf(u8, rest, "test \"")) |at| {
        rest = rest[at + 6 ..];
        const end = std.mem.indexOfScalar(u8, rest, '"').?;
        names.append(b.allocator, rest[0..end]) catch @panic("OOM");
        rest = rest[end + 1 ..];
    }
}

/// DSpine's portable contracts share the real engine types and run no shader or device work.
fn dspineHost(b: *std.Build, engine: *std.Build.Module) void {
    const dspine = b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = &.{ "DSpine config:", "DSpine 27B", "DSpine inventory:", "DSpine host", "DSpine mask:", "DSpine table:", "DSpine narrowed:", "DSpine checkpoint:", "DSpine TG:", "DSpine kernel parameter" } }));
    b.step("test-qwen27-dspine-host", "DSpine checkpoint, bridge, table and mask contracts without a GPU").dependOn(&dspine.step);
    const api = engine.import_table.get("engine_api").?;
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "metal", .module = engine.import_table.get("metal").? }, .{ .name = "tensorfold", .module = engine }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = engine.import_table.get("lanes").? } };
    const info = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_dspine_info_test.zig"), .target = b.graph.host, .link_libc = true, .imports = imports });
    b.step("test-qwen27-dspine-info-host", "DFlash and DSpine KV metadata from loaded dimensions without a device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = info })).step);
    if (b.graph.host.result.os.tag == .macos) return;
    const grants = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_shared_policy_test.zig"), .target = b.graph.host, .link_libc = true, .imports = imports });
    b.step("test-qwen27-grants-host", "Shared native draft grants and path scores without a device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = grants })).step);
}

/// The existing recording facade keeps portable lane-policy tests off Darwin system calls.
fn dspineRecording(b: *std.Build) *std.Build.Module {
    const target = b.graph.host;
    const metal = b.createModule(.{ .root_source_file = b.path("zig/residency_recording_metal.zig"), .target = target });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .link_libc = true });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const fabric = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    fabric.addImport("verbs", @import("tp.zig").verbsModule(b, target, .Debug));
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const engine = b.createModule(.{ .root_source_file = b.path("zig/src/tensorfold.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{
        .{ .name = "metal", .module = metal },
        .{ .name = "lanes", .module = lanes },
        .{ .name = "fabric", .module = fabric },
        .{ .name = "engine_api", .module = api },
        .{ .name = "kernel_sources", .module = sources },
    } });
    engine.addImport("core", engine);
    engine.addImport("exl3_proj", engine);
    engine.addImport("exl3_quant", @import("exl3_quant.zig").engineModule(b, target, .Debug, metal, sources, engine));
    engine.addImport("inkling2_small_ops_plan", b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/small_ops_plan.zig"), .target = target, .optimize = .Debug }));
    _ = @import("qwen27.zig").engineModules(b, target, metal, sources, engine);
    return engine;
}

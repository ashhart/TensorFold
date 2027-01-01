//! Dense Qwen4 host checks and a separate opt-in Metal device gate.
const std = @import("std");
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module, api: *std.Build.Module) *std.Build.Module {
    const graph = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = target, .optimize = optimize });
    const ngram = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = target, .optimize = optimize });
    const shared = b.createModule(.{ .root_source_file = b.path("zig/qwen4_qwen27_dflash.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    const root = if (@import("pure_engine.zig").isPure(b)) "zig/qwen4_pure_family.zig" else "zig/qwen4_family.zig";
    const family = b.createModule(.{ .root_source_file = b.path(root), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "hybrid_graph", .module = graph }, .{ .name = "hybrid_ngram", .module = ngram }, .{ .name = "qwen27_dflash", .module = shared } } });
    family.addImport("engine_api", api);
    family.addImport("flashnext_sources", b.createModule(.{ .root_source_file = b.path("zig/qwen4_flashnext_sources.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    return family;
}
const flags: []const []const u8 = &.{ "-std=c++17", "-fno-fast-math", "-ffp-contract=off" };
pub fn metalNative(b: *std.Build, target: std.Build.ResolvedTarget, native: *std.Build.Module) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_metal.zig"), .target = target, .optimize = native.optimize, .imports = &.{.{ .name = "owner", .module = native.import_table.get("tensorfold").? }} });
    const api = native.import_table.get("engine_api") orelse native.import_table.get("tensorfold").?.import_table.get("engine_api").?;
    core.addImport("engine_api", api);
    if (native.import_table.get("contract")) |contract| core.addImport("contract", contract);
    const family = module(b, target, native.optimize orelse .Debug, core, core.import_table.get("engine_api").?);
    // the engine's owner module holds the qwen27 DFlash files already: Qwen4 reads them through it
    family.addImport("qwen27_dflash", b.createModule(.{ .root_source_file = b.path("zig/qwen4_qwen27_dflash_owner.zig"), .target = target, .optimize = native.optimize, .imports = &.{.{ .name = "owner", .module = native.import_table.get("tensorfold").? }} }));
    native.addImport("qwen4", family);
}
/// Fused UTQ dispatches against the separate kernels of the same engine, on this Mac's GPU.
pub fn utqFusedGpu(b: *std.Build, target: std.Build.ResolvedTarget, engine: *std.Build.Module) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_metal.zig"), .target = target, .optimize = .ReleaseSafe, .imports = &.{.{ .name = "owner", .module = engine }} });
    const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_utq_fused_gpu.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = engine.import_table.get("metal").? } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.has_side_effects = true;
    b.step("test-qwen4-utq-fused-gpu", "Run live Apple Silicon GPU parity tests for Qwen4's fused UTQ dispatches").dependOn(&run.step);
}
pub fn steps(b: *std.Build, parent: *std.Build.Step) void {
    @import("qwen4_cuda_prefill_host.zig").steps(b, parent);
    const fixture_compile = @import("qwen4_ngram_fixture.zig").steps(b); // checks device EXL3 support
    @import("qwen4_projection_order.zig").steps(b);
    // The Vulkan QSA PARTS loop's barrier-batching contract, pinned to the shader source.
    const qsa_parts_files = b.addWriteFiles();
    _ = qsa_parts_files.addCopyFile(b.path("zig/kernels/vulkan/qwen4_qsa.comp"), "qwen4_qsa.comp");
    const qsa_parts_contract = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/vulkan/contract_qwen4_qsa_parts.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "qsa_shader", .module = b.createModule(.{
            .root_source_file = qsa_parts_files.add("qsa_shader_source.zig", "pub const source = @embedFile(\"qwen4_qsa.comp\");"),
        }) }},
    }) });
    const qsa_parts_step = b.step("test-qwen4-qsa-parts-contract-host", "The Vulkan Qwen4 QSA PARTS barrier batching and arithmetic order, pinned to the shader source");
    qsa_parts_step.dependOn(&b.addRunArtifact(qsa_parts_contract).step);
    parent.dependOn(qsa_parts_step);
    const split = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/weight_only_split.zig"), .target = b.graph.host }) });
    b.step("test-weight-only-split-host", "Small-row split planner dimensions, partial bounds and ragged widths").dependOn(&b.addRunArtifact(split).step);
    const qualification = b.createModule(.{ .root_source_file = b.path("zig/qwen4_small_row_host.zig"), .target = b.graph.host, .link_libc = true });
    b.step("test-qwen4-small-row-host", "Production NAX loader and strict block byte qualification without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qualification })).step);
    // ReleaseSafe keeps every runtime check and runs this host gate in minutes less than Debug (#2242).
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    qualification.addImport("core", core);
    const off = b.createModule(.{ .root_source_file = b.path("zig/weight_only_metal_off_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    b.step("test-weight-only-metal-off-host", "Production default constructors and dispatch traces against frozen main without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = off })).step);
    core.addImport("lanes", b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host }));
    core.addImport("engine_api", b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .imports = &.{.{ .name = "lanes", .module = core.import_table.get("lanes").? }} }));
    const family = module(b, b.graph.host, .ReleaseSafe, core, core.import_table.get("engine_api").?);
    const m = family;
    // Admission tests read routed fixtures through the family's n-gram and graph modules.
    for ([_]*std.Build.Module{ qualification, off }) |root| for ([_][]const u8{ "hybrid_graph", "hybrid_ngram" }) |name| root.addImport(name, family.import_table.get(name).?);
    b.step("test-qwen4-stream-capacity-host", "Qwen4 64-stream bounds, packing and host parity").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 64 streams:"} })).step);
    b.step("test-qwen4-scratch-host", "CUDA scratch lifetimes, alias controls and TFQ reservation savings")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 scratch lifetime:"} })).step);
    const tfp6_schedule = module(b, b.graph.host, .ReleaseSafe, core, core.import_table.get("engine_api").?);
    tfp6_schedule.root_source_file = b.path("zig/qwen4_tfp6_schedule_host.zig");
    const schedule_run = b.addRunArtifact(b.addTest(.{ .root_module = tfp6_schedule, .filters = &.{"Qwen4 TFP6 scheduling:"} }));
    schedule_run.has_side_effects = true;
    b.step("test-qwen4-tfp6-schedule-host", "Exact TFP6 padded-grid scheduling through the real production emitter").dependOn(&schedule_run.step);
    const inframe = b.step("test-qwen4-inframe-mtp-host", "Barrier-free HC encoder twins and the in-frame MTP interleave without a GPU");
    const inframe_unit = module(b, b.graph.host, .ReleaseSafe, core, core.import_table.get("engine_api").?);
    inframe_unit.root_source_file = b.path("zig/qwen4_inframe_mtp_host.zig");
    inframe.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = inframe_unit })).step);
    const q8_move = b.createModule(.{ .root_source_file = b.path("zig/qwen4_enable_q8_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "hybrid_graph", .module = family.import_table.get("hybrid_graph").? }, .{ .name = "hybrid_ngram", .module = family.import_table.get("hybrid_ngram").? }, .{ .name = "qwen27_dflash", .module = family.import_table.get("qwen27_dflash").? } } });
    q8_move.addImport("flashnext_sources", family.import_table.get("flashnext_sources").?);
    const q8_run = b.addRunArtifact(b.addTest(.{ .root_module = q8_move, .filters = &.{"Qwen4 Q8 move:"} }));
    q8_run.has_side_effects = true;
    b.step("test-qwen4-enable-q8-host", "Frozen main Q8 branches, callbacks and body tokens without a GPU").dependOn(&q8_run.step);
    parent.dependOn(&q8_run.step);
    @import("qwen4_projection_order.zig").wire(b, m);
    m.addCSourceFile(.{ .file = b.path("zig/tests/qwen4/weight_only_wide_host.cpp"), .flags = flags });
    @import("qwen4_hc_host.zig").wire(b, m);
    @import("qwen4_gdn_host.zig").wire(b, m);
    @import("qwen4_gdn_fast_host.zig").wire(b, m);
    @import("qwen4_gdn_cuda_host.zig").wire(b, m);
    @import("qwen4_ple_host.zig").wire(b, m);
    @import("qwen4_ple_cuda_host.zig").wire(b, m);
    @import("qwen4_qsa_norm_host.zig").wire(b, m);
    @import("qwen4_qsa_stage_host.zig").wire(b, m);
    @import("qwen4_qsa_scores_host.zig").wire(b, m);
    @import("qwen4_qsa_paged_host.zig").wire(b, m);
    @import("qwen4_qsa_select_host.zig").wire(b, m);
    @import("qwen4_qsa_attn_host.zig").wire(b, m);
    @import("qwen4_node_attention_host.zig").wire(b, m);
    @import("qwen4_cuda_attention_host.zig").wire(b, m);
    m.addCSourceFile(.{ .file = b.path("zig/tests/qwen4/exlr8_host.cpp"), .flags = flags });
    @import("qwen4_exlr8_host.zig").wire(b, m);
    const ngram_fixture = @import("qwen4_ngram_fixture.zig").host(b, core, family);
    parent.dependOn(ngram_fixture);
    const exl3_step = b.step("test-qwen4-exl3-host", "Qwen4 EXL3 Mia-AiLab MCG, MUL1 and inline BF16 PLE admission");
    exl3_step.dependOn(ngram_fixture);
    exl3_step.dependOn(fixture_compile);
    exl3_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 EXL3"} })).step);
    const preflight_step = b.step("test-qwen4-exlr8-preflight-host", "Selected EXLR8 ownership and named corruption refusals");
    preflight_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 EXLR8 experts: selected", "Qwen4 EXLR8 experts: variant" } })).step);
    const expert_step = b.step("test-qwen4-exlr8-host", "Selected EXLR8 profiles, exact unit packing and GPU template selection");
    expert_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 EXLR8 experts:"} })).step);
    @import("qwen4_dflash2_cuda_host.zig").wire(b, m);
    @import("qwen4_dflash2_metal_host.zig").wire(b, m);
    @import("qwen4_coupled_metal_host.zig").wire(b, m);
    const coupled_filters: []const []const u8 = &.{ "Qwen4 coupled verify", "Qwen4 drawer recording", "Qwen4 mapped" };
    const coupled_step = b.step("test-qwen4-coupled-verify-host", "Coupled-verify Metal kernels as host threadgroups");
    coupled_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = coupled_filters })).step);
    b.step("test-qwen4-dflash2-gather-host", "Draft tap bytes, deferred frames and unchanged proposal lattices")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "DFlash2 Metal gather:", "DFlash2 gather:" } })).step);
    const metal_draft = b.step("test-qwen4-dflash2-metal-host", "Actual scalar Metal bodies against the serial host kernels");
    metal_draft.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"DFlash2 Metal"} })).step);
    b.step("test-qwen4-dflash2-rope-host", "Exact DFlash2 host trig tables and translated Metal/CUDA RoPE").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"DFlash2 RoPE"} })).step);
    const startup_run = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 DFlash2 startup:"} }));
    b.step("test-qwen4-dflash2-unpriced-startup-host", "Actual Qwen4 lane startup with lone-only DFlash2").dependOn(&startup_run.step);
    const draft = b.step("test-qwen4-dflash2-host", "DFlash2 binding, kernels and exact synthetic lanes without a GPU");
    _ = @import("shard_helper.zig").attach(b, draft, b.addTest(.{ .root_module = m, .filters = &.{"DFlash2"} }), 4);
    // Shared qwen27 DFlash tests ran inside the family before it imported them by name.
    const shared = b.addRunArtifact(b.addTest(.{ .root_module = m.import_table.get("qwen27_dflash").? }));
    b.step("test-dflash-schedule-host", "Shared DFlash2 contracts without a Metal module").dependOn(&shared.step);
    b.step("test-qwen4-readout-host", "Readout capture layout, untraced Metal refusal and default tap ownership").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 features:", "Qwen4 DFlash2 taps:" } })).step);
    b.step("test-qwen4-verifier-reuse-host", "Persistent Qwen4 verifier layout and lane lifetimes").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 graph:", "Qwen4 drafted lanes:", "Qwen4 frames:", "Qwen4 lanes:" } })).step);
    const refusal = b.createModule(.{ .root_source_file = b.path("zig/qwen4_unpriced_startup_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true, .link_libcpp = m.link_libcpp });
    var refusal_imports = m.import_table.iterator();
    while (refusal_imports.next()) |item| refusal.addImport(item.key_ptr.*, item.value_ptr.*);
    refusal.link_objects.appendSlice(b.allocator, m.link_objects.items) catch @panic("out of memory");
    refusal.include_dirs.appendSlice(b.allocator, m.include_dirs.items) catch @panic("out of memory");
    const refusal_run = b.addRunArtifact(b.addTest(.{ .root_module = refusal, .filters = &.{"Qwen4 unpriced MTP startup:"}, .test_runner = .{ .path = b.path("zig/lane_start_runner.zig"), .mode = .simple } }));
    b.step("test-qwen4-metal-admission-host", "Qwen4 Metal 3 kernels under TF_METAL4, MTP lane budgets, TFQ admission on 64 GiB").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 Metal 4 kernels:", "Qwen4 MTP budget:", "Qwen4 TFQ admission:" } })).step);
    b.step("test-qwen4-mtp-fp8-host", "Qwen4 MTP checkpoint extents, placement, FP8 packing and one-row routing")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 MTP", "Qwen4 safetensors MoE:" } })).step);
    const mtp_startup = b.step("test-qwen4-mtp-startup-host", "Default MTP startup and unpriced explicit shared-depth refusal");
    mtp_startup.dependOn(&refusal_run.step);
    mtp_startup.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 native host: a pack's MTP head"} })).step);
    b.step("test-qwen4-aggregate-prefill-host", "Opt-in Qwen4 CUDA aggregate prefill scheduling, drafter streaming and solo byte parity").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 aggregate prefill:"} })).step);
    b.step("test-qwen4-64-streams-host", "Qwen4 aggregate prefill at 32 and 64 lanes and batched Metal QSA bounds at 64 streams").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 aggregate prefill:", "Qwen4 Metal batch bounds:" } })).step);
    const drafter_sync = b.step("test-qwen4-drafter-sync-host", "Coalesced Qwen4 CUDA DFlash2/MTP host-readback regressions in Debug and ReleaseSafe");
    const sync_filters: []const []const u8 = &.{ "Qwen4 DFlash2 CUDA", "Qwen4 DFlash2 batched lattices:", "Qwen4 MTP experts:" };
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |opt| {
        const sync_unit = module(b, b.graph.host, opt, core, core.import_table.get("engine_api").?);
        sync_unit.root_source_file = b.path("zig/qwen4_drafter_sync_host.zig");
        drafter_sync.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sync_unit, .filters = sync_filters })).step);
    }
    drafter_sync.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 MTP prompt:"} })).step);
    const spec_len = b.step("test-qwen4-spec-prompt-len-host", "Drafts after 1 + K token prompts and chunks equal plain, Debug and ReleaseSafe");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |opt| {
        const unit = module(b, b.graph.host, opt, core, core.import_table.get("engine_api").?);
        unit.root_source_file = b.path("zig/qwen4_spec_prompt_len_host.zig");
        unit.link_objects.appendSlice(b.allocator, m.link_objects.items) catch @panic("out of memory");
        unit.include_dirs.appendSlice(b.allocator, m.include_dirs.items) catch @panic("out of memory");
        unit.link_libcpp = m.link_libcpp;
        spec_len.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = unit, .filters = &.{"Qwen4 spec prompt lengths:"} })).step);
    }
    b.step("test-qwen4-metal-outgate-host", "Qwen4 Metal attention output gate in 128-row launches, each element as one launch").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 Metal output gate:"} })).step);
    b.step("test-qwen4-metal-sf-experts-host", "Qwen4 zero-copy mmap Metal NVFP4/FP8 experts, 0-ULP decode/prefill parity, and residency teardown").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 Metal SF experts:"} })).step);
    b.step("test-qwen4-mtp-sampled-host", "MTP drafts on sampled streams under the target's keyed draw").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 MTP sampled drafts:"} })).step);
    b.step("test-qwen4-capacity-estimates-host", "Qwen4 capacity estimates beside the admission plan and --decode-gap at startup").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 stream capacity:", "Qwen4 native admission:", "Qwen4 native host: advertised" } })).step);
    const step = b.step("test-qwen4-host", "Qwen4 explicit config admission and synthetic graph contracts");
    const prompt_state = b.createModule(.{ .root_source_file = b.path("zig/qwen4_prompt_state_host.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{.{ .name = "core", .module = core }} });
    prompt_state.addImport("flashnext_sources", family.import_table.get("flashnext_sources").?);
    const prompt_state_run = b.addRunArtifact(b.addTest(.{ .root_module = prompt_state }));
    b.step("test-qwen4-prompt-state-host", "Single-frame CUDA prompt owners, exact history suffixes and verified-mode guards").dependOn(&prompt_state_run.step);
    step.dependOn(&prompt_state_run.step);
    const idle_release = b.step("test-metal-idle-buffer-release-host", "Drained Metal scratch and idle slots, exact restore and retained snapshots");
    const idle_filters: []const []const u8 = &.{"Metal idle release:"};
    idle_release.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = idle_filters })).step);
    const idle_core = b.createModule(.{ .root_source_file = b.path("zig/src/core/lane_idle_reclaim.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    idle_core.addImport("lanes", core.import_table.get("lanes").?);
    idle_release.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = idle_core, .filters = idle_filters })).step);
    const idle_native = b.createModule(.{ .root_source_file = b.path("zig/src/metal_idle_buffers_host_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    idle_native.addImport("lanes", core.import_table.get("lanes").?);
    idle_native.addImport("metal", b.createModule(.{ .root_source_file = b.path("zig/src/metal/idle_buffers_fixture.zig"), .target = b.graph.host, .optimize = .ReleaseSafe }));
    idle_release.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = idle_native, .filters = idle_filters })).step);
    @import("qwen4_dflash2_noise_host.zig").wire(b, core, step);
    step.dependOn(&refusal_run.step);
    const policy = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen4/shared_mtp_policy_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    const policy_step = b.step("test-qwen4-shared-mtp-policy-host", "Default-off shared MTP policy snapshots without devices or tables on disk");
    policy_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = policy })).step);
    step.dependOn(policy_step);
    const records = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen4/shared_mtp_records_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    const records_step = b.step("test-qwen4-shared-mtp-records-host", "Per-lane all-round evidence and reducer without serving activation");
    records_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = records })).step);
    step.dependOn(records_step);
    const owned = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen4/shared_mtp_owned_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    const owned_step = b.step("test-qwen4-shared-mtp-owned-host", "Owned frozen descriptors, aggregate memory and bounded absorption waves without serving activation");
    const owned_run = b.addRunArtifact(b.addTest(.{ .root_module = owned }));
    owned_run.has_side_effects = true;
    owned_step.dependOn(&owned_run.step);
    step.dependOn(owned_step);
    const segments = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen4/shared_mtp_segments_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    const segments_step = b.step("test-qwen4-shared-mtp-segments-host", "Segmented head absorption, rollback and the serial byte oracle without serving activation");
    segments_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = segments })).step);
    step.dependOn(segments_step);
    _ = @import("shard_helper.zig").attach(b, step, b.addTest(.{ .root_module = m }), 8);
    step.dependOn(&shared.step);
    b.step("test-qwen4-frames-default-host", "Default frame constructor and host allocation identity").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 frames: default"} })).step);
    const mapped_step = b.step("test-qwen4-admission-host", "Real Metal plans reserve mapped lexical RAM, preserve explicit capacities and charge the bounded expert pool");
    mapped_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 mapped admission:", "Qwen4 mapped engine:", "Qwen4 NVFP4 pool admission:" } })).step);
    const inventory = b.createModule(.{ .root_source_file = b.path("zig/qwen4_metal_inventory_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    inventory.addImport("flashnext_sources", family.import_table.get("flashnext_sources").?);
    inventory.addImport("core", core);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = inventory })).step);
    const utq_overlap_step = b.step("test-qwen4-utq-overlap-host", "UTQ routed overlap unwind across 512-borrow command-buffer rollover");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |opt| {
        const utq_overlap = b.createModule(.{ .root_source_file = b.path("zig/qwen4_utq_overlap_host.zig"), .target = b.graph.host, .optimize = opt });
        utq_overlap_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = utq_overlap, .filters = &.{"Qwen4 UTQ overlap:"} })).step);
    }
    step.dependOn(utq_overlap_step);
    parent.dependOn(utq_overlap_step);
    b.step("test-qwen4-ane-host", "Qwen4 ANE default-off logits and explicit sharing policy without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "ANE policy:", "ANE share default-off:" } })).step);
    const policy_debug = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen4/ane_policy.zig"), .target = b.graph.host, .optimize = .Debug });
    b.top_level_steps.get("test-qwen4-ane-host").?.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = policy_debug })).step);
    if (b.graph.host.result.os.tag == .linux) {
        const step_ane = b.top_level_steps.get("test-qwen4-ane-host").?;
        for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
            const share = b.createModule(.{ .root_source_file = b.path("zig/src/metal/ane_share.zig"), .target = b.graph.host, .optimize = mode });
            step_ane.step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = share, .filters = &.{ "ane share stream policy:", "ane share: delayed", "ane share: shutdown" } })).step);
        }
    }
    const state = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen4/state_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    b.step("test-qwen4-frames-record-host", "Main backend frame call and byte oracle").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = state, .filters = &.{"Qwen4 frames: unset replay"} })).step);
    const state_step = b.step("test-qwen4-state-host", "Qwen4 frame rollback, reset and KV-capacity preservation");
    state_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = state, .filters = &.{"Qwen4 frames:"} })).step);
    const kv_pages_step = b.step("test-qwen4-kv-pages-host", "Opt-in Qwen4 KV page layout, TF_QWEN4_KV_PAGES refusals, paged plan and page runs; unset keeps Plan.make");
    kv_pages_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 KV pages:"} })).step);
    kv_pages_step.dependOn(&b.addFmt(.{ .paths = &.{ b.path("zig/build/qwen4.zig"), b.path("zig/src/families/qwen4/kv_pages.zig"), b.path("zig/src/families/qwen4/kv_pages_test.zig"), b.path("zig/src/families/qwen4/kv_runs.zig"), b.path("zig/src/families/qwen4/kv_runs_test.zig"), b.path("zig/src/families/qwen4/qwen4.zig"), b.path("zig/qwen4_core_host.zig") }, .check = true }).step);
    const widths_root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_prefill_widths_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "qwen4", .module = m }} });
    const widths = b.step("test-qwen4-prefill-widths-host", "Existing adapter fixture counts Metal prompt passes and excludes CUDA and verify");
    for ([_]*std.Build.Module{ m, widths_root }) |root| widths.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Qwen4 lanes:"} })).step);
    b.step("test-qwen4-fast-projection-host", "Source-bound projection models, argmax and fused shared lanes").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "weight-only fast", "weight-only fused", "Qwen4 fused greedy:" } })).step);
    const mixer_step = b.step("test-qwen4-native-mixers-host", "Actual native mixer bodies under CPU collective instruments");
    mixer_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 GDN native contract", "Qwen4 HC native contract", "Qwen4 rounding bounds", "Qwen4 PLE native contract" } })).step);
    const readahead = b.step("test-qwen4-ple-readahead-host", "Mapped PLE page advice, unchanged staged rows and row lookup bounds without a GPU");
    readahead.dependOn(&b.addFmt(.{ .paths = &.{ b.path("zig/build/qwen4.zig"), b.path("zig/src/core/mapped_rows.zig"), b.path("zig/src/core/safetensors.zig"), b.path("zig/src/families/qwen4/cuda_gpu.zig"), b.path("zig/src/families/qwen4/device_weights.zig"), b.path("zig/src/families/qwen4/device_weights_test.zig"), b.path("zig/src/families/qwen4/gpu_ops.zig"), b.path("zig/src/families/qwen4/metal_gpu.zig"), b.path("zig/src/families/qwen4/ple_rows.zig"), b.path("zig/src/families/qwen4/ple_rows_test.zig"), b.path("zig/src/families/qwen4/qwen4.zig"), b.path("zig/src/native/qwen4_cuda.zig"), b.path("zig/src/native/qwen4_metal.zig"), b.path("zig/src/platform/environment.zig"), b.path("zig/src/platform/environment_valid_cases.zig") }, .check = true }).step);
    readahead.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 PLE read-ahead:", "Qwen4 placement: rowBytes" } })).step);
    const bound = b.step("test-qwen4-ple-host-bound-host", "TF_QWEN4_PLE_HOST_MIB: capped resident PLE table pages, unchanged staged rows, refusals by name");
    bound.dependOn(&b.addFmt(.{ .paths = &.{ b.path("zig/build/qwen4.zig"), b.path("zig/src/families/qwen4/cuda_gpu.zig"), b.path("zig/src/families/qwen4/gpu_ops.zig"), b.path("zig/src/families/qwen4/ple_bound.zig"), b.path("zig/src/families/qwen4/ple_bound_test.zig"), b.path("zig/src/families/qwen4/qwen4.zig"), b.path("zig/src/native/qwen4_cuda.zig"), b.path("zig/src/platform/environment_qwen4_ple_host.zig") }, .check = true }).step);
    bound.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 PLE host bound:"} })).step);
    const invariant = b.step("test-qwen4-prefill-invariant-host", "Chunk-invariant prompt kernels: actual DeltaNet and QSA bodies at every cut, tiers");
    invariant.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 prefill invariant:"} })).step);
    invariant.dependOn(&b.addFmt(.{ .paths = &.{ b.path("zig/build/qwen4_gdn_fast_host.zig"), b.path("zig/src/families/qwen4/prefill_invariant.zig"), b.path("zig/tests/qwen4/gdn_fast_cut_test.zig"), b.path("zig/tests/qwen4/qsa_attn_cut_test.zig") }, .check = true }).step);
    const invariant_long = b.step("test-qwen4-prefill-invariant-long-host", "Actual DeltaNet prompt steps: 4K/8K/16K chunks of a 32K prompt against one pass");
    invariant_long.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 prefill invariant long:"} })).step);
    const stages = b.step("test-qwen4-metal-stages-host", "Metal upload stages reused only after their blit completed, under any completion order");
    stages.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 Metal stages:"} })).step);
    stages.dependOn(&b.addFmt(.{ .paths = &.{ b.path("zig/src/families/qwen4/metal_stages.zig"), b.path("zig/src/families/qwen4/metal_stages_test.zig") }, .check = true }).step);
    const ple_step = b.step("test-qwen4-ple-host", "Generated native lexical bodies against binary64 nodes");
    ple_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 PLE native contract", "Qwen4 PLE BF16 rounding" } })).step);
    const qsa_step = b.step("test-qwen4-qsa-host", "Generated native QSA bodies against independent scalar references");
    qsa_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 QSA native contract", "Qwen4 QSA scores", "Qwen4 QSA selection" } })).step);
    const rowpar = b.step("test-qwen4-rowpar-qkn-host", "TF_Q4_ROWPAR_QKN staged prep from its MSL against the prep, its blits and one-row decode");
    rowpar.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 rowpar QK-norm:"} })).step);
    const nax_q8 = b.step("test-qwen4-nax-q8-host", "Opt-in NAX u8 HC pair, dense, and MR TFQ MoE: packing, bindings, limits and contracts");
    nax_q8.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 NAX q8:"} })).step);
    parent.dependOn(nax_q8);
    const backward = b.step("test-qwen4-qsa-backward-host", "Fixed-selection QSA adjoints against independent binary64 finite differences");
    backward.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 QSA backward:", "Qwen4 living backward:" } })).step);
    const device_host = b.step("test-qwen4-device-host", "The full native device gate under numeric host instruments and refusal controls");
    device_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 device gate:"} })).step);
    const reference_step = b.step("test-qwen4-reference-host", "Qwen4 reference precision, rotary inputs and queued capture fault controls");
    reference_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{ "Qwen4 rotary table:", "Qwen4 node capture:", "Qwen4 device gate: Metal profile preserves" } })).step);
    const cuda_exact = b.step("test-qwen4-cuda-exact-host", "CUDA probability stores and merge retain exact native graph logits without a device");
    cuda_exact.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 device gate: same capture"} })).step);
    const cuda_nodes = b.step("test-qwen4-cuda-nodes-host", "CUDA first-node ledger and probability-boundary counterexample without a device");
    cuda_nodes.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 CUDA nodes:"} })).step);
    const plan_module = module(b, b.graph.host, .ReleaseSafe, core, core.import_table.get("engine_api").?);
    plan_module.root_source_file = b.path("zig/qwen4_metal_plan_host.zig");
    b.step("test-qwen4-metal-plan-host", "Unloaded Metal planning agrees with actual recording-host admission").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = plan_module, .filters = &.{"plan:"} })).step);
    parent.dependOn(step);
    const cu = @import("cuda_runtime.zig").runtime(b, b.graph.host, .debug, &.{});
    @import("qwen4_cuda_fitq_host.zig").steps(b, core, parent);
    const utq_step = b.step("test-qwen4-cuda-utq-host", "CUDA UTQ weight indexing, geometry and dispatch without a GPU");
    for ([_][]const u8{ "zig/qwen4_cuda_utq_host.zig", "zig/tests/cuda/utq_decode_dispatch.zig" }) |source| {
        const utq_host = b.createModule(.{
            .root_source_file = b.path(source),
            .target = b.graph.host,
            .optimize = .ReleaseSafe,
            .link_libc = true,
            .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cu }, .{ .name = "qwen4", .module = family } },
        });
        const utq_tests = b.addRunArtifact(b.addTest(.{ .root_module = utq_host }));
        utq_step.dependOn(&utq_tests.step);
        parent.dependOn(&utq_tests.step);
    }
    const utq_reuse_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cuda/utq_reuse.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    }) }));
    utq_step.dependOn(&utq_reuse_tests.step);
    parent.dependOn(&utq_reuse_tests.step);
    const utq_host_dbg = b.createModule(.{ .root_source_file = b.path("zig/qwen4_cuda_utq_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cu }, .{ .name = "qwen4", .module = family } } });
    b.step("test-qwen4-cuda-utq-debug-host", "CUDA UTQ weight indexing and launch guards in Debug without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = utq_host_dbg })).step);
    const admission_host = b.createModule(.{ .root_source_file = b.path("zig/qwen4_cuda_admission_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cu }, .{ .name = "qwen4", .module = family } } });
    b.step("test-qwen4-cuda-admission-host", "Real TFQ release headers and named CUDA preflight refusals")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = admission_host, .filters = &.{"Qwen4 CUDA TFQ admission:"} })).step);
    const gdn_host = b.createModule(.{ .root_source_file = b.path("zig/qwen4_gdn_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cu }, .{ .name = "qwen4", .module = family } } });
    const gdn_step = b.step("test-qwen4-gdn-host", "Real recurrence launch wrappers under owned recording drivers");
    const ple_prefill = b.step("test-qwen4-ple-prefill-host", "Fused CUDA PLE history, exact chunk rows, resume, rollback and upload custody");
    ple_prefill.dependOn(&b.top_level_steps.get("test-cuda-copy-source").?.step);
    const ple_debug_family = module(b, b.graph.host, .Debug, core, core.import_table.get("engine_api").?);
    const ple_history_debug = b.addRunArtifact(b.addTest(.{ .root_module = ple_debug_family, .filters = &.{"Qwen4 PLE prefill:"} }));
    ple_prefill.dependOn(&ple_history_debug.step);
    b.step("test-qwen4-ple-history-debug-host", "PLE history spill, hash, rollback and allocation failures in Debug").dependOn(&ple_history_debug.step);
    const ple_debug = b.createModule(.{ .root_source_file = b.path("zig/qwen4_gdn_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cu }, .{ .name = "qwen4", .module = ple_debug_family } } });
    ple_prefill.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 PLE prefill"} })).step);
    const ple_debug_run = b.addRunArtifact(b.addTest(.{ .root_module = ple_debug, .filters = &.{"Qwen4 PLE prefill"} }));
    ple_prefill.dependOn(&ple_debug_run.step);
    b.step("test-qwen4-ple-engine-host", "CUDA PLE wide prefill, fused greedy and upload regressions in Debug").dependOn(&ple_debug_run.step);
    const ple_safe_family = module(b, b.graph.host, .ReleaseSafe, core, core.import_table.get("engine_api").?);
    const ple_safe = b.createModule(.{ .root_source_file = b.path("zig/qwen4_gdn_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cu }, .{ .name = "qwen4", .module = ple_safe_family } } });
    b.step("test-qwen4-ple-prefill-safe-host", "CUDA PLE wide prefill, fused greedy and upload regressions in ReleaseSafe").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ple_safe, .filters = &.{"Qwen4 PLE prefill"} })).step);
    gdn_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gdn_host })).step);
    parent.dependOn(gdn_step);
    const nax_r1 = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen4/metal_exl3_nax_r1.zig"), .target = b.graph.host });
    const nax_r1_step = b.step("test-qwen4-nax-r1-host", "Fused one-row EXL3 MoE pipelines load all or none under a counting fake");
    nax_r1_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = nax_r1 })).step);
    parent.dependOn(nax_r1_step);
    b.step("test-qwen4-projection-prefill-host", "CUDA prefill symbols, default constructor transcript and budgeted copies")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gdn_host, .filters = &.{"Qwen4 projection"} })).step);
    const actual_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host });
    family.addImport("metal", actual_metal);
    const contract_shim = b.addWriteFiles().add("qwen4_contract_shim.zig", "const c = @import(\"owner\").contract;\npub const gates = c.gates;\npub const spec = c.spec;\npub const rows = c.rows;\n");
    const contract_mod = b.createModule(.{ .root_source_file = contract_shim, .target = b.graph.host, .optimize = .Debug, .imports = &.{.{ .name = "owner", .module = core }} });
    const nax_contract_mod = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_qwen4_nax_compile.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = actual_metal }, .{ .name = "contract", .module = contract_mod }, .{ .name = "qwen4", .module = m } } });
    const nax_contract_run = b.addRunArtifact(b.addTest(.{ .root_module = nax_contract_mod }));
    const nax_contract_step = b.step("compile-qwen4-nax-contract-host", "Compile and host-test Qwen4 Metal 4 NAX dense and MR TFQ MoE contract suites");
    nax_contract_step.dependOn(&nax_contract_run.step);
    nax_q8.dependOn(nax_contract_step);
    const trace_source = std.mem.replaceOwned(u8, b.allocator, @embedFile("../residency_recording_metal.zig"), "@import(\"src/metal/metal.zig\")", "@import(\"metal\")") catch @panic("out of memory");
    const trace = b.createModule(.{ .root_source_file = b.addWriteFiles().add("tfp6_recording.zig", trace_source), .target = b.graph.host, .imports = &.{.{ .name = "metal", .module = actual_metal }} });
    tfp6_schedule.addImport("recording", trace);
    const tfp6_load = module(b, b.graph.host, .ReleaseSafe, core, core.import_table.get("engine_api").?);
    tfp6_load.root_source_file = b.path("zig/qwen4_tfp6_load_host.zig");
    tfp6_load.addImport("recording", trace);
    const load_run = b.addRunArtifact(b.addTest(.{ .root_module = tfp6_load, .filters = &.{"Qwen4 TFP6 load:"} }));
    load_run.has_side_effects = true;
    const load_step = b.step("test-qwen4-tfp6-load-host", "Real TFP6 load policy and emitted grids over a validated synthetic sidecar");
    load_step.dependOn(&load_run.step);
    parent.dependOn(load_step);
    const recording = b.createModule(.{ .root_source_file = b.path("zig/qwen4_recording_metal.zig"), .target = b.graph.host, .imports = &.{.{ .name = "real_metal", .module = actual_metal }} });
    const cproj = b.createModule(.{ .root_source_file = b.path("zig/src/core/weight_only_cuda.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cu } } });
    const mproj = b.createModule(.{ .root_source_file = b.path("zig/src/core/weight_only_metal.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = recording } } });
    const wrapper = b.createModule(.{ .root_source_file = b.path("zig/qwen4_projection_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cu }, .{ .name = "metal", .module = recording }, .{ .name = "core", .module = core }, .{ .name = "cuda_projection", .module = cproj }, .{ .name = "metal_projection", .module = mproj } } });
    @import("qwen4_projection_order.zig").wire(b, wrapper);
    wrapper.addCSourceFile(.{ .file = b.path("zig/tests/qwen4/weight_only_wide_host.cpp"), .flags = flags });
    const launch = b.step("test-qwen4-projection-host", "Real Metal/CUDA projection wrappers under owned recording devices");
    launch.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = wrapper, .filters = &.{ "launch:", "Metal session:" } })).step);
    parent.dependOn(launch);
    @import("qwen4_dflash2_metal_host.zig").primitives(b, core, actual_metal);
    const actual_projection = b.createModule(.{ .root_source_file = b.path("zig/src/core/weight_only_metal.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = actual_metal } } });
    const bodies = b.createModule(.{ .root_source_file = b.path("zig/qwen4_projection_bodies.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cu }, .{ .name = "metal", .module = actual_metal }, .{ .name = "cuda_projection", .module = cproj }, .{ .name = "metal_projection", .module = actual_projection } } });
    @import("qwen_contract.zig").q4wide(b, family, cu);
    bodies.addImport("qwen4", family);
    bodies.addOptions("dspark_options", b.addOptions());
    jointHead(b, bodies, b.graph.host, core, cu);
    const lanes = core.import_table.get("lanes").?;
    bodies.addImport("lanes", lanes);
    bodies.addImport("engine_api", core.import_table.get("engine_api").?);
    bodies.addImport("tensorfold", core);
    bodies.addImport("kernel_sources", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host }));
    const contract = b.createModule(.{ .root_source_file = b.path("zig/qwen4_contract_facade.zig"), .target = b.graph.host, .imports = &.{.{ .name = "core", .module = core }} });
    bodies.addImport("contract", contract);
    const startup_root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_dflash2_startup_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    for (bodies.import_table.keys(), bodies.import_table.values()) |name, dependency| startup_root.addImport(name, dependency);
    const startup = b.step("test-qwen4-dflash2-metal-startup-host", "Metal draft platform declaration and option guards without a GPU");
    startup.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = startup_root, .filters = &.{"Qwen4 DFlash2 Metal startup"} })).step);
    const int8_prefill = b.step("test-qwen4-int8-prefill-host", "Opt-in NAX INT8 prefill default-off, startup wiring, and production gate");
    int8_prefill.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"Qwen4 INT8 prefill"} })).step);
    int8_prefill.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = startup_root, .filters = &.{"Qwen4 Metal INT8 prefill startup"} })).step);
    const body_step = b.step("test-qwen4-projection-bodies", "Emit real Metal/CUDA launch bodies without shaders or execution");
    const object = b.addObject(.{ .name = "qwen4-projection-bodies", .root_module = bodies });
    _ = object.getEmittedBin();
    body_step.dependOn(&object.step);
    // COFF cannot link the module's objects into one; the Linux and macOS jobs emit these bodies.
    if (b.graph.host.result.os.tag != .windows) parent.dependOn(body_step);
    crossBodies(b, parent);
    @import("qwen4_metal_bodies.zig").steps(b);
    @import("qwen4_device.zig").metal(b);
    if (b.graph.host.result.os.tag == .macos) {
        const bf16_test = b.createModule(.{
            .root_source_file = b.path("zig/qwen4_metal_bf16_gemv_test.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseSafe,
            .link_libc = true,
            .imports = &.{.{ .name = "metal", .module = actual_metal }},
        });
        bf16_test.linkFramework("Foundation", .{});
        bf16_test.linkFramework("Metal", .{});
        const bf16_exe = b.addTest(.{ .root_module = bf16_test });
        b.step("test-qwen4-metal-bf16-gemv", "Live Metal GPU bit-exact parity gate + microbench for fast BF16 GEMV (wide + deepk)")
            .dependOn(&b.addRunArtifact(bf16_exe).step);
    }
}

// Both body checks compile the native Clef-2 adapter with the same joint head as CUDA serving.
pub fn jointHead(b: *std.Build, root: *std.Build.Module, target: std.Build.ResolvedTarget, core: *std.Build.Module, cu: *std.Build.Module) void {
    const joint = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/joint_schema/joint_schema.zig"), .target = target });
    joint.addImport("cuda", cu);
    joint.addImport("core", core);
    const qwen35 = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/cuda.zig"), .target = target });
    qwen35.addImport("cuda_joint_schema", joint);
    root.addImport("qwen35", qwen35);
    root.addImport("tp", @import("tp.zig").module(b, target, .Debug, cu)); // the decision split's rank session
}

pub fn crossBodies(b: *std.Build, parent: *std.Build.Step) void {
    const step = b.step("test-qwen4-cuda-bodies", "Emit Qwen4 CUDA placement and contract bodies for both Linux architectures");
    var previous: ?*std.Build.Step = null;
    for ([_]std.Target.Cpu.Arch{ .aarch64, .x86_64 }) |arch| {
        const target = b.resolveTargetQuery(.{ .cpu_arch = arch, .os_tag = .linux, .abi = .gnu });
        const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = target });
        core.addImport("lanes", b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target }));
        core.addImport("engine_api", b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .imports = &.{.{ .name = "lanes", .module = core.import_table.get("lanes").? }} }));
        const family = module(b, target, .Debug, core, core.import_table.get("engine_api").?);
        const cu = @import("cuda_runtime.zig").runtime(b, target, .Debug, &.{});
        @import("qwen_contract.zig").q4wide(b, family, cu);
        const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_cuda_bodies.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cu }, .{ .name = "qwen4", .module = family } } });
        jointHead(b, root, target, core, cu);
        root.addImport("lanes", core.import_table.get("lanes").?);
        root.addOptions("dspark_options", b.addOptions());
        root.addImport("engine_api", core.import_table.get("engine_api").?);
        const object = b.addObject(.{ .name = b.fmt("qwen4-cuda-{t}", .{arch}), .root_module = root });
        _ = object.getEmittedBin();
        if (previous) |before| object.step.dependOn(before);
        previous = &object.step;
        step.dependOn(&object.step);
    }
    parent.dependOn(step);
}

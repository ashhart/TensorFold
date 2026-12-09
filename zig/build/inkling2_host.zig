//! Inkling 2 family host checks (no GPU).
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, root: []const u8) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path(root), .target = target, .optimize = optimize, .link_libc = true });
    const dir = "zig/src/core/";
    const tokenizer = b.createModule(.{ .root_source_file = b.path(dir ++ "tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("tokenizer", tokenizer);
    const core = b.createModule(.{ .root_source_file = b.path(dir ++ "root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", tokenizer);
    core.addImport("living", b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    m.addImport("core", core);
    m.addImport("template", b.createModule(.{ .root_source_file = b.path(dir ++ "template/template.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target, .optimize = optimize });
    if (target.result.os.tag == .macos) {
        metal.linkFramework("Metal", .{});
        metal.linkFramework("Foundation", .{});
        metal.linkSystemLibrary("objc", .{});
    }
    m.addImport("metal", metal);
    m.addImport("kernel_sources", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = target, .optimize = optimize }));
    m.addImport("automatic_lanes", b.createModule(.{ .root_source_file = b.path("zig/src/native/automatic_lanes.zig"), .target = target, .optimize = optimize }));
    m.addImport("inkling2_metal", @import("inkling2_sources.zig").module(b, target, optimize, m.import_table.get("kernel_sources").?));
    m.addImport("inkling2_exl3_metal", @import("inkling2_sources.zig").exl3(b, target, optimize));
    const inkling2_metal_ref = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/ref.zig"), .target = target, .optimize = optimize });
    inkling2_metal_ref.addImport("metal", m.import_table.get("metal").?);
    m.addImport("inkling2_metal_ref", inkling2_metal_ref);
    m.addImport("inkling2_glue_plan", b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/glue_plan.zig"), .target = target, .optimize = optimize }));
    m.addImport("inkling2_loop_plan", b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/loop_plan.zig"), .target = target, .optimize = optimize }));
    m.addImport("inkling2_tree_plan", b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/tree_plan.zig"), .target = target, .optimize = optimize }));
    m.addImport("inkling2_small_ops_plan", b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/small_ops_plan.zig"), .target = target, .optimize = optimize }));
    const lanes = b.createModule(.{ .root_source_file = b.path(dir ++ "lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("lanes", lanes);
    m.addImport("engine_api", b.createModule(.{ .root_source_file = b.path(dir ++ "engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} }));
    return m;
}

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const depth = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/inkling2_depth_host.zig"), .target = target, .optimize = .Debug }) }));
    b.step("test-inkling2-decode-depth-host", "Frozen main arithmetic, ordered fold witnesses and bounded depth geometry").dependOn(&depth.step);
    test_step.dependOn(&depth.step);
    const unit_sums = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/inkling2_unit_sums_host.zig"), .target = target, .optimize = .Debug }) }));
    b.step("test-inkling2-unit-sums-host", "TF_INKLING2_UNIT_SUMS off keeps main's reduction kernels: the gate, main's source bytes and each dispatch").dependOn(&unit_sums.step);
    test_step.dependOn(&unit_sums.step);
    const dispatch = module(b, target, .debug, "zig/inkling2_depth_dispatch_host.zig");
    const dispatch_run = b.addRunArtifact(b.addTest(.{ .root_module = dispatch }));
    b.step("test-inkling2-decode-depth-dispatch-host", "Record actual depth encoder buffers, ABI values and barriers").dependOn(&dispatch_run.step);
    test_step.dependOn(&dispatch_run.step);
    const mac = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const check = module(b, mac, .debug, "zig/inkling2_depth_compile.zig");
    // This object only analyzes code; unresolved Metal symbols are never linked or executed.
    const check_metal = check.import_table.get("metal").?;
    check_metal.frameworks.clearRetainingCapacity();
    check_metal.link_objects.clearRetainingCapacity();
    check.addImport("tensorfold", check);
    check.addImport("contract", check);
    const obj = b.addObject(.{ .name = "inkling2-depth-check", .root_module = check });
    _ = obj.getEmittedBin();
    b.step("compile-inkling2-decode-depth-host", "Analyze actual depth GPU probes for macOS without shaders or devices").dependOn(&obj.step);
    @import("inkling2_gpu_tokens_host.zig").tests(b, test_step);
    const sources = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/metal_threadgroup_source_host.zig"),
        .target = target,
        .optimize = .Debug,
    }) }));
    b.step("test-metal-threadgroup-source-host", "Complete Inkling and masked-prompt Metal sources have one reservation per declaration").dependOn(&sources.step);
    test_step.dependOn(&sources.step);
    const owners = b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, .debug, "zig/inkling2_source_owners_host.zig") }));
    b.step("test-inkling2-source-owners-host", "Family and legacy Metal exports share one checked source owner without an SDK").dependOn(&owners.step);
    test_step.dependOn(&owners.step);
    const steps_root = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal_exl3/prefill_steps.zig"), .target = b.graph.host });
    const steps_run = b.addRunArtifact(b.addTest(.{ .root_module = steps_root }));
    b.step("test-inkling2-prefill-steps-host", "Inkling 2 EXL3 prefill chunk ends: progress, exact cuts and marks found by search").dependOn(&steps_run.step);
    test_step.dependOn(&steps_run.step);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, .Debug, "zig/src/families/inkling2/host_test.zig") }));
    b.step("test-inkling2-host", "Inkling 2 family package: config, weight map, layer plan, chat template and tokenizer").dependOn(&run.step);
    test_step.dependOn(&run.step);
    const reset = b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, .Debug, "zig/src/inkling2_reset_production_host_test.zig"), .filters = &.{"production reset "} }));
    b.step("test-inkling2-reset-production-host", "Inkling 2 reset constructor and cached AR wrappers with independent scalar output checks").dependOn(&reset.step);
    test_step.dependOn(&reset.step);
    const explain = b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, .Debug, "zig/src/inkling2_explain_host_test.zig") }));
    b.step("test-inkling2-explain-host", "TF_EXPLAIN Inkling Metal selector parity and captured reasons").dependOn(&explain.step);
    test_step.dependOn(&explain.step);

    const recording = b.createModule(.{ .root_source_file = b.path("zig/gemma4_recording_metal.zig"), .target = target, .optimize = .Debug });
    const profile_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/profile_test.zig"), .target = target, .optimize = .Debug });
    profile_module.addImport("metal", recording);
    const profile_run = b.addRunArtifact(b.addTest(.{ .root_module = profile_module }));
    b.step("test-inkling2-profile-host", "Inkling 2 profiler counters and unchanged disabled recording-Metal sequence").dependOn(&profile_run.step);
    test_step.dependOn(&profile_run.step);
    const forced_module = module(b, target, .Debug, "zig/inkling2_forced_path_host.zig");
    const portable_core = forced_module.import_table.get("core").?;
    portable_core.root_source_file = b.path("zig/inkling2_forced_path_core.zig");
    portable_core.addImport("core", portable_core);
    portable_core.addImport("metal", forced_module.import_table.get("metal").?);
    portable_core.addImport("kernel_sources", forced_module.import_table.get("kernel_sources").?);
    forced_module.addImport("forced_path_switches", b.createModule(.{ .root_source_file = b.path("zig/src/platform/forced_path_switches.zig"), .target = target, .optimize = .Debug }));
    forced_module.addImport("cuda", @import("cuda_runtime.zig").runtime(b, target, .Debug, &.{}));
    forced_module.addImport("hip", @import("hip.zig").hostRuntime(b, target, .Debug, portable_core));
    const forced_run = b.addRunArtifact(b.addTest(.{ .root_module = forced_module, .filters = &.{
        "every generated Inkling selector",      "production host EXL3 layout",            "seeded two-layer plan",
        "planted unequal random-weight-derived", "batched reset opt-in",                   "production reset ",
        "admitSmallConfig ",                     "refusal rejects --vision",               "inspectDir ",
        "exl3_config source admission",          "real Inkling 2 Small EXL3 pack headers",
    } }));
    const forced_step = b.step("test-inkling2-forced-path-host", "Inkling 2 path selectors and seeded two-layer output bytes without GPU execution");
    forced_step.dependOn(&forced_run.step);
    test_step.dependOn(forced_step);
    const kv8_step = b.step("test-inkling2-metal-kv8-host", "Inkling 2 Mini Metal opt-in 8-bit global KV layout, budget, codec and admission (Debug, ReleaseSafe)");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| kv8_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, mode, "zig/src/inkling2_metal_kv8_host_test.zig") })).step);
    test_step.dependOn(kv8_step);

    // The metal module reaches Darwin-only std.c, so these tests run on macOS only, like main's Metal steps.
    if (target.result.os.tag == .macos) {
        const metal_run = b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, .Debug, "zig/src/inkling2_metal_host_test.zig") }));
        b.step("test-inkling2-metal-host", "Inkling 2 Mini Metal launch plans and arithmetic references").dependOn(&metal_run.step);
        test_step.dependOn(&metal_run.step);
        const media_run = b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, .Debug, "zig/src/inkling2_media_checks.zig") }));
        media_run.has_side_effects = true;
        b.step("test-inkling2-media-metal", "Inkling 2 Mini image tower on this GPU: kernels, tower fixtures and the original checkpoint").dependOn(&media_run.step);
        const tfq4_run = b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, .Debug, "zig/src/inkling2_tfq4_metal_checks.zig") }));
        tfq4_run.has_side_effects = true;
        b.step("test-inkling2-tfq4-metal", "Inkling 2 Mini Metal TFQ4 dense (kind 0/2/3, 2b/225b) & hybrid TFPW MoE GPU parity").dependOn(&tfq4_run.step);
        const exl3_parity_run = b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, .Debug, "zig/src/inkling2_exl3_parity_metal_checks.zig") }));
        exl3_parity_run.has_side_effects = true;
        b.step("test-inkling2-exl3-parity-metal", "Inkling 2 Mini EXL3 Metal GPU byte-equality parity tests and planted controls").dependOn(&exl3_parity_run.step);
        const exl3_decode_run = b.addRunArtifact(b.addTest(.{ .root_module = module(b, target, .Debug, "zig/src/inkling2_exl3_decode_metal_checks.zig") }));
        exl3_decode_run.has_side_effects = true;
        b.step("test-inkling2-exl3-decode-metal", "Inkling 2 Mini EXL3 2D/SLC prefill decode equals mapped_state_u32 for K=2,3,4 on this GPU").dependOn(&exl3_decode_run.step);
    }
    const tfq6_check = module(b, target, .Debug, "zig/tfq6_contract_compile.zig");
    tfq6_check.addImport("contract", @import("kernel_contract.zig").module(b, target, .Debug));
    const tfq6_obj = b.addObject(.{ .name = "tfq6-metal-contract", .root_module = tfq6_check });
    _ = tfq6_obj.getEmittedBin();
    b.step("compile-tfq6-metal-contract-host", "Analyze TFQ6 production contract callbacks without shaders or devices").dependOn(&tfq6_obj.step);
    const small_root = module(b, target, .Debug, "zig/inkling2_small_resident_compile.zig");
    small_root.addImport("core_host", small_root.import_table.get("core").?);
    small_root.addImport("core", small_root);
    const small_headers = b.addRunArtifact(b.addTest(.{ .root_module = small_root }));
    b.step("test-inkling2-small-metadata-host", "Pinned Small metadata walks the production dense loader without weights or GPU").dependOn(&small_headers.step);
    const small = b.addObject(.{ .name = "inkling2-small-resident", .root_module = small_root });
    _ = small.getEmittedBin();
    b.step("compile-inkling2-small-resident-host", "Analyze Small's actual resident caller without a device").dependOn(&small.step);
    const native = b.addObject(.{ .name = "inkling2-native", .root_module = module(b, target, .Debug, "zig/inkling2_native_compile.zig") });
    _ = native.getEmittedBin();
    b.step("compile-inkling2-native-host", "Analyze the actual Inkling 2 Mini native opener without shaders or devices").dependOn(&native.step);
    test_step.dependOn(&native.step);
    const wide_step = b.step("test-inkling2-prefill1024-host", "TF_INK2_PREFILL_1024 readiness: cut nesting, launch-shape classes, buffer bounds, auto-selection (Debug, ReleaseSafe)");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const owner = module(b, target, mode, "zig/src/tensorfold.zig");
        owner.addImport("core", owner);
        const root = b.createModule(.{ .root_source_file = b.path("zig/src/inkling2_prefill1024_host_test.zig"), .target = target, .optimize = mode, .link_libc = true });
        root.addImport("tensorfold", owner);
        wide_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"inkling2 prefill"} })).step);
        const arithmetic = module(b, target, mode, "zig/src/inkling2_prefill1024_arithmetic_host_test.zig");
        wide_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = arithmetic, .filters = &.{"inkling2 prefill"} })).step);
    }
    test_step.dependOn(wide_step);
    const core_mv = "zig/src/core/";
    const fake_metal = b.createModule(.{ .root_source_file = b.path(core_mv ++ "metal_mv_fake_metal.zig"), .target = target, .optimize = .debug });
    const mv_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = target, .optimize = .debug });
    const mv = b.createModule(.{ .root_source_file = b.path(core_mv ++ "metal_mv.zig"), .target = target, .optimize = .debug, .imports = &.{ .{ .name = "metal", .module = fake_metal }, .{ .name = "kernel_sources", .module = mv_sources } } });
    const mv_root = b.createModule(.{ .root_source_file = b.path(core_mv ++ "metal_mv_test.zig"), .target = target, .optimize = .debug, .imports = &.{ .{ .name = "mv", .module = mv }, .{ .name = "metal", .module = fake_metal } } });
    const mv_run = b.addRunArtifact(b.addTest(.{ .root_module = mv_root }));
    b.step("test-inkling2-exl3-mv-host", "EXL3 mv pipeline loading releases what it made when a later pipeline fails").dependOn(&mv_run.step);
    test_step.dependOn(&mv_run.step);
}

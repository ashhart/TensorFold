//! Host unit tests of the XPU runtime, families and CLI (no GPU, no ocloc).
const std = @import("std");
const xpu_build = @import("xpu.zig");
const nb = @import("xpu_nanbeige43.zig");
const inkling2_xpu = @import("inkling2_xpu.zig");

/// Host unit tests of the Intel GPU runtime, the Nemotron family on it and its CLI (no GPU, no ocloc), on any host.
pub fn hostTests(b: *std.Build, step: *std.Build.Step) void {
    const host = b.graph.host;
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host, .optimize = .debug, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host));
    const xpu = xpu_build.runtime(b, host, .debug, &.{}, xpu_build.zeModule(b, host, .debug), core, true);
    @import("xpu_drafter_attention.zig").host(b, xpu);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const mods = xpu_build.family(b, host, .debug, xpu, core, lanes);
    const ze = xpu.import_table.get("ze").?;
    const tp_host = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = host, .optimize = .debug, .link_libc = true });
    tp_host.addImport("ze", ze);
    const empty = b.createModule(.{ .root_source_file = b.addWriteFiles().add("draft_xpu_images.zig", "pub const drafter = [_]u8{};\npub const drafter128 = [_]u8{};\npub const glue_g = [_]u8{};\npub const glue = [_]u8{};\npub const glue_tp2 = [_]u8{};\npub const glue_tp4 = [_]u8{};\npub const rows = [_]u8{};\npub const rows_g = [_]u8{};\npub const decode = [_]u8{};\npub const decode_tp2 = [_]u8{};\npub const decode_tp4 = [_]u8{};\npub const gemm = [_]u8{};\npub const gdn = [_]u8{};\npub const tp = [_]u8{};\npub const flashnext = [_]u8{};\npub const flashnext35 = [_]u8{};\npub const flashnext_fp8 = [_]u8{};\npub const flashnext_gdnexact = [_]u8{};\npub const flashnext35_gdnexact = [_]u8{};\npub const flashnext_dflash2 = [_]u8{};\npub const flashnext_ctrlfast = [_]u8{};\npub const flashnext35_ctrlfast = [_]u8{};\npub const flashnext_graphkv = [_]u8{};\npub const flashnext_graphctrl = [_]u8{};\npub const flashnext_q4fast = [_]u8{};\npub const flashnext35_q4fast = [_]u8{};\npub const flashnext_fusefast = [_]u8{};\npub const flashnext35_fusefast = [_]u8{};\npub const flashnext_prefillfast = [_]u8{};\npub const flashnext35_prefillfast = [_]u8{};\npub const flashnext_gdnchunk = [_]u8{};\npub const ngen_wide = [_]u8{};\npub const ngen_narrow = [_]u8{};\npub const gemm128 = [_]u8{};\npub const ngen_wide128 = [_]u8{};\npub const ngen_narrow128 = [_]u8{};\npub const ngen_swiglu = [_]u8{};\npub const ngen_swiglu128 = [_]u8{};\npub const ngen_a8 = [_]u8{};\npub const ngen_a8_swiglu = [_]u8{};\npub const ngen_a4 = [_]u8{};\npub const ngen_geglu = [_]u8{};\n") });
    // Shared selection for Qwen27, Flash Next and the TP benchmark: its fake opener needs no device
    const device = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/device_id.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "ze", .module = ze }} });
    const qwen = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty }, .{ .name = "device_id", .module = device } } });
    const fn_host = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_engine.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "core", .module = core }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "xpu_flashnext_kernels", .module = empty }, .{ .name = "device_id", .module = device } } });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_xpu_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "xpu", .module = xpu }, .{ .name = "xpu_qwen27", .module = qwen }, .{ .name = "flashnext_xpu", .module = fn_host }, .{ .name = "nemotron_xpu", .module = mods.nemotron } } });
    const gemma_native = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_engine.zig"), .target = host, .link_libc = true });
    gemma_native.addImport("core", mods.core);
    gemma_native.addImport("ze", ze);
    gemma_native.addImport("xpu_gemma4_kernels", empty);
    sources.addImport("gemma4_xpu", gemma_native);
    sources.addImport("lfm3_xpu", xpu_build.lfm3Module(b, b.graph.host, .debug, xpu));
    sources.addImport("nanbeige43_xpu", nb.module(b, b.graph.host, .debug, xpu));
    inkling2_xpu.hostSources(b, sources, step, core, xpu, lanes);
    // the host test checks every family's admission, so it builds with both DPAS engines
    const source_options = b.addOptions();
    source_options.addOption(bool, "qwen27", true);
    source_options.addOption(bool, "gemma4", true);
    source_options.addOption(bool, "inkling2", false);
    sources.addOptions("xpu_engine_options", source_options);
    const source_tests = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"draft sources:"} }));
    // unknown-model inventory, the LFM3 and Flash Next refusals and slide admission reach the POSIX loader: not Windows
    if (host.result.os.tag != .windows) {
        const inventory = b.step("test-xpu-refusal-host", "Unknown-model inventory with and without DPAS, without devices");
        inventory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"capability audit: XPU unknown-model"} })).step);
        const no_dpas = b.createModule(.{ .root_source_file = b.path("zig/src/native/draft_sources_xpu_test.zig"), .target = host, .link_libc = true });
        var imports = sources.import_table.iterator();
        while (imports.next()) |entry| no_dpas.addImport(entry.key_ptr.*, entry.value_ptr.*);
        const no_dpas_options = b.addOptions();
        no_dpas_options.addOption(bool, "qwen27", false);
        no_dpas_options.addOption(bool, "inkling2", false);
        no_dpas_options.addOption(bool, "gemma4", false);
        no_dpas.addOptions("xpu_engine_options", no_dpas_options);
        inventory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = no_dpas, .filters = &.{"capability audit: XPU unknown-model"} })).step);
        const lfm3_refusal = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"lfm3 refusal:"} }));
        b.step("test-lfm3-xpu-refusal-host", "The XPU open refuses LFM3's ModelOpt NVFP4 and block FP8 exports by name, without devices").dependOn(&lfm3_refusal.step);
        step.dependOn(&lfm3_refusal.step);
        const fn_refusal = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"flashnext drafter refusal:"} }));
        b.step("test-flashnext-xpu-drafter-refusal-host", "The XPU open refuses an external drafter for Flash Next before checkpoint or device access").dependOn(&fn_refusal.step);
        step.dependOn(&fn_refusal.step);
        b.step("test-slide-xpu-host", "Unsupported XPU learning refuses before device or checkpoint access").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"slide admission:"} })).step);
        const sink_refusal = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"verify sink startup:"} }));
        b.step("test-verify-sink-xpu-refusal-host", "The direct XPU open refuses TF_VERIFY_SINK_AUDIT by name, malformed or unwired, without devices").dependOn(&sink_refusal.step);
        step.dependOn(&sink_refusal.step);
    }
    if (host.result.os.tag != .windows) nb.hostTests(b, step, sources, xpu);
    if (host.result.os.tag != .windows) {
        const inkling2_refusal = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"inkling2 refusal:"} }));
        b.step("test-inkling2-xpu-refusal-host", "The XPU open refuses Inkling 2 Mini by name in a build without its engine, without devices").dependOn(&inkling2_refusal.step);
        step.dependOn(&inkling2_refusal.step);
    }
    // Gemma 4's int4 GEMM launches through Runner.gemm on a recording Level Zero table: main's arguments, a null bias
    const fake_ze = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/ze_fake_test.zig"), .target = host, .link_libc = true, .imports = &.{.{ .name = "ze", .module = ze }} });
    const g4_gemm = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_bias_null_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = mods.core }, .{ .name = "ze", .module = ze }, .{ .name = "xpu_gemma4_kernels", .module = empty }, .{ .name = "ze_fake", .module = fake_ze } } });
    const g4_gemm_tests = b.addRunArtifact(b.addTest(.{ .root_module = g4_gemm }));
    b.step("test-gemma4-gemm-xpu-host", "Gemma 4's XPU int4 GEMM launches keep main's arguments and a null bias, without devices").dependOn(&g4_gemm_tests.step);
    step.dependOn(&g4_gemm_tests.step);
    // the Gemma 4 runner's shard header reader on core (gemma4/xpu_dev.zig), so its malformed inputs run
    const dev = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_dev.zig"), .target = host, .optimize = .debug, .link_libc = true });
    dev.addImport("core", mods.core);
    dev.addImport("ze", ze);
    const dev_tests = b.addRunArtifact(b.addTest(.{ .root_module = dev }));
    const draft_step = b.step("test-draft-xpu-host", "XPU draft source metadata and the Gemma 4 shard reader without devices or kernel compilation");
    draft_step.dependOn(&source_tests.step);
    draft_step.dependOn(&dev_tests.step);
    step.dependOn(&source_tests.step);
    step.dependOn(&dev_tests.step);
    // xpu/safetensors.zig's own tests, on the same `core`
    const st_tests = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/safetensors.zig"), .target = host, .imports = &.{.{ .name = "core", .module = core }} });
    for ([_]*std.Build.Module{ xpu, mods.nemotron, xpu_build.cliModule(b, host, .debug, xpu, mods), xpu_build.zeModule(b, host, .debug), st_tests }) |m| step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    @import("xpu_memory_host.zig").steps(b, step, xpu, core);
    // the 27B runner's RoPE tables on core's rope_freq, printed beside the expressions they replaced
    const rope = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/rope_table.zig"), .target = host });
    rope.addImport("core", core);
    const rope_tests = b.addRunArtifact(b.addTest(.{ .root_module = rope }));
    b.step("test-rope-xpu-host", "The XPU 27B runner's RoPE tables on core's rope_freq, without devices or ocloc").dependOn(&rope_tests.step);
    step.dependOn(&rope_tests.step);
    // the Gemma 4 E4B runner's admission, over the family config (which takes `core` by name)
    const gemma4 = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/xpu_config.zig"), .target = host, .optimize = .debug });
    gemma4.addImport("core", core);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gemma4 })).step);
    // the Qwen27 runner's GDN FP64 reference (xpu/fp64_gdn.zig), which only the device runner otherwise compiles
    const gdn = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/fp64_gdn.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty } } });
    const gdn_tests = b.addRunArtifact(b.addTest(.{ .root_module = gdn }));
    b.step("test-fp64-gdn-xpu-host", "The XPU GDN FP64 reference's bf16 rounding without devices or ocloc").dependOn(&gdn_tests.step);
    step.dependOn(&gdn_tests.step);
    // the Qwen27 runner's config.json check (xpu/qwen27_config.zig), which Runner.init makes before any load
    const shape = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/qwen27_config.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const shape_tests = b.addRunArtifact(b.addTest(.{ .root_module = shape }));
    b.step("test-qwen27-config-xpu-host", "The XPU 27B runner's config.json shape and layer pattern without devices or ocloc").dependOn(&shape_tests.step);
    step.dependOn(&shape_tests.step);
    const device_tests = b.addRunArtifact(b.addTest(.{ .root_module = device }));
    b.step("test-xpu-device-id-host", "XPU peer opens honor detected B60 and B70 IDs and the explicit override").dependOn(&device_tests.step);
    step.dependOn(&device_tests.step);
    const tail_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu prompt tail:"} }));
    b.step("test-qwen27-prompt-tail-xpu-host", "The XPU 27B layer-63 prompt-tail plan without devices").dependOn(&tail_tests.step);
    step.dependOn(&tail_tests.step);
    const option_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu options:"} }));
    b.step("test-qwen27-options-xpu-host", "The XPU 27B runner's reopen resets its environment options, without devices").dependOn(&option_tests.step);
    step.dependOn(&option_tests.step);
    const default_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu default:"} }));
    b.step("test-qwen27-default-xpu-host", "XPU 27B default attention and GEMM launches equal main's, recorded without devices").dependOn(&default_tests.step);
    step.dependOn(&default_tests.step);
    const bias_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"xpu biascorr:"} }));
    b.step("test-qwen27-biascorr-xpu-host", "XPU 27B BiasCorr columns and TP placement against the FP64 oracle, without devices").dependOn(&bias_tests.step);
    step.dependOn(&bias_tests.step);
    const head_plan = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/draft_head_plan.zig"), .target = host });
    const head_tests = b.addRunArtifact(b.addTest(.{ .root_module = head_plan }));
    const head_step = b.step("test-draft-head-xpu-host", "XPU draft vocabulary sharding, launch ordering and deterministic top-k without devices");
    head_step.dependOn(&head_tests.step);
    head_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = qwen, .filters = &.{"draft head launch:"} })).step);
    step.dependOn(&head_tests.step);
    const qwen4_inspect = b.createModule(.{ .root_source_file = b.path("zig/qwen4_dflash2_host.zig"), .target = host, .optimize = .ReleaseSafe, .imports = &.{.{ .name = "core", .module = core }} });
    const qwen4_check = b.addExecutable(.{ .name = "tf-qwen4-dflash2-inspect", .root_module = qwen4_inspect });
    b.step("qwen4-dflash2-inspect", "Validate Qwen4 FP8 and causal DFlash2 checkpoint headers on the host").dependOn(&b.addInstallArtifact(qwen4_check, .{}).step);
    for ([_][2][]const u8{ .{ "qwen4_fp8_config", "zig/tests/fixtures/qwen4_fp8/config.json" }, .{ "qwen4_fp8_facts", "zig/tests/fixtures/qwen4_fp8/facts.json" }, .{ "fn_q4_fast_cl", "zig/kernels/xpu/flashnext/fn_q4_fast.cl" }, .{ "fn_fuse_fast_cl", "zig/kernels/xpu/flashnext/fn_fuse_fast.cl" }, .{ "fn_prefill_fast_cl", "zig/kernels/xpu/flashnext/fn_prefill_fast.cl" }, .{ "fn_gdn_chunk_cl", "zig/kernels/xpu/flashnext/fn_gdn_chunk.cl" }, .{ "fn_mixers_cl", "zig/kernels/xpu/flashnext/fn_mixers.cl" }, .{ "xpu_build_zig", "zig/build/xpu.zig" } }) |s| fn_host.addAnonymousImport(s[0], .{ .root_source_file = b.path(s[1]) });
    const fn_runner_host = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_main.zig"), .target = host, .optimize = .debug, .link_libc = true });
    var fn_imports = fn_host.import_table.iterator();
    while (fn_imports.next()) |entry| fn_runner_host.addImport(entry.key_ptr.*, entry.value_ptr.*);
    const fn_compile = b.addExecutable(.{ .name = "xpu-flashnext-host", .root_module = fn_runner_host });
    b.step("compile-flashnext-xpu-host", "Compile the Flash Next XPU runner and DFlash2 load/propose path without kernel images or devices").dependOn(&fn_compile.step);
    @import("xpu_cache_host.zig").tests(b, step, fn_host);
    const fn_tests = b.addRunArtifact(b.addTest(.{ .root_module = fn_host }));
    // the Flash Next geometry gate's own tests (xpu_shape.zig): the official Qwen4 FP8 config and its refusals
    const fn_shape = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_shape_test.zig"), .target = host, .optimize = .debug });
    fn_shape.addAnonymousImport("qwen4_fp8_config", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_fp8/config.json") });
    fn_shape.addAnonymousImport("qwen4_fp8_facts", .{ .root_source_file = b.path("zig/tests/fixtures/qwen4_fp8/facts.json") });
    const fn_shape_tests = b.addRunArtifact(b.addTest(.{ .root_module = fn_shape }));
    const fn_step = b.step("test-flashnext-xpu-host", "The XPU Flash Next TP sharding, token-id bounds, PLE hash and FP8 geometry-gate checks without devices");
    fn_step.dependOn(&fn_tests.step);
    fn_step.dependOn(&fn_shape_tests.step);
    step.dependOn(&fn_tests.step);
    step.dependOn(&fn_shape_tests.step);
    // the device seam check is compiled on the host too; running it needs a B70 and a checkpoint
    const tail_test = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tail_test.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze }, .{ .name = "xpu_tp", .module = tp_host }, .{ .name = "core", .module = core }, .{ .name = "xpu_qwen27_kernels", .module = empty }, .{ .name = "device_id", .module = device } } });
    const tail_exe = b.addExecutable(.{ .name = "tf-xpu-qwen27-tail-test-host", .root_module = tail_test });
    b.step("compile-xpu-qwen27-tail-host", "Compile the XPU 27B prompt-tail device check without devices").dependOn(&tail_exe.step);
    const linux = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .gnu });
    const core_linux = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true });
    core_linux.addImport("gpu_memory", @import("gpu_memory.zig").module(b, linux));
    const ze_linux = xpu_build.zeModule(b, linux, .ReleaseFast);
    const tp_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tp.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true });
    tp_linux.addImport("ze", ze_linux);
    const empty_linux = b.createModule(.{ .root_source_file = b.addWriteFiles().add("draft_xpu_images.zig", "pub const drafter = [_]u8{};\npub const drafter128 = [_]u8{};\npub const glue_g = [_]u8{};\npub const glue = [_]u8{};\npub const glue_tp2 = [_]u8{};\npub const glue_tp4 = [_]u8{};\npub const rows = [_]u8{};\npub const rows_g = [_]u8{};\npub const decode = [_]u8{};\npub const decode_tp2 = [_]u8{};\npub const decode_tp4 = [_]u8{};\npub const gemm = [_]u8{};\npub const gdn = [_]u8{};\npub const tp = [_]u8{};\npub const flashnext = [_]u8{};\npub const flashnext35 = [_]u8{};\npub const flashnext_fp8 = [_]u8{};\npub const flashnext_gdnexact = [_]u8{};\npub const flashnext35_gdnexact = [_]u8{};\npub const flashnext_dflash2 = [_]u8{};\npub const flashnext_ctrlfast = [_]u8{};\npub const flashnext35_ctrlfast = [_]u8{};\npub const flashnext_graphkv = [_]u8{};\npub const flashnext_graphctrl = [_]u8{};\npub const flashnext_q4fast = [_]u8{};\npub const flashnext35_q4fast = [_]u8{};\npub const flashnext_fusefast = [_]u8{};\npub const flashnext35_fusefast = [_]u8{};\npub const flashnext_prefillfast = [_]u8{};\npub const flashnext35_prefillfast = [_]u8{};\npub const flashnext_gdnchunk = [_]u8{};\npub const ngen_wide = [_]u8{};\npub const ngen_narrow = [_]u8{};\npub const gemm128 = [_]u8{};\npub const ngen_wide128 = [_]u8{};\npub const ngen_narrow128 = [_]u8{};\npub const ngen_swiglu = [_]u8{};\npub const ngen_swiglu128 = [_]u8{};\npub const ngen_a8 = [_]u8{};\npub const ngen_a8_swiglu = [_]u8{};\npub const ngen_a4 = [_]u8{};\npub const ngen_geglu = [_]u8{};\n"), .target = linux });
    const device_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/device_id.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true, .imports = &.{.{ .name = "ze", .module = ze_linux }} });
    const tail_linux = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/tail_test.zig"), .target = linux, .optimize = .ReleaseFast, .link_libc = true, .imports = &.{ .{ .name = "ze", .module = ze_linux }, .{ .name = "xpu_tp", .module = tp_linux }, .{ .name = "core", .module = core_linux }, .{ .name = "xpu_qwen27_kernels", .module = empty_linux }, .{ .name = "device_id", .module = device_linux } } });
    b.step("compile-xpu-qwen27-tail-linux", "Cross-compile the XPU 27B prompt-tail device check for Linux").dependOn(&b.addExecutable(.{ .name = "tf-xpu-qwen27-tail-test", .root_module = tail_linux }).step);
}

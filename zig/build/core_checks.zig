//! The core's device checks on synthetic weights: programs that run on the GPU, each under its own step.

const std = @import("std");

/// tf-row-widths-check: the row projection at every MLX width and group against float64, windows, strides, stock bytes.
pub fn rowWidths(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, row_mod: *std.Build.Module) void {
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "tokenizer", .module = tokenizer }} });
    core.addImport("core", core);
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    const exe = b.addExecutable(.{ .name = "tf-row-widths-check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/row_widths_check.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "row_projection", .module = row_mod }, .{ .name = "core", .module = core } },
    }) });
    const about = "The row projection at every MLX width and group: fp64 reference, windows, strides, stock bytes";
    b.step("tf-row-widths-check", about).dependOn(&b.addInstallArtifact(exe, .{}).step);
    const bench = b.addExecutable(.{ .name = "tf-row-cutover", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/row_cutover_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "row_projection", .module = row_mod } },
    }) });
    b.step("tf-row-cutover", "Time the narrow and wide row kernels at 1 to 32 rows and print each width's cutover").dependOn(&b.addInstallArtifact(bench, .{}).step);
}

/// test-gguf-row-metal: FP32-metadata GGUF row projection on synthetic blocks, bit-equal strides, host refusals.
pub fn ggufRow(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, sources: *std.Build.Module, row_mod: *std.Build.Module, test_step: *std.Build.Step) void {
    const gguf_row_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/gguf_row_projection.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    const row_check = b.createModule(.{
        .root_source_file = b.path("zig/tests/gguf_row_projection_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "gguf_row_projection", .module = gguf_row_mod },
            .{ .name = "row_projection", .module = row_mod },
        },
    });
    const metal_run = b.addRunArtifact(b.addTest(.{ .root_module = row_check }));
    const unit_run = b.addRunArtifact(b.addTest(.{ .root_module = gguf_row_mod }));
    const step = b.step("test-gguf-row-metal", "FP32-metadata GGUF row projection on Metal: all ten formats, strides, refusals");
    step.dependOn(&metal_run.step);
    step.dependOn(&unit_run.step);
    test_step.dependOn(step);
}

/// tf-affine-ref: the prompt products (affine_mm, simd_qmm) against float64, every row's bits in every window.
pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const exe = b.addExecutable(.{ .name = "tf-affine-ref", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/affine_ref.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine } },
    }) });
    b.installArtifact(exe);
    const about = "The prompt products (affine_mm, simd_qmm) on synthetic weights against float64, every row's bits in every window";
    b.step("tf-affine-ref", about).dependOn(&b.addInstallArtifact(exe, .{}).step);
}

/// tf-tile-check: the prompt tiles and their decode twin on synthetic matrices (any Mac's GPU), and the host test.
pub fn tileQmm(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    sources: *std.Build.Module,
    test_step: *std.Build.Step,
) void {
    const tile_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tile_qmm.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    const am_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/core/affine_mm.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    const tile_check = b.addExecutable(.{ .name = "tf-tile-check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/tile_qmm_check.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "tile_qmm", .module = tile_mod },
            .{ .name = "affine_mm", .module = am_mod },
        },
    }) });
    const about = "The prompt tiles on synthetic 4-, 6- and 8-bit matrices: rows, twin and grouped bit-equal, " ++
        "a float64 reference";
    b.step("tf-tile-check", about).dependOn(&b.addInstallArtifact(tile_check, .{}).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = tile_mod })).step);
}

/// The core KV pool's pages on Metal: an arena and the streams' tables, host checks and a device round trip.
pub fn kvPages(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, sources: *std.Build.Module, test_step: *std.Build.Step) void {
    const pages = b.createModule(.{
        .root_source_file = b.path("zig/src/core/metal_kv_pages.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = pages }));
    // Qwen3.5-2B's paged kernels against its contiguous ones, the same bits through shuffled pages
    const qwen = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen3_5/paged_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    const qwen_run = b.addRunArtifact(b.addTest(.{ .root_module = qwen }));
    // Nemotron's seven paged K/V kernels against main's, built as its loaders build them on this GPU
    const frags = b.createModule(.{
        .root_source_file = b.path("zig/src/core/frags.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } },
    });
    const nemotron = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemotron/paged_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "frags", .module = frags } },
    });
    const nemotron_run = b.addRunArtifact(b.addTest(.{ .root_module = nemotron }));
    const step = b.step("test-metal-kv-pages", "The KV pool's pages on Metal: leases into tables, a full pool, an idle pool, scattered pages on the GPU, Qwen3.5's and Nemotron's paged kernels");
    step.dependOn(&run.step);
    step.dependOn(&qwen_run.step);
    step.dependOn(&nemotron_run.step);
    test_step.dependOn(step);
}

/// test-realtime-voice-host: the realtime voice protocol's admission, events, bounds and allocation failures.
pub fn realtimeVoiceHostTests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/realtime_voice_test.zig"),
        .target = target,
        .optimize = .Debug,
    }) }));
    b.step("test-realtime-voice-host", "Realtime voice WebSocket protocol: admission, client events, server frames and bounds").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

/// Host tests for the exactness-gated per-device autotuner (catalog, profile, runner, and CLI).
pub fn tuneHostTests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .link_libc = true });
    const catalog = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/tune_catalog.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    }) }));
    const core_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tune_test.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    }) }));
    const cli_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cli/tune.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    }) }));
    const step = b.step("test-tune-host", "Exactness-gated autotuner catalog, profile, A-B-B-A runner, and CLI host tests");
    // each exact enrollment against the reviewed switch table and the forced-path evidence
    const forced = b.createModule(.{ .root_source_file = b.path("zig/src/platform/forced_path_switches.zig"), .target = target });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/tune_enroll_test.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "forced_path_switches", .module = forced }},
    }) })).step);
    step.dependOn(&catalog.step);
    step.dependOn(&core_tests.step);
    step.dependOn(&cli_tests.step);
    test_step.dependOn(step);
}

/// Host tests for `tensorfold verify` exactness seal CLI, comparison engine, and loopback HTTP transport.
pub fn verifyHostTests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .link_libc = true });
    const verify_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cli/verify_test.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    }) }));
    const step = b.step("test-verify-host", "Bit-exactness seal CLI, diff localization, tamper checks and HTTP");
    step.dependOn(&verify_tests.step);
    test_step.dependOn(step);
    @import("loader_checks_host.zig").tests(b, test_step); // checkpoint loaders' refusals in all three optimize modes
}

/// Host tests for `tensorfold prove`: Ed25519 parity receipts over verify seals, Merkle leaves, tamper classes.
pub fn proveHostTests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .link_libc = true });
    const prove_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cli/prove_test.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    }) }));
    const step = b.step("test-prove-host", "Signed parity receipts: Merkle leaves, claims, Ed25519, tamper classes and CLI");
    step.dependOn(&prove_tests.step);
    test_step.dependOn(step);
}

/// Host tests for `tensorfold bench` CLI parsing, prompts, metrics, exactness parity, and loopback HTTP.
pub fn benchHostTests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/cli/bench_test.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    });
    const bench_tests = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    const step = b.step("test-bench-host", "Reproducible bench CLI, metrics, exactness parity, redaction and HTTP");
    step.dependOn(&bench_tests.step);
    test_step.dependOn(step);
    const focused = b.addRunArtifact(b.addTest(.{ .root_module = module, .filters = &.{ "bench V2", "bench V3" } }));
    b.step("test-bench-v2-host", "Canonical evidence, redaction and truthful benchmark receipts without sockets").dependOn(&focused.step);
}

/// Host tests for Linux Apple Silicon `apple_pmp` memory DVFS detection and `doctor` integration.
pub fn doctorApplePmpHostTests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const pmp_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cli/doctor_apple_pmp.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    }) }));
    const step = b.step(
        "test-doctor-apple-pmp-host",
        "Linux Apple Silicon apple_pmp DVFS doctor detection, sysfs probe, and report integration",
    );
    step.dependOn(&pmp_tests.step);
    test_step.dependOn(step);
}

/// test-fused-epilogue-host: fused softcap and clamped-SwiGLU stores against the unfused graph's bf16 bits.
pub fn fusedEpilogueHost(b: *std.Build, test_step: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/fused_epilogue_test.zig"), .target = b.graph.host });
    const step = b.step("test-fused-epilogue-host", "Fused softcap, clamped SwiGLU and split-K stores keep every unfused bf16 rounding");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
    const kv_root = b.createModule(.{ .root_source_file = b.path("zig/src/experimental/kv_manifold_test.zig"), .target = b.graph.host });
    const kv_step = b.step("test-kv-manifold-host", "ManifoldKV v4/v5 host reference: 2-5b Lloyd-Max, S4D-2b++, P=16/M=4 anchor DC, NoPE guard");
    kv_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = kv_root })).step);
    test_step.dependOn(kv_step);
}

pub fn naxHost(b: *std.Build) void {
    const metal = b.createModule(.{ .root_source_file = b.path("zig/nax_recording_metal.zig"), .target = b.graph.host });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
    const root = b.createModule(.{ .root_source_file = b.path("zig/nax_prefill_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{ "W4A8 host:", "NAX host:" } }));
    b.step("test-nax-prefill-host", "Actual FP8/W4A8 launch, checked packing, default gating and planted cleanup controls").dependOn(&tests.step);
    const real_metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host, .link_libc = true });
    const w4 = b.createModule(.{ .root_source_file = b.path("zig/src/core/w4a8_nax.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = real_metal }, .{ .name = "kernel_sources", .module = sources } } });
    const contract_root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/w4a8_compile.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = real_metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, b.graph.host, .Debug) } } });
    contract_root.addImport("w4a8_nax", w4);
    const object = b.addObject(.{ .name = "w4a8-contract-body", .root_module = contract_root });
    b.step("compile-w4a8-contract-host", "Compile the registered W4A8 Metal device contract without execution").dependOn(&object.step);
}
pub fn w4a8Nax(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, sources: *std.Build.Module, _: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/core/w4a8_nax.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-w4a8-nax", "Opt-in W4A8/W8A8 synthetic Metal reference check; not whole-model qualification").dependOn(&tests.step);
}

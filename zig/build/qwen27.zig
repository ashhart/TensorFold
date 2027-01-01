//! The Qwen3.8-27B half of the Metal build: the core modules its engine imports by name, its programs and tests.

const std = @import("std");

/// The core modules the engine imports by name for the 27B family, made once per engine module.
pub const Shared = struct {
    delta: *std.Build.Module,
    runtime_sources: *std.Build.Module,
    gdn_source: *std.Build.Module,
    bf16_topk: *std.Build.Module,
    bf16_topk_gpu: *std.Build.Module,
    tree_round: *std.Build.Module,
    tree_round_gpu: *std.Build.Module,
    tree_commit: *std.Build.Module,
    draft_ops: *std.Build.Module,
};

/// The 27B's Metal sources, embedded by name (zig/kernels/metal/qwen27).
const parts = [_][]const u8{ "xsum", "norm_xs", "norm_input", "norm_steer", "mlp_xs", "mlp_ane", "glue", "copy", "moe", "moe_rows", "attention_mpp", "attention_io", "attention_prompt", "attention_prompt_sg", "sample", "lora" };

/// The shared modules, imported into `engine` (whose `core` is itself) for the server and the release binary.
pub fn engineModules(b: *std.Build, target: std.Build.ResolvedTarget, metal: *std.Build.Module, sources: *std.Build.Module, engine: *std.Build.Module) Shared {
    const files = b.addWriteFiles();
    var index: []const u8 = "";
    for (parts) |part| {
        _ = files.addCopyFile(b.path(b.fmt("zig/kernels/metal/qwen27/{s}.metal", .{part})), b.fmt("{s}.metal", .{part}));
        // The prompt kernels' pick comes from core: its macro heads attention_prompt.
        const head = if (std.mem.eql(u8, part, "attention_prompt")) "@embedFile(\"prompt_pick.metal\") ++ " else "";
        index = b.fmt("{s}pub const {s} = {s}@embedFile(\"{s}.metal\");\n", .{ index, part, head, part });
    }
    for ([_][2][]const u8{
        .{ "bf16_proj", "zig/kernels/metal/qwen4/bf16_proj.metal" },
        .{ "bf16_proj_fused", "zig/kernels/metal/qwen4/bf16_proj_fused.metal" },
        .{ "moe_exl3", "zig/kernels/metal/qwen4/moe_exl3.metal" },
        .{ "moe_exl3_nax", "zig/kernels/metal/qwen4/moe_exl3_nax.metal" },
    }) |extra| {
        _ = files.addCopyFile(b.path(extra[1]), b.fmt("{s}.metal", .{extra[0]}));
        index = b.fmt("{s}pub const {s} = @embedFile(\"{s}.metal\");\n", .{ index, extra[0], extra[0] });
    }
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/prompt_pick.metal"), "prompt_pick.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/deltanet.metal"), "gdn.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/deltanet_slots.metal"), "gdn_slots.metal");
    const bf16_topk = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_topk.zig"), .target = target, .optimize = .ReleaseSafe });
    const tree_round = b.createModule(.{ .root_source_file = b.path("zig/src/core/tree_round.zig"), .target = target, .optimize = .ReleaseSafe });
    const s: Shared = .{
        .delta = b.createModule(.{ .root_source_file = b.path("zig/src/core/deltanet_kernels.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } }),
        .runtime_sources = b.createModule(.{ .root_source_file = files.add("qwen_runtime_sources.zig", index) }),
        .gdn_source = b.createModule(.{ .root_source_file = files.add("qwen_gdn_source.zig", "pub const text = @embedFile(\"gdn.metal\") ++ \"\\n\" ++ @embedFile(\"gdn_slots.metal\");\n") }),
        .bf16_topk = bf16_topk,
        .bf16_topk_gpu = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_topk_gpu.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "bf16_topk", .module = bf16_topk }, .{ .name = "bf16_topk_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/bf16_topk_sources.zig") }) } } }),
        .tree_round = tree_round,
        .tree_round_gpu = b.createModule(.{ .root_source_file = b.path("zig/src/core/tree_round_gpu.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tree_round", .module = tree_round }, .{ .name = "tree_round_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/tree_round_sources.zig") }) } } }),
        .tree_commit = b.createModule(.{ .root_source_file = b.path("zig/src/core/tree_commit_gpu.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tree_round", .module = tree_round }, .{ .name = "tree_commit_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/tree_commit_sources.zig") }) } } }),
        .draft_ops = b.createModule(.{ .root_source_file = b.path("zig/src/core/draft_ops.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "draft_ops_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/draft_ops_sources.zig") }) } } }),
    };
    const dflash = b.createModule(.{ .root_source_file = b.path("zig/src/families/dflash/root.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "core", .module = engine }, .{ .name = "metal", .module = metal } } });
    engine.addImport("dflash", dflash);
    engine.addImport("core", engine);
    engine.addImport("core_delta", s.delta);
    engine.addImport("qwen_runtime_sources", s.runtime_sources);
    engine.addImport("bf16_topk", s.bf16_topk);
    engine.addImport("bf16_topk_gpu", s.bf16_topk_gpu);
    engine.addImport("tree_round", s.tree_round);
    engine.addImport("tree_round_gpu", s.tree_round_gpu);
    engine.addImport("tree_commit_gpu", s.tree_commit);
    engine.addImport("draft_ops", s.draft_ops);
    return s;
}

/// A program that builds into zig-out/bin under its own step.
fn program(b: *std.Build, name: []const u8, about: []const u8, path: []const u8, target: std.Build.ResolvedTarget, strip: bool, imports: []const std.Build.Module.Import) *std.Build.Step.Compile {
    const exe = b.addExecutable(.{ .name = name, .root_module = b.createModule(.{ .root_source_file = b.path(path), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .strip = if (strip) true else null, .imports = imports }) });
    b.step(name, about).dependOn(&b.addInstallArtifact(exe, .{}).step);
    return exe;
}

/// The core lane, shared-context and 27B programs and host tests; the 27B's module takes `core` from qwen27_core.zig.
pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, sources: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module, s: Shared, test_step: *std.Build.Step, build_options: *std.Build.Module) void {
    b.step("test-qwen27-metal4", "Metal 4 follow-table host checks").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = metal, .filters = &.{"the follow table"} })).step);
    const core_row = b.createModule(.{ .root_source_file = b.path("zig/src/core/row_projection.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core_row })).step);
    const core_lane = b.createModule(.{ .root_source_file = b.path("zig/src/core/lane_projection.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core_lane })).step);
    const lane_imports: []const std.Build.Module.Import = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core_lane", .module = core_lane } };
    _ = program(b, "tf-core-lane-small", "Build bounded synthetic small-width core timing and retained-byte comparison", "zig/tests/core_lane_small.zig", target, false, lane_imports);
    _ = program(b, "tf-core-lane-reg-check", "Build the reg kernel's byte check against the cooperative kernel (M5 GPU)", "zig/tests/core_lane_reg.zig", target, false, lane_imports);
    const frozen_lane = b.createModule(.{ .root_source_file = b.path("zig/tests/fixtures/fn_lane/golden.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "core_lane", .module = core_lane }} });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = frozen_lane })).step);
    const lane_check = program(b, "tf-core-lane-check", "Build the synthetic core projection checks without running a GPU", "zig/tests/core_lane_projection.zig", target, false, lane_imports);
    b.step("test-core-lane", "Run small synthetic projection checks on this Mac's tensor units, no models").dependOn(&b.addRunArtifact(lane_check).step);

    const marks_check = program(
        b,
        "tf-deltanet-marks-check",
        "Build the DeltaNet prompt chain's mark check on synthetic rows, no models",
        "zig/tests/deltanet_marks.zig",
        target,
        false,
        &.{ .{ .name = "metal", .module = metal }, .{ .name = "core_delta", .module = s.delta } },
    );
    b.step(
        "test-deltanet-marks",
        "Run the DeltaNet prompt chain's marks against segments ending there, no models",
    ).dependOn(&b.addRunArtifact(marks_check).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = s.delta })).step);

    const fork_tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/recurrent_forks.zig"), .target = target, .optimize = .ReleaseSafe }) });
    test_step.dependOn(&b.addRunArtifact(fork_tests).step);
    b.step("test-recurrent-forks", "Host tests for recurrent lane lifecycle and rollback").dependOn(&b.addRunArtifact(fork_tests).step);
    const attention = b.createModule(.{ .root_source_file = b.path("zig/src/core/shared_attention.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    const kv_layout = b.createModule(.{ .root_source_file = b.path("zig/src/core/shared_kv.zig"), .target = target, .optimize = .ReleaseSafe });
    const see_host = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/lanes_see_host.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } }) });
    test_step.dependOn(&b.addRunArtifact(see_host).step);
    const see = program(b, "tf-lanes-see-check", "Build synthetic shared-context checks, no GPU execution", "zig/tests/lanes_see.zig", target, false, &.{ .{ .name = "metal", .module = metal }, .{ .name = "shared_attention", .module = attention }, .{ .name = "shared_kv", .module = kv_layout } });
    b.step("test-lanes-see", "Run small shared-context, mask, position and KV append device checks").dependOn(&b.addRunArtifact(see).step);

    const qwen_core = b.createModule(.{ .root_source_file = b.path("zig/qwen27_core.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tokenizer", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true }) } } });
    const qwen27 = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen27/qwen27.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "core", .module = qwen_core }, .{ .name = "metal", .module = metal } } });
    const dflash = b.createModule(.{ .root_source_file = b.path("zig/src/families/dflash/root.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "core", .module = qwen_core }, .{ .name = "metal", .module = metal } } });
    qwen27.addImport("dflash", dflash);
    for ([_]struct { []const u8, *std.Build.Module }{ .{ "core", qwen_core }, .{ "core_lane", core_lane }, .{ "core_row", core_row }, .{ "bf16_topk", s.bf16_topk }, .{ "bf16_topk_gpu", s.bf16_topk_gpu }, .{ "tree_round", s.tree_round }, .{ "tree_round_gpu", s.tree_round_gpu }, .{ "tree_commit_gpu", s.tree_commit }, .{ "draft_ops", s.draft_ops }, .{ "kernel_sources", sources } }) |m| qwen_core.addImport(m[0], m[1]);
    for ([_]struct { []const u8, *std.Build.Module }{ .{ "core_lane", core_lane }, .{ "qwen_runtime_sources", s.runtime_sources }, .{ "core_delta", s.delta }, .{ "qwen_gdn_source", s.gdn_source }, .{ "kernel_sources", sources }, .{ "bf16_topk", s.bf16_topk } }) |m| qwen27.addImport(m[0], m[1]);
    for ([_]*std.Build.Module{ s.bf16_topk, s.tree_round, s.draft_ops }) |m| test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);

    const family: []const std.Build.Module.Import = &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "core", .module = qwen_core }, .{ .name = "metal", .module = metal } };
    _ = program(b, "tf-qwen27-run", "Build the native greedy, chunk and prompt-speed check on real weights", "zig/tests/qwen27/run.zig", target, true, &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "core", .module = qwen_core }, .{ .name = "metal", .module = metal }, .{ .name = "core_lane", .module = core_lane }, .{ .name = "qwen_runtime_sources", .module = s.runtime_sources }, .{ .name = "qwen_gdn_source", .module = s.gdn_source } });
    _ = program(b, "tf-sensenova-oracle", "Build the SenseNova-Loop-9B HF PyTorch oracle verifier and LinearGpu microbench", "zig/tests/qwen27/sensenova_oracle.zig", target, true, family);
    _ = program(b, "tf-qwen27-attention-fused", "Build the fused-chain versus tail-kernel attention byte check on this Mac's GPU, no models", "zig/tests/qwen27/attention_fused.zig", target, false, &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "metal", .module = metal }, .{ .name = "qwen_runtime_sources", .module = s.runtime_sources } });
    _ = program(b, "tf-qwen27-attention-pages", "Build the KV-page attention kernels against main's, bit for bit through shuffled pages, no models", "zig/tests/qwen27/attention_pages.zig", target, false, &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "metal", .module = metal } });
    _ = program(b, "tf-qwen27-attention-share", "Build the KV-page attention timed with streams on one prefix's pages against copies, no models", "zig/tests/qwen27/attention_share.zig", target, false, &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "metal", .module = metal } });
    _ = program(b, "tf-qwen27-prompt-causal", "Build tensor-unit prompt partial and mixer bytes against the frozen causal baseline", "zig/tests/qwen27/prompt_causal.zig", target, false, &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "metal", .module = metal } });
    const causal_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/qwen27/prompt_causal_source.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "qwen27", .module = qwen27 }} }) }));
    b.step("test-qwen27-prompt-causal-host", "Pin the tensor-unit prompt baseline and paged generator edits").dependOn(&causal_tests.step);
    test_step.dependOn(&causal_tests.step);
    _ = program(b, "tf-qwen27-attention-precision", "Build decode attention's error against a float64 reference on this Mac, no models", "zig/tests/qwen27/attention_precision.zig", target, false, &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "metal", .module = metal }, .{ .name = "qwen_runtime_sources", .module = s.runtime_sources } });
    _ = program(b, "tf-qwen27-projection-cases", "Build real-input production projection precision replay", "zig/tests/qwen27/projection_cases.zig", target, true, &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "metal", .module = metal } });
    _ = program(b, "tf-qwen27-dflash-run", "Build the explicit draft prototype and its plain comparison on real weights", "zig/tests/qwen27/dflash_run.zig", target, true, family);
    const engine_only: []const std.Build.Module.Import = &.{ .{ .name = "tensorfold", .module = engine }, .{ .name = "metal", .module = metal } };
    // the TP gate before any wire: ranks = 1 parity, then two rank-local shards through the loopback link
    const tp_check = program(b, "tf-qwen27-tp-check", "The 27B TP gate: ranks = 1 parity, then the two-rank loopback stream (SKIP without a checkpoint)", "zig/tests/qwen27/tp_check.zig", target, true, engine_only);
    test_step.dependOn(&b.addRunArtifact(tp_check).step);
    _ = program(b, "tf-qwen27-pages-resume", "Build kept states saved, restored and moved through KV pages against main's, no models", "zig/tests/qwen27/pages_resume.zig", target, false, engine_only);
    _ = program(b, "tf-qwen27-empty-keep", "Build shared empty/full keep state checks", "zig/tests/qwen27/empty_keep.zig", target, false, engine_only);
    _ = program(b, "tf-qwen27-keep-error", "Build the check that a failing keep returns its error, never aborting", "zig/tests/qwen27/keep_error.zig", target, false, engine_only);
    _ = program(b, "tf-qwen27-synthetic", "Build bounded synthetic native hybrid chunk checks, no models", "zig/tests/qwen27/synthetic.zig", target, false, engine_only);
    const sample_gpu = program(b, "tf-qwen27-sample-gpu", "Build Qwen27 Metal BF16 top-k + binary64 sampler parity check, no models", "zig/tests/qwen27/sample_gpu.zig", target, false, engine_only);
    b.step("test-qwen27-sample-gpu", "Run Qwen27 Metal GPU greedy+seeded sampler parity check vs host reference").dependOn(&b.addRunArtifact(sample_gpu).step);
    const tail_check = program(b, "tf-qwen27-prompt-tail", "Build the synthetic prompt tail versus every-row byte check, no models", "zig/tests/qwen27/prompt_tail.zig", target, false, engine_only);
    b.step("test-qwen27-prompt-tail", "Run the synthetic prompt tail byte check on this Mac's GPU, no models").dependOn(&b.addRunArtifact(tail_check).step);
    _ = program(b, "tf-qwen27-dflash-synthetic", "Build model-free native draft context/forward/tree check", "zig/tests/qwen27/dflash_runtime.zig", target, false, engine_only);
    _ = program(b, "tf-qwen27-dflash-skip", "Build the verbatim-copy skip round's Generation check on this Mac, no models", "zig/tests/qwen27/dflash_skip_runtime.zig", target, false, engine_only);
    _ = program(b, "tf-qwen27-widths", "Build the projections at every oQ width before tensor units: float64, row windows, mixed stacks, embedding", "zig/tests/qwen27/widths.zig", target, false, engine_only);
    _ = program(b, "tf-qwen27-dflash-refine", "Build the drafter refinement probe (top-1 by block position, masked versus given)", "zig/tests/qwen27/dflash_refine.zig", target, false, engine_only);

    // the engine's own engine_api when it has one, so a tool importing both holds the file in one module
    const api = engine.import_table.get("engine_api") orelse b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    // memory_controller.zig imports living: the engine's own, so a file belongs to one module in each tool
    const living = engine.import_table.get("living") orelse b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const host = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_served.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "living", .module = living } } });
    host.addImport("build_options", build_options);
    const served: []const std.Build.Module.Import = &.{ .{ .name = "tensorfold", .module = engine }, .{ .name = "metal", .module = metal }, .{ .name = "engine_api", .module = api }, .{ .name = "qwen27_served", .module = host } };
    // RFC #2005: the 27B as one Metal stage of a ring, fabric/stage's driver over its binding
    const stage_link = @import("stage.zig").module(b, target, .ReleaseSafe);
    const metal_stage = b.createModule(.{ .root_source_file = b.path("zig/src/native/qwen27_stage.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "stage", .module = stage_link } } });
    _ = program(b, "tf-qwen27-stage", "Build the 27B stage check: one engine's logits, or rank N of a Metal stage ring", "zig/tests/qwen27/stage.zig", target, false, &.{ .{ .name = "metal", .module = metal }, .{ .name = "stage", .module = stage_link }, .{ .name = "qwen27_stage", .module = metal_stage } });
    _ = program(b, "tf-qwen27-speed-served", "Build long secondary-slot prompt and shared drafting checks", "zig/tests/qwen27/speed_served.zig", target, false, served);
    _ = program(b, "tf-qwen27-served-check", "Build synthetic CLI versus served-host token check", "zig/tests/qwen27/served.zig", target, false, served);
    _ = program(b, "tf-qwen27-dflash-served-check", "Build synthetic drafted CLI versus served-host token check", "zig/tests/qwen27/dflash_served.zig", target, false, served);
    _ = program(b, "tf-qwen27-lanes-check", "Build synthetic lane-core versus plain greedy token and state check", "zig/tests/qwen27/lanes_check.zig", target, false, served);
    _ = program(b, "tf-qwen27-lanes-run", "Build the real-weight serial versus lane-core A/B", "zig/tests/qwen27/lanes_run.zig", target, false, served);
    _ = program(b, "tf-qwen27-bench", "Build the projection-split, one-row floor and shared-round timing bench on real weights", "zig/tests/qwen27/bench.zig", target, false, served);
    _ = program(b, "tf-qwen27-qk-ab", "Build tf_lane_reg against qk, interleaved on real weights", "zig/tests/qwen27/qk_ab.zig", target, false, served);
    _ = program(b, "tf-qwen27-glue-ab", "Build the general glue against the flat kernels, interleaved on real weights", "zig/tests/qwen27/glue_ab.zig", target, false, served);
    _ = program(b, "tf-qwen27-metal4-ab", "Build Metal 3 against Metal 4 verify passes, interleaved on real weights", "zig/tests/qwen27/metal4_ab.zig", target, false, served);
    _ = program(b, "tf-qwen27-stack-ab", "Build stock kernels on Metal 3 against qk, flat glue and Metal 4, interleaved on real weights", "zig/tests/qwen27/stack_ab.zig", target, false, served);
    _ = program(b, "tf-qwen27-classes", "Build the per-class projection GPU time against the weight-bytes roofline on real weights", "zig/tests/qwen27/classes.zig", target, false, served);
    _ = program(b, "tf-qwen27-streams", "Build the real-weight check that shared rounds keep each stream's logits alone", "zig/tests/qwen27/streams.zig", target, false, served);
    _ = program(b, "tf-qwen27-dspine-gate", "Build the DSpine one-round gate: MLX reference taps in, Metal drafts and top-16 compared", "zig/tests/qwen27/dspine_gate.zig", target, false, served);
    _ = program(b, "tf-qwen27-dspine-run", "Build one-stream greedy speed: plain, DFlash2 trees and DSpine chains", "zig/tests/qwen27/dspine_run.zig", target, false, served);
    _ = program(b, "tf-qwen27-reuse", "Qwen27 prompt reuse through the served host against fresh prompt passes: states and replies", "zig/tests/qwen27/reuse.zig", target, false, served);
    _ = program(b, "tf-qwen27-marks", "Build native marked-prefix state and continuation checks on real weights", "zig/tests/qwen27/marks.zig", target, false, served);
    const fabric = engine.import_table.get("fabric").?; // hybrid_state is a fabric file: one module owns it
    const import_imports: []const std.Build.Module.Import = &.{ served[0], served[1], served[2], served[3], .{ .name = "fabric", .module = fabric } };
    _ = program(b, "tf-qwen27-import", "Build #1594 step 2b's Mac half: a state in the hybrid order restored, its logits checked", "zig/tests/qwen27/import.zig", target, false, import_imports);
    _ = program(b, "tf-qwen27-runtime", "Compile native Qwen interfaces without running a GPU", "zig/tests/qwen27/runtime.zig", target, false, &.{.{ .name = "qwen27", .module = qwen27 }});
    _ = program(b, "tf-qwen27-weights", "Build CPU-only Qwen checkpoint metadata validator", "zig/tests/qwen27/weights.zig", target, false, &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "core", .module = qwen_core } });
    _ = program(b, "tf-qwen27-dflash-inspect", "Build CPU-only target/drafter graph validator", "zig/tests/qwen27/dflash_weights.zig", target, false, &.{ .{ .name = "qwen27", .module = qwen27 }, .{ .name = "core", .module = qwen_core } });

    const qwen_tests = b.addRunArtifact(b.addTest(.{ .root_module = qwen27 }));
    test_step.dependOn(&qwen_tests.step);
    const qwen_test_step = b.step("test-qwen27", "CPU Qwen config, affine and complete tensor graph contracts");
    qwen_test_step.dependOn(&qwen_tests.step);
    const exl3_host = b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = &.{"qwen27 exl3 host:"} }));
    b.step("test-qwen27-exl3-host", "Qwen27 EXL3 MoE and BF16 bounds refusal checks without a GPU").dependOn(&exl3_host.step);
    const lora_host = b.addRunArtifact(b.addTest(.{ .root_module = qwen27, .filters = &.{"Metal LoRA host bounds"} }));
    b.step("test-qwen27-lora-host", "Qwen27 Metal PEFT LoRA dispatch bounds refusal checks without a GPU").dependOn(&lora_host.step);
    const exl3_metal = b.addRunArtifact(b.addTest(.{ .root_module = engine, .filters = &.{"qwen27 exl3 GPU:"} }));
    b.step("test-qwen27-exl3-metal", "Qwen27 EXL3 MoE and BF16 0-ULP row-invariance on live Metal GPU").dependOn(&exl3_metal.step);
    retainedTapHost(b, target, test_step);

    const header_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/safetensors.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true }) }));
    qwen_test_step.dependOn(&header_tests.step);
    test_step.dependOn(&header_tests.step);
    const profile_tests = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/gpu_profile.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "metal", .module = metal }} }) }));
    qwen_test_step.dependOn(&profile_tests.step);
    test_step.dependOn(&profile_tests.step);

    const q27_mem = b.createModule(.{
        .root_source_file = b.path("zig/src/native/qwen27_memory.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "engine_api", .module = api }, .{ .name = "metal", .module = metal }, .{ .name = "tensorfold", .module = engine }, .{ .name = "living", .module = living } },
    });
    const living_mem_host = b.addRunArtifact(b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/qwen27/living_memory_host.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .link_libc = true,
            .imports = &.{ .{ .name = "living", .module = living }, .{ .name = "qwen27_memory", .module = q27_mem } },
        }),
    }));
    b.step("test-qwen27-living-memory-host", "Qwen27 Metal living memory layout and arch signature host checks").dependOn(&living_mem_host.step);
    qwen_test_step.dependOn(&living_mem_host.step);
    test_step.dependOn(&living_mem_host.step);

    const living_mem_gpu = program(b, "tf-qwen27-living-memory", "Build synthetic Qwen27 Metal living weights end-to-end GPU check, no models", "zig/tests/qwen27/living_memory_gpu.zig", target, false, &.{
        .{ .name = "tensorfold", .module = engine },
        .{ .name = "metal", .module = metal },
        .{ .name = "living", .module = living },
        .{ .name = "qwen27_memory", .module = q27_mem },
    });
    b.step("test-qwen27-living-memory-gpu", "Run Qwen27 Metal living weights teach/reload/restore/untaught parity on this Mac GPU, no models").dependOn(&b.addRunArtifact(living_mem_gpu).step);
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .link_libc = true }));
    const moe_pocket = b.createModule(.{
        .root_source_file = b.path("zig/src/families/qwen3_5/moe_pocket.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "living", .module = living }, .{ .name = "core", .module = core }, .{ .name = "kernel_sources", .module = sources } },
    });
    const moe_pocket_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/qwen35_moe_pocket_metal.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "core", .module = core }, .{ .name = "living", .module = living }, .{ .name = "qwen35_moe_pocket", .module = moe_pocket } },
    }) }));
    moe_pocket_run.has_side_effects = true;
    b.step("test-qwen35-moe-pocket-metal", "Qwen3.6-35B-A3B Living Weights Metal GPU gated pocket and exact group-64 MoE FD backward gate").dependOn(&moe_pocket_run.step);
}
/// The external drafter's retained features with recording Metal buffers and no GPU execution.
pub fn retainedTapHost(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const metal = b.createModule(.{ .root_source_file = b.path("zig/residency_recording_metal.zig"), .target = target });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .link_libc = true });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const draft_ids = b.createModule(.{ .root_source_file = b.addWriteFiles().add("retained_tap_draft_ids.zig", "pub const text = \"\";\n") });
    const engine = b.createModule(.{
        .root_source_file = b.path("zig/src/tensorfold.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "kernel_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") }) },
            .{ .name = "nemotron_draft_ids", .module = draft_ids },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "fabric", .module = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = target }) },
            .{ .name = "living", .module = b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target }) },
        },
    });
    engine.addImport("engine_api", api);
    engine.addImport("inkling2_small_ops_plan", b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/small_ops_plan.zig"), .target = target, .optimize = .Debug }));
    _ = engineModules(b, target, metal, engine.import_table.get("kernel_sources").?, engine);
    const root = b.createModule(.{
        .root_source_file = b.path("zig/retained_taps_host.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "tensorfold", .module = engine }, .{ .name = "metal", .module = metal }, .{ .name = "engine_api", .module = api } },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"qwen27 retained taps:"} }));
    b.step("test-qwen27-retained-taps-host", "Retained prompt and selected verify taps with planted host-byte controls").dependOn(&run.step);
    test_step.dependOn(&run.step);
}

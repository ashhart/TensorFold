//! The kernel contract's programs: tf-kernel-contract on Metal, and `zig build kernel-contract` that runs the gates.
const std = @import("std");

/// The contract module alone (its host tests run in `zig build test` through core/root.zig).
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/core/contract.zig"), .target = target, .optimize = optimize });
    m.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    return m;
}

fn runtimePlan(b: *std.Build, glue: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/metal/runtime_plan.zig"),
        .imports = &.{.{ .name = "inkling2_glue_plan", .module = glue }},
    });
}

/// `test-kernel-contract` on every host: the gates' own tests and every registered launch against every chip's limits.
pub fn hostTests(b: *std.Build, family: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    // Share one contract module so shared_filtered_tests compiles test-kernel-contract, xpu-attn, and kernel-seed once.
    const contract = module(b, b.graph.host, optimize);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = contract }));
    run.has_side_effects = true;
    const attn = b.addTest(.{ .root_module = contract, .filters = &.{"XPU attention:"} });
    b.step("test-xpu-attn-contract-host", "Decode attention's float64 reference, tree, tail and sum fixtures (no GPU)").dependOn(&b.addRunArtifact(attn).step);
    b.step("test-xe2-dpas-host", "The Xe2 DPAS model against operands measured on the card (no GPU)").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = contract, .filters = &.{"xe2 dpas:"} })).step);
    b.step("test-kernel-seed-host", "Named contract fixtures keep their seed when entries are inserted").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = contract, .filters = &.{"contract seed:"} })).step);
    const step = b.step("test-kernel-contract", "The kernel contract's host tests: gate logic, controls, every launch against every chip");
    step.dependOn(&run.step);
    if (b.top_level_steps.get("test-lfm-metal-argmax-host")) |lfm_argmax| step.dependOn(&lfm_argmax.step);
    @import("clef_cuda_contract.zig").hostTest(b, step);
    @import("rms_norm_test.zig").hostTest(b, step);
    @import("bf16_round_test.zig").hostTest(b, step);
    @import("split_k_merge_test.zig").hostTest(b, step);
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const fp8_half = b.createModule(.{
            .root_source_file = b.path("zig/tests/contract/fp8_half_exact_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        fp8_half.addIncludePath(b.path("zig/kernels/metal/core"));
        fp8_half.addCSourceFile(.{ .file = b.path("zig/tests/contract/fp8_half_exact.cpp"), .flags = &.{"-fno-exceptions"} });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fp8_half })).step);
    }
    const draft_bits = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/qwen4_dflash2_bits.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    }) }));
    b.step("test-qwen4-dflash2-contract-host", "DFlash2 arithmetic NaN convention and strict finite, copy and repeat bits").dependOn(&draft_bits.step);
    step.dependOn(&draft_bits.step);
    const draft_compare = b.createModule(.{
        .root_source_file = b.path("zig/qwen4_dflash2_compare_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    });
    draft_compare.addImport("qwen4", draft_compare);
    const compare_run = b.addRunArtifact(b.addTest(.{ .root_module = draft_compare }));
    draft_bits.step.dependOn(&compare_run.step);
    const q27_pages = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/q27_paged_cases.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "contract", .module = contract },
            .{ .name = "kernel_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") }) },
        },
    }) }));
    b.step("test-qwen27-paged-contract-host", "Paged prompt source controls, shuffled pages and boundary witnesses without a device").dependOn(&q27_pages.step);
    step.dependOn(&q27_pages.step);
    const lookup = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_flashnext_35b_lookup_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "contract", .module = contract }},
    }) }));
    b.step("test-flashnext-35b-lookup-host", "Flash Next 35B embed and PLE lookup words byte for byte against integer rationals").dependOn(&lookup.step);
    step.dependOn(&lookup.step);
    const inkling2_glue_plan = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/glue_plan.zig") });
    const inkling_controls = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_inkling2_controls_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "contract", .module = contract },
            .{ .name = "inkling2_metal", .module = @import("inkling2_sources.zig").standalone(b, b.graph.host, .debug) },
            .{ .name = "inkling2_glue_plan", .module = inkling2_glue_plan },
            .{ .name = "inkling2_loop_plan", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/loop_plan.zig") }) },
            .{ .name = "inkling2_runtime_plan", .module = runtimePlan(b, inkling2_glue_plan) },
            .{ .name = "inkling2_tree_plan", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/tree_plan.zig") }) },
            .{ .name = "inkling2_small_ops_plan", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/small_ops_plan.zig") }) },
            .{ .name = "inkling2_experts_plan", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/experts_plan.zig") }) },
        },
    }) }));
    b.step("test-inkling2-controls-host", "Inkling 2 Mini source controls plant one fault without a Metal compiler").dependOn(&inkling_controls.step);
    step.dependOn(&inkling_controls.step);
    const chain_metal = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/inkling2_chain_metal.zig") });
    const chain_ref = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/metal/ref.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "metal", .module = chain_metal }},
    });
    const chain_dispatch = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/families/inkling2/metal/chain_dispatch_host_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "metal", .module = chain_metal },
            .{ .name = "inkling2_metal", .module = @import("inkling2_sources.zig").standalone(b, b.graph.host, .debug) },
            .{ .name = "inkling2_glue_plan", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/glue_plan.zig") }) },
            .{ .name = "inkling2_loop_plan", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/loop_plan.zig") }) },
            .{ .name = "inkling2_metal_ref", .module = chain_ref },
        },
    }) }));
    b.step("test-inkling2-chains-host", "Inkling paired router and gate selectors record exact pipelines and launch shapes").dependOn(&chain_dispatch.step);
    step.dependOn(&chain_dispatch.step);
    const mapping_stub = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_mapping_host.zig") });
    const llama_controls = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_llama_controls.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "contract", .module = contract },
            .{ .name = "metal", .module = mapping_stub },
            .{ .name = "tensorfold", .module = mapping_stub },
            .{ .name = "kernel_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") }) },
        },
    }) }));
    b.step("test-llama-controls-host", "Llama's source controls plant one fault without a device or shader compiler").dependOn(&llama_controls.step);
    step.dependOn(&llama_controls.step);
    const family_host = b.createModule(.{
        .root_source_file = b.path("zig/metal_contract_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "contract", .module = contract },
            .{ .name = "metal", .module = b.createModule(.{ .root_source_file = b.path("zig/gemma4_inert_metal.zig") }) },
            .{ .name = "kernel_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") }) },
        },
    });
    family_host.addImport("tensorfold", family_host);
    const family_run = b.addRunArtifact(b.addTest(.{ .root_module = family_host, .filters = &.{"Metal family contract:"} }));
    b.step("test-metal-family-contract-host", "Production llama catalogue and Qwen27 fixture lifetime without devices").dependOn(&family_run.step);
    b.step("test-llama-fit-host", "Llama's Metal fit against its live load budget, stream plan and shard bytes, no device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family_host, .filters = &.{"llama fit:"} })).step);
    const ling_mla_controls = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_ling_mla_controls.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "contract", .module = contract },
            .{ .name = "ling_metal", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/ling_sources.zig") }) },
        },
    }) }));
    b.step("test-ling-mla-controls-host", "Ling MLA source controls plant one fault without a device or shader compiler").dependOn(&ling_mla_controls.step);
    step.dependOn(&ling_mla_controls.step);
    const ling_tfq6 = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_ling_tfq6_controls.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "contract", .module = contract },
            .{ .name = "ling_metal", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/ling_sources.zig") }) },
        },
    }) }));
    b.step("test-ling-tfq6-contract-host", "Ling TFQ6 source controls and the host side of its gates, no device").dependOn(&ling_tfq6.step);
    step.dependOn(&ling_tfq6.step);
    const mapping_tf = b.createModule(.{ .root_source_file = b.path("zig/lfm2_mapping_tf.zig"), .imports = &.{
        .{ .name = "metal", .module = mapping_stub },
        .{ .name = "kernel_sources", .module = mapping_stub },
    } });
    const mapping_inkling = @import("inkling2_sources.zig").standalone(b, b.graph.host, .debug);
    const mapping_root = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_mapping_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "contract", .module = contract },
            .{ .name = "inkling2_metal", .module = mapping_inkling },
            .{ .name = "inkling2_exl3_metal", .module = @import("inkling2_sources.zig").exl3(b, b.graph.host, .debug) },
            .{ .name = "nemochonk_metal", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/nemochonk/sources.zig") }) },
            .{ .name = "metal", .module = mapping_stub },
            .{ .name = "tensorfold", .module = mapping_tf },
            .{ .name = "kernel_sources", .module = mapping_inkling.import_table.get("kernel_sources").? },
            .{ .name = "mlx_tf_kernels", .module = b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/kernels/embed.zig") }) },
            .{ .name = "mlx_tf_tfq5_tables", .module = b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/src/tfq5_tables.zig") }) },
            .{ .name = "nemochonk_wide_sources", .module = nemochonkWideSources(b) },
            .{ .name = "nemochonk_gdp_sources", .module = nemochonkGdpSources(b) },
            .{ .name = "nemochonk_exl3_sources", .module = nemochonkExl3Sources(b) },
        },
    });
    const mapping = b.addRunArtifact(b.addTest(.{ .root_module = mapping_root }));
    mapping.has_side_effects = true;
    b.step("test-metal-launch-map-host", "Every registered Metal launch maps without a device or shader compiler").dependOn(&mapping.step);
    const dspark_mapping = b.addRunArtifact(b.addTest(.{ .root_module = mapping_root, .filters = &.{"Metal launch map: every DSpark"} }));
    b.step("test-inkling2-launch-map-host", "Every Inkling DSpark launch resolves without other families' device checks").dependOn(&dspark_mapping.step);
    step.dependOn(&mapping.step);
    const precision = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/attention_precision.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    }) }));
    b.step("test-attention-precision-host", "Shared attention precision mode, source and kept-state identity").dependOn(&precision.step);
    step.dependOn(&precision.step);
    const rig = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_rig.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "cuda", .module = @import("cuda_runtime.zig").runtime(b, b.graph.host, .debug, &.{}) }},
    });
    const rig_test = b.addRunArtifact(b.addTest(.{ .root_module = rig, .filters = &.{"completed CUDA fixtures"} }));
    b.step("test-cuda-contract-lifetime-host", "Completed CUDA fixtures free buffers once and remain reusable").dependOn(&rig_test.step);
    step.dependOn(&rig_test.step);
    const family_sets_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_family_sets.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "cuda", .module = @import("cuda_runtime.zig").runtime(b, b.graph.host, .debug, &.{}) },
            .{ .name = "core", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/core/contract/contract.zig"),
                .target = b.graph.host,
                .optimize = .debug,
            }) },
        },
    });
    const family_sets_test = b.addRunArtifact(b.addTest(.{ .root_module = family_sets_mod, .filters = &.{"contract family sets:"} }));
    step.dependOn(&family_sets_test.step);
    const repetition_fixture = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/repetition_hf_fixture_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    }) }));
    b.step("test-repetition-fixture-host", "Pinned Hugging Face repetition cases and their independent assertions").dependOn(&repetition_fixture.step);
    step.dependOn(&repetition_fixture.step);
    step.dependOn(family);
    const rotary = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/rotary_cache_positions.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    }) }));
    b.step("test-rotary-cache-positions-host", "Cache-check positions match the consumed pooled axes without shaders").dependOn(&rotary.step);
    step.dependOn(&rotary.step);
    const zstd = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/contract/fatbin_zstd.zig"),
        .target = b.graph.host,
    }) }));
    b.step("test-fatbin-zstd-host", "Bounded compressed-image reader and encoded expansion controls").dependOn(&zstd.step);
    step.dependOn(&zstd.step);
    const out_sums = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/q27_out_sums_inputs.zig"),
        .target = b.graph.host,
        .imports = &.{.{ .name = "contract", .module = contract }},
    }) }));
    b.step("test-q27-out-sums-host", "BF16 output sums keep a discriminating accumulator fixture").dependOn(&out_sums.step);
    step.dependOn(&out_sums.step);
    const delta = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/delta_slots_contract_test.zig"),
        .target = b.graph.host,
        .imports = &.{.{ .name = "contract", .module = contract }},
    }) }));
    b.step("test-delta-slots-contract-host", "FP64 DeltaNet and slot corruption controls without shaders").dependOn(&delta.step);
    step.dependOn(&delta.step);
    const nvfp4_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/drama3_nvfp4_ref.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "contract", .module = contract }},
    });
    const nvfp4 = b.addRunArtifact(b.addTest(.{ .root_module = nvfp4_module }));
    b.step("test-drama-nvfp4-reference-host", "NVFP4 scalar reference and reduced-accumulator discrimination").dependOn(&nvfp4.step);
    step.dependOn(&nvfp4.step);
    const nemotron = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/nemotron_experts_contract_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{.{ .name = "contract", .module = contract }},
    }) }));
    const nemotron_step = b.step("test-nemotron-experts-contract-host", "Nemotron routed-expert tables, float64 steps, stress and controls");
    step.dependOn(&nemotron.step);
    const geo_controls = b.addSystemCommand(&.{ "python3", "tools/zig/nemotron_geo_source_test.py" });
    geo_controls.addFileArg(std.Build.LazyPath.zig_exe);
    geo_controls.addFileArg(b.path("zig/nemotron_geo_repeated_compile.zig"));
    geo_controls.addFileArg(b.path("zig/nemotron_geo_conflicting_compile.zig"));
    geo_controls.setCwd(b.path("."));
    nemotron_step.dependOn(&nemotron.step);
    nemotron_step.dependOn(&geo_controls.step);
    step.dependOn(&geo_controls.step);
    const shared_gate = b.addRunArtifact(b.addTest(.{ .root_module = nvfp4_module, .filters = &.{"shared gate stress"} }));
    b.step("test-drama-combine-stress-host", "Shared-gate stress remains discriminating after nonlinear output").dependOn(&shared_gate.step);
}

fn nemochonkWideSources(b: *std.Build) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/nemochonk/wide_sources.zig") });
}

fn nemochonkGdpSources(b: *std.Build) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/nemochonk/gdp_sources.zig") });
}

fn nemochonkExl3Sources(b: *std.Build) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/nemochonk/exl3_sources.zig") });
}
/// A compile-only root of metal_main.zig gets tf-kernel-contract's Inkling 2 and H3 image modules, the engine's shared.
pub fn metalRootImports(b: *std.Build, engine: *std.Build.Module, root: *std.Build.Module) void {
    root.addImport("fitq_plan", @import("metal_fitq_host.zig").module(b, root.resolved_target orelse b.graph.host, .debug, engine));
    root.addImport("fitq2_plan", @import("metal_fitq2_host.zig").module(b, root.resolved_target orelse b.graph.host, .debug, root.import_table.get("metal").?));
    root.addImport("weight_only_metal_main", b.createModule(.{ .root_source_file = b.path("zig/tests/fixtures/weight_only_metal_main.zig") }));
    root.addImport("w4a8_nax", w4Module(b, root.resolved_target orelse b.graph.host, .Debug, root.import_table.get("metal").?, root.import_table.get("kernel_sources").?));
    inline for (.{ "inkling2_metal", "inkling2_exl3_metal", "inkling2_glue_plan", "inkling2_loop_plan", "inkling2_small_ops_plan" }) |name| root.addImport(name, engine.import_table.get(name).?);
    root.addImport("inkling2_runtime_plan", runtimePlan(b, engine.import_table.get("inkling2_glue_plan").?));
    root.addImport("nemochonk_metal", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/nemochonk/sources.zig") }));
    root.addImport("mlx_tf_kernels", b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/kernels/embed.zig") }));
    root.addImport("mlx_tf_tfq5_tables", b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/src/tfq5_tables.zig") }));
    root.addImport("nemochonk_wide_sources", nemochonkWideSources(b));
    root.addImport("nemochonk_gdp_sources", nemochonkGdpSources(b));
    root.addImport("nemochonk_exl3_sources", nemochonkExl3Sources(b));
    root.addImport("nemochonk_metallib", b.createModule(.{ .root_source_file = b.addWriteFiles().add("nemochonk_metallib.zig", "pub const bytes = \"\";\n") }));
    for (@import("h3_image_contract.zig").sources(b)) |image| root.addImport(image.name, image.module);
}

/// macOS: tf-kernel-contract over the engine's Metal kernels; `kernel-contract` runs it on this Mac's GPU.
pub fn metal(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal_mod: *std.Build.Module, engine: *std.Build.Module, sources: *std.Build.Module, kimi_metallib: *std.Build.Module, nemochonk_metallib: *std.Build.Module, test_step: *std.Build.Step) void {
    @import("qwen4.zig").utqFusedGpu(b, target, engine);
    @import("rotary_sweep.zig").steps(b, target, metal_mod);
    @import("ling_forward.zig").steps(b, target, optimize, metal_mod, sources, kimi_metallib);
    const inkling2_metal = engine.import_table.get("inkling2_metal").?;
    const inkling2_exl3_metal = engine.import_table.get("inkling2_exl3_metal").?;
    const inkling2_glue_plan = engine.import_table.get("inkling2_glue_plan").?;
    const inkling2_loop_plan = engine.import_table.get("inkling2_loop_plan").?;
    const inkling2_tree_plan = engine.import_table.get("inkling2_tree_plan").?;
    const inkling2_small_ops_plan = engine.import_table.get("inkling2_small_ops_plan").?;
    const image = @import("h3_image_contract.zig").sources(b);
    const exe = b.addExecutable(.{ .name = "tf-kernel-contract", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal_mod },
            .{ .name = "fitq_plan", .module = @import("metal_fitq_host.zig").module(b, target, optimize, engine) },
            .{ .name = "fitq2_plan", .module = @import("metal_fitq2_host.zig").module(b, target, optimize, metal_mod) },
            .{ .name = "tensorfold", .module = engine },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "w4a8_nax", .module = w4Module(b, target, optimize, metal_mod, sources) },
            .{ .name = "contract", .module = module(b, target, optimize) },
            .{ .name = "weight_only_metal_main", .module = b.createModule(.{ .root_source_file = b.path("zig/tests/fixtures/weight_only_metal_main.zig") }) },
            .{ .name = "h3_kernels", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/h3/kernels.zig") }) },
            .{ .name = "h3_image_encoder_kernels", .module = image[0].module },
            .{ .name = "h3_prompt_kernels", .module = image[1].module },
            .{ .name = "h3_image_decoder_kernels", .module = image[2].module },
            .{ .name = "ling_metal", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/ling_sources.zig") }) },
            .{ .name = "ling_route", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/ling/route.zig") }) },
            .{ .name = "masked_sources", .module = b.createModule(.{ .root_source_file = b.path("zig/masked_value_sources.zig"), .imports = &.{.{ .name = "kernel_sources", .module = sources }} }) },
            .{ .name = "inkling2_metal", .module = inkling2_metal },
            .{ .name = "inkling2_exl3_metal", .module = inkling2_exl3_metal },
            .{ .name = "nemochonk_metal", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/nemochonk/sources.zig") }) },
            .{ .name = "inkling2_glue_plan", .module = inkling2_glue_plan },
            .{ .name = "inkling2_loop_plan", .module = inkling2_loop_plan },
            .{ .name = "inkling2_tree_plan", .module = inkling2_tree_plan },
            .{ .name = "inkling2_runtime_plan", .module = runtimePlan(b, inkling2_glue_plan) },
            .{ .name = "inkling2_small_ops_plan", .module = inkling2_small_ops_plan },
            .{ .name = "mlx_tf_kernels", .module = b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/kernels/embed.zig") }) },
            .{ .name = "mlx_tf_tfq5_tables", .module = b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/src/tfq5_tables.zig") }) },
            .{ .name = "nemochonk_metallib", .module = nemochonk_metallib },
            .{ .name = "nemochonk_wide_sources", .module = nemochonkWideSources(b) },
            .{ .name = "nemochonk_gdp_sources", .module = nemochonkGdpSources(b) },
            .{ .name = "nemochonk_exl3_sources", .module = nemochonkExl3Sources(b) },
        },
    }) });
    const mixed_check = b.addExecutable(.{ .name = "tf-q27-mixed", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/q27_mixed_run.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal_mod }, .{ .name = "tensorfold", .module = engine }, .{ .name = "contract", .module = module(b, target, .ReleaseSafe) } },
    }) });
    b.step("tf-q27-mixed", "Build mixed-input attention intermediate and cache byte checks").dependOn(&b.addInstallArtifact(mixed_check, .{}).step);
    const qk_check = b.addExecutable(.{ .name = "tf-q27-qk", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/q27_qk_run.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal_mod }, .{ .name = "tensorfold", .module = engine }, .{ .name = "contract", .module = module(b, target, .ReleaseSafe) } },
    }) });
    b.step("tf-q27-qk", "Build fused Q/K norm and RoPE intermediate and cache byte checks").dependOn(&b.addInstallArtifact(qk_check, .{}).step);
    const cache_check = b.addExecutable(.{ .name = "tf-q27-qk-cache", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/q27_qk_cache_run.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal_mod }, .{ .name = "tensorfold", .module = engine }, .{ .name = "contract", .module = module(b, target, .ReleaseSafe) } },
    }) });
    b.step("tf-q27-qk-cache", "Build fused Q/K cache and packed-query byte checks").dependOn(&b.addInstallArtifact(cache_check, .{}).step);
    const sums_check = b.addExecutable(.{ .name = "tf-q27-out-sums", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/q27_out_sums_run.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal_mod }, .{ .name = "tensorfold", .module = engine }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "contract", .module = module(b, target, .ReleaseSafe) } },
    }) });
    b.step("tf-q27-out-sums", "Build every real Qwen27 layer's stored-output sums and projection byte check").dependOn(&b.addInstallArtifact(sums_check, .{}).step);
    const install = b.addInstallArtifact(exe, .{});
    b.step("tf-kernel-contract", "Build the kernel contract's Metal gates and controls (no run)").dependOn(&install.step);
    const exl3_suites = b.step("test-dsv41-exl3-contract", "DeepSeek V4.1 EXL3 contract suites free all they took when an allocation fails; short tables refused");
    for ([_][]const u8{
        "metal_dsv41_exl3_row.zig",         "metal_dsv41_exl3_prefill.zig",
        "metal_dsv41_exl3_rows.zig",        "metal_dsv41_x3.zig",
        "metal_dsv41_exl3_tensorops.zig",   "metal_dsv41_exl3_tensorops_moe.zig",
        "metal_dsv41_exl3_row.zig",         "metal_dsv41_exl3_prefill.zig",
        "metal_dsv41_exl3_rows.zig",        "metal_dsv41_x3.zig",
        "metal_dsv41_exl3_fast_decode.zig", "metal_dsv41_exl3_fast_decode_out.zig",
        "metal_dsv41_exl3_exact.zig",       "metal_dsv41_exl3_round.zig",
    }) |file| {
        const root = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/tests/contract/{s}", .{file})), .target = target, .optimize = optimize, .link_libc = true });
        for (exe.root_module.import_table.keys(), exe.root_module.import_table.values()) |name, m| root.addImport(name, m);
        exl3_suites.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"dsv41 exl3 suite:"} })).step);
    }
    const fd_qual_root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_dsv41_exl3_fast_decode_qual.zig"), .target = target, .optimize = optimize, .link_libc = true });
    for (exe.root_module.import_table.keys(), exe.root_module.import_table.values()) |name, m| fd_qual_root.addImport(name, m);
    b.step("test-dsv41-exl3-fast-decode-qual", "Fast decode full admitted-domain precision qualification sweep (Metal, CPU FP64)").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fd_qual_root, .filters = &.{"dsv41 exl3 qual:"} })).step);
    const ozaki_qual_root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_dsv41_exl3_ozaki_qual.zig"), .target = target, .optimize = optimize, .link_libc = true });
    for (exe.root_module.import_table.keys(), exe.root_module.import_table.values()) |name, m| ozaki_qual_root.addImport(name, m);
    b.step("test-dsv41-exl3-ozaki-qual", "Ozaki-II dense/shared exact rows=1..N qualification").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ozaki_qual_root, .filters = &.{"ozaki qual:"} })).step);
    const ink2_fp8_root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_inkling2_fp8_prefill.zig"), .target = target, .optimize = optimize, .link_libc = true });
    for (exe.root_module.import_table.keys(), exe.root_module.import_table.values()) |name, m| ink2_fp8_root.addImport(name, m);
    b.step("test-inkling2-fp8-contract", "Inkling 2 Mini Block-FP8 and prefill tl128 NAX gates 1-4 and planted controls on Metal").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ink2_fp8_root, .filters = &.{"inkling2 fp8 contract:"} })).step);
    const nc_gdp_root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_nemochonk_gdp.zig"), .target = target, .optimize = optimize, .link_libc = true });
    for (exe.root_module.import_table.keys(), exe.root_module.import_table.values()) |name, m| nc_gdp_root.addImport(name, m);
    b.step("test-nemochonk-gdp-contract", "NemoChonk GDP contract suite restores kernels and frees all allocations on OOM").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = nc_gdp_root, .filters = &.{"nemochonk gdp suite:"} })).step);
    const ink2_route32_root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_inkling2_exl3_route32.zig"), .target = target, .optimize = optimize, .link_libc = true });
    for (exe.root_module.import_table.keys(), exe.root_module.import_table.values()) |name, m| ink2_route32_root.addImport(name, m);
    const ink2_route32_run = b.addRunArtifact(b.addTest(.{ .root_module = ink2_route32_root, .filters = &.{"inkling2 exl3 route32 contract:"} }));
    ink2_route32_run.has_side_effects = true;
    b.step("test-inkling2-exl3-route32-contract", "Inkling 2 Mini EXL3 route32 gates 1-4, serial row reference and TwoSum planted control on Metal").dependOn(&ink2_route32_run.step);
    const ink2_v3_2band_root = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_inkling2_exl3_v3_2band.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal_mod },
            .{ .name = "inkling2_exl3_metal", .module = inkling2_exl3_metal },
            .{ .name = "exl3_format", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_format.zig") }) },
        },
    });
    const ink2_v3_2band_run = b.addRunArtifact(b.addTest(.{ .root_module = ink2_v3_2band_root, .filters = &.{"inkling2 exl3 v3 2-band:"} }));
    ink2_v3_2band_run.has_side_effects = true;
    b.step("test-inkling2-exl3-v3-2band", "Inkling 2 Mini EXL3 v3 2-band single-weight-read Metal GPU byte-equality and planted controls").dependOn(&ink2_v3_2band_run.step);
    const limits_run = b.addRunArtifact(exe);
    limits_run.addArg("--no-gates");
    limits_run.has_side_effects = true;
    b.step("metal-kernel-contract-limits", "Run all Metal launch limits on this GPU, without numerical gates").dependOn(&limits_run.step);
    const run = b.addRunArtifact(exe);
    b.step("kernel-contract", "Every registered kernel through the contract's gates on this GPU, each control red").dependOn(&run.step);
    const ling_gpu = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/ling_route_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal_mod },
            .{ .name = "route", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/ling/route.zig") }) },
            .{ .name = "ling_metal", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/ling/sources.zig") }) },
        },
    }) });
    b.step("test-ling-route-gpu", "Ling grouped route on this GPU against the host formula").dependOn(&b.addRunArtifact(ling_gpu).step);
    // limits_sources.zig's moe_source and main's kernel, copied so the test module needs none of qwen4's other imports.
    const q4_route_files = b.addWriteFiles();
    for ([_][]const u8{ "zig/src/families/qwen4/moe_route.metal", "zig/src/families/qwen4/moe_geometry.zig", "zig/tests/contract/qwen4_route_main.metal" }) |file| _ = q4_route_files.addCopyFile(b.path(file), std.fs.path.basename(file));
    const q4_route_text = "pub const moe_source = @import(\"std\").fmt.comptimePrint(\"#define Q4_MOE_TOP {d}\\n\", .{@import(\"moe_geometry.zig\").top}) ++ @embedFile(\"moe_route.metal\");\npub const main_route = @embedFile(\"qwen4_route_main.metal\");\n";
    const q4_route_root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_qwen4_route_exact.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "metal", .module = metal_mod },
        .{ .name = "qwen4_route_source", .module = b.createModule(.{ .root_source_file = q4_route_files.add("route_sources.zig", q4_route_text) }) },
    } });
    const q4_route_run = b.addRunArtifact(b.addTest(.{ .root_module = q4_route_root, .filters = &.{"qwen4 route exact:"} }));
    q4_route_run.has_side_effects = true;
    b.step("test-qwen4-route-exact-contract", "Qwen4 32-lane q4_route against main's insertion sort on this GPU: ids and weights byte for byte").dependOn(&q4_route_run.step);
    const q4_wide_paired_root = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_weight_only_wide_paired.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "metal", .module = metal_mod },
        .{ .name = "tensorfold", .module = engine },
        .{ .name = "kernel_sources", .module = sources },
        .{ .name = "contract", .module = module(b, target, optimize) },
    } });
    const q4_wide_paired = b.addTest(.{ .root_module = q4_wide_paired_root, .filters = &.{"qwen4 wide paired:"} });
    b.step("compile-qwen4-wide-paired", "Compile paired Metal wide vs scalar weight-only projection test without running a GPU").dependOn(&q4_wide_paired.step);
    const q4_wide_paired_run = b.addRunArtifact(q4_wide_paired);
    q4_wide_paired_run.has_side_effects = true;
    b.step("test-qwen4-wide-paired", "Paired wide vs scalar Metal weight-only projection bytes across Qwen4 geometry and edges on this GPU").dependOn(&q4_wide_paired_run.step);
    @import("rms_norm_test.zig").metalTest(b, target, optimize, metal_mod, sources);
    @import("bf16_round_test.zig").metalTest(b, target, optimize, metal_mod, sources);
    @import("split_k_merge_test.zig").metalTest(b, target, optimize, metal_mod, sources);
    const ling_kda_gpu = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/ling_kda_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal_mod },
            .{ .name = "kda", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/ling/kda.zig") }) },
            .{ .name = "kimi_metallib", .module = kimi_metallib },
        },
    }) });
    b.step("test-ling-kda-gpu", "Ling KDA mixer on this GPU against kda.zig, using k3_kda").dependOn(&b.addRunArtifact(ling_kda_gpu).step);
    const ling_mla_gpu = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/ling_mla_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal_mod },
            .{ .name = "mla", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/ling/mla.zig") }) },
            .{ .name = "kimi_metallib", .module = kimi_metallib },
            .{ .name = "ling_metal", .module = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/ling/sources.zig") }) },
        },
    }) });
    b.step("test-ling-mla-gpu", "Ling MLA mixer on this GPU around k3_mla, against mla.zig").dependOn(&b.addRunArtifact(ling_mla_gpu).step);
    // Inkling 2 Mini's dense-MMA tail: a partial row tile reads no row past its input, and its bits equal the matvec's.
    const dense_guard = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_inkling2_dense_guard.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal_mod },
            .{ .name = "tensorfold", .module = engine },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "inkling2_metal", .module = inkling2_metal },
        },
    }) });
    const dense_guard_run = b.addRunArtifact(dense_guard);
    dense_guard_run.has_side_effects = true; // a device run: never cached
    // The GPU faults on an out-of-bounds read only with Metal's shader validation; it aborts on the fault.
    dense_guard_run.setEnvironmentVariable("MTL_SHADER_VALIDATION", "1");
    dense_guard_run.setEnvironmentVariable("MTL_SHADER_VALIDATION_REPORT_TO_STDERR", "1");
    dense_guard_run.setEnvironmentVariable("MTL_SHADER_VALIDATION_ABORT_ON_FAULT", "1");
    b.step("test-inkling2-dense-guard", "Inkling 2 Mini's dense-MMA tail: no read past a partial tile's input, bits equal the matvec's").dependOn(&dense_guard_run.step);
    test_step.dependOn(&dense_guard_run.step);
    const logits_probe = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_inkling2_logits.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal_mod },
            .{ .name = "tensorfold", .module = engine },
            .{ .name = "contract", .module = module(b, target, optimize) },
            .{ .name = "inkling2_metal", .module = inkling2_metal },
        },
    }) });
    const logits_probe_run = b.addRunArtifact(logits_probe);
    b.step("test-inkling2-logits-probe", "Inkling 2 Mini coalesced logits Suite.registerProbe FailingAllocator OOM checks").dependOn(&logits_probe_run.step);
    test_step.dependOn(&logits_probe_run.step);
}

/// Linux: `kernel-contract` runs tf-cuda-test's kernel-contract command (kernels from -Dnvcc or -Dfatbins).
pub fn cuda(b: *std.Build, runner: *std.Build.Step.Compile, controls: ?std.Build.LazyPath, volta_controls: ?std.Build.LazyPath, h3: ?std.Build.LazyPath, h3_image: [2]?std.Build.LazyPath) *std.Build.Step {
    const opts = b.addOptions();
    opts.addOption(bool, "controls", controls != null);
    opts.addOption(bool, "volta_controls", volta_controls != null);
    runner.root_module.addOptions("contract_options", opts);
    const empty = b.addWriteFiles();
    runner.root_module.addAnonymousImport("fatbin_contract_controls", .{ .root_source_file = controls orelse empty.add("contract_controls.fatbin", "") });
    runner.root_module.addAnonymousImport("fatbin_contract_volta_controls", .{ .root_source_file = volta_controls orelse empty.add("contract_volta_controls.fatbin", "") });
    // MiniMax H3's image (the tf-h3 library's) for its kernels' registrations
    runner.root_module.addAnonymousImport("fatbin_h3", .{ .root_source_file = h3 orelse b.addWriteFiles().add("h3.fatbin", "") });
    @import("muse_glimmer_cuda.zig").addFatbinImports(b, runner.root_module);
    const names = [2][]const u8{ "h3_image_decoder", "h3_image_prompt" };
    for (names, h3_image) |n, file| runner.root_module.addAnonymousImport(b.fmt("fatbin_{s}", .{n}), .{ .root_source_file = file orelse b.addWriteFiles().add(b.fmt("{s}.fatbin", .{n}), "") });
    const qwen4_ple_root = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/qwen4_ple_qualification.zig"),
        .target = runner.root_module.resolved_target.?,
        .optimize = runner.root_module.optimize.?,
        .link_libc = true,
    });
    for ([_][]const u8{ "cuda", "core", "qwen4", "lanes" }) |n| qwen4_ple_root.addImport(n, runner.root_module.import_table.get(n).?);
    const qwen4_ple = b.addExecutable(.{ .name = "tf-cuda-qwen4-ple", .root_module = qwen4_ple_root });
    b.step("install-qwen4-ple-contract-runner", "Install the focused Qwen4 CUDA PLE and serving qualification runner").dependOn(&b.addInstallArtifact(qwen4_ple, .{}).step);
    const runner_install = b.addInstallArtifact(runner, .{});
    b.step("install-cuda-contract-runner", "Install the CUDA contract runner without executing it").dependOn(&runner_install.step);
    const install = b.step("kernel-contract-fatbins", "Install all CUDA contract images (fatbin/)");
    if (controls) |file| install.dependOn(&b.addInstallFile(file, "fatbin/contract_controls.fatbin").step);
    if (volta_controls) |file| install.dependOn(&b.addInstallFile(file, "fatbin/contract_volta_controls.fatbin").step);
    if (h3) |file| install.dependOn(&b.addInstallFile(file, "fatbin/h3.fatbin").step);
    for (names, h3_image) |n, file| if (file) |f| install.dependOn(&b.addInstallFile(f, b.fmt("fatbin/{s}.fatbin", .{n})).step);
    const run = b.addRunArtifact(runner);
    run.addArg("kernel-contract");
    b.step("kernel-contract", "Every registered CUDA kernel through the contract's gates on this GPU, each control red").dependOn(&run.step);
    const prefill_many = b.addRunArtifact(runner);
    prefill_many.addArg("qmm-prefill-many-contract");
    b.step("qmm-prefill-many-contract", "GB10 bit-exact multi-projection prompt launch against separate launches").dependOn(&prefill_many.step);
    const prefill_tile22 = b.addRunArtifact(runner);
    prefill_tile22.addArg("qmm-prefill-tile22-contract");
    b.step("qmm-prefill-tile22-contract", "GB10 large-prompt 2x2 tile against the default tile").dependOn(&prefill_tile22.step);
    const prefill_many_bench = b.addRunArtifact(runner);
    prefill_many_bench.addArg("qmm-prefill-many-bench");
    b.step("qmm-prefill-many-bench", "Same-process A-B-A screening for the GB10 prompt launch fusion").dependOn(&prefill_many_bench.step);
    const int4 = b.addRunArtifact(runner);
    int4.addArg("int4-contract");
    b.step("int4-contract", "The GPTQ int4 experts and head through gates 1-4 on this GPU, each planted control red").dependOn(&int4.step);
    const prompt_gemm_profile = b.addInstallArtifact(runner, .{});
    b.step("cuda-prompt-gemm-profile", "Install profiler-bearing CUDA runner without device execution").dependOn(&prompt_gemm_profile.step);
    return install;
}

fn w4Module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal_mod: *std.Build.Module, sources: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/core/w4a8_nax.zig"), .target = target, .optimize = optimize, .imports = &.{ .{ .name = "metal", .module = metal_mod }, .{ .name = "kernel_sources", .module = sources } } });
}

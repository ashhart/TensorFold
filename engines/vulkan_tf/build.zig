// Build script for TensorFold vulkan_tf executable and vulkantf shared library.
const std = @import("std");

pub fn build(b: *std.Build) void {
    const host_safe = b.option(bool, "host-release-safe", "Run drafter, sparse KV and vision shape host checks in ReleaseSafe") orelse false;
    const dynamic = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/batch_dynamic_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }) }));
    b.step("test-dynamic-streams-host", "Dynamic scheduler and stream admission without a GPU").dependOn(&dynamic.step);

    const server_http_test = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/server_http_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }), .filters = &.{ "server_http_test", "server_receive_test", "server_request", "server origin" } }));
    b.step("test-server-http-host", "Check HTTP reception, framing, JSON guards and response wire bytes without a GPU").dependOn(&server_http_test.step);

    const sampler_safety_test = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/sampler_safety_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }), .filters = &.{"sampler safety:"} }));
    b.step("test-sampler-safety-host", "Verify sampler empty-distribution and non-finite parameter safety without a GPU").dependOn(&sampler_safety_test.step);

    const image_safety_test = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/image_safety_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }), .filters = &.{"image safety:"} }));
    b.step("test-image-safety-host", "Verify image pixel caps and bounded zlib inflate against oversized headers and bombs").dependOn(&image_safety_test.step);
    const gguf_count_test = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/gguf_count_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
    }), .filters = &.{"GGUF count:"} }));
    b.step("test-gguf-count-host", "Verify GGUF tensor counts the file cannot hold refuse before the table is allocated").dependOn(&gguf_count_test.step);

    const tokenizer_safety_test = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tokenizer_safety_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }), .filters = &.{"tokenizer safety:"} }));
    b.step("test-tokenizer-safety-host", "Verify tokenizer.json id bounds, duplicate-id ownership, and OOM cleanup without a GPU").dependOn(&tokenizer_safety_test.step);
    const target = b.standardTargetOptions(.{});
    const optimize = if (host_safe) std.builtin.OptimizeMode.ReleaseSafe else b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const weights_moe_safety_mod = b.createModule(.{
        .root_source_file = b.path("src/weights_moe_safety_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    linkPlatformLibs(weights_moe_safety_mod, b.graph.host.result.os.tag);
    const weights_moe_safety_run = b.addRunArtifact(b.addTest(.{ .root_module = weights_moe_safety_mod }));
    b.step("test-weights-moe-safety-host", "Verify quantized weight geometry, MoE loaders, shard map ownership, and scratch layout without a GPU").dependOn(&weights_moe_safety_run.step);

    const unicode_mod = b.createModule(.{
        .root_source_file = b.path("../../zig/src/core/tokenizer/unicode.zig"),
        .target = target,
        .optimize = optimize,
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/vulkan_tf_entry.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    exe_mod.addImport("unicode", unicode_mod);
    linkPlatformLibs(exe_mod, target.result.os.tag);

    const exe = b.addExecutable(.{
        .name = "vulkan_tf",
        .root_module = exe_mod,
    });
    const install_exe = b.addInstallArtifact(exe, .{});
    b.getInstallStep().dependOn(&install_exe.step);
    b.step("exe", "Build and install vulkan_tf executable").dependOn(&install_exe.step);
    b.step("check-exe", "Compile the actual executable without creating a Vulkan device").dependOn(&exe.step);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    lib_mod.addImport("unicode", unicode_mod);
    linkPlatformLibs(lib_mod, target.result.os.tag);

    const lib = b.addLibrary(.{
        .name = "vulkantf",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    lib.step.dependOn(&exe.step);
    b.installArtifact(lib);
    b.step("check-lib", "Compile the actual C library without creating a Vulkan device").dependOn(&lib.step);

    const header_install = b.addInstallFile(b.path("include/vulkan_tf.h"), "include/vulkan_tf.h");
    b.getInstallStep().dependOn(&header_install.step);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run vulkan_tf");
    run_step.dependOn(&run_cmd.step);

    const vision_config = b.createModule(.{ .root_source_file = b.path("src/vision_config.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const vision_root = b.createModule(.{ .root_source_file = b.path("../../zig/engine_vision_config_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "vision_config", .module = vision_config }} });
    const vision_tests = b.addRunArtifact(b.addTest(.{ .root_module = vision_root }));
    const vision_guards = b.addRunArtifact(b.addTest(.{ .root_module = vision_config }));
    const vision_step = b.step("test-vision-config-host", "Published and refused vision config geometry without a GPU");
    vision_step.dependOn(&vision_tests.step);
    vision_step.dependOn(&vision_guards.step);

    const vision_spv_mod = b.createModule(.{
        .root_source_file = b.path("src/vision_spv_barrier_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    });
    const vision_spv_run = b.addRunArtifact(b.addTest(.{ .root_module = vision_spv_mod }));
    b.step("test-vision-spv-barrier-host", "Verify vision_spirv barrier reduction, LDS bounds, and 0-ULP parity").dependOn(&vision_spv_run.step);

    const vision_safety_mod = b.createModule(.{
        .root_source_file = b.path("src/vision_safety_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    });
    linkPlatformLibs(vision_safety_mod, b.graph.host.result.os.tag);
    const vision_safety_run = b.addRunArtifact(b.addTest(.{ .root_module = vision_safety_mod, .filters = &.{"vision safety:"} }));
    b.step("test-vision-safety-host", "Verify vision encoder pipeline ownership, quantized weight bounds, and patch/RoPE safety without a GPU").dependOn(&vision_safety_run.step);

    const bounds_mod = b.createModule(.{
        .root_source_file = b.path("src/tfq5_shard.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    });
    const bounds_test = b.addTest(.{ .root_module = bounds_mod, .filters = &.{"TFP5 header:"} });
    const bounds_step = b.step("test-tfq5-bounds-host", "Run TFQ header and shard bounds tests without a GPU");
    bounds_step.dependOn(&b.addRunArtifact(bounds_test).step);

    const tfq5_barrier_mod = b.createModule(.{
        .root_source_file = b.path("src/tfq5_barrier_spv_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    });
    const tfq5_barrier_run = b.addRunArtifact(b.addTest(.{ .root_module = tfq5_barrier_mod }));
    const tfq5_barrier_step = b.step("test-tfq5-barrier-spv-host", "Verify TFQ5 FWHT-128 and 256-sum barrier reductions and 0-ULP parity");
    tfq5_barrier_step.dependOn(&tfq5_barrier_run.step);

    const mla_fixture = b.createModule(.{ .root_source_file = b.path("../../zig/mla_published_fixture.zig") });
    const mla_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/weights_mla_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }), .filters = if (b.option([]const u8, "test-filter", "Only tests containing this text")) |filter| &.{filter} else &.{"MLA"} });
    mla_tests.root_module.addImport("mla_published_fixture", mla_fixture);
    b.step("test-mla-host", "Check split-MLA assembly before device upload").dependOn(&b.addRunArtifact(mla_tests).step);

    const tests_mod = b.createModule(.{
        .root_source_file = b.path("src/host_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    tests_mod.addImport("mla_published_fixture", mla_fixture);
    tests_mod.addImport("unicode", unicode_mod);
    linkPlatformLibs(tests_mod, target.result.os.tag);
    const host_compile = b.addTest(.{ .root_module = tests_mod });
    const tests = b.addRunArtifact(host_compile);
    const shard_bounds = b.addTest(.{ .root_module = tests_mod, .filters = &.{ "TFPN shard bounds", "TFP5 shard bounds" } });
    bounds_step.dependOn(&b.addRunArtifact(shard_bounds).step);
    const test_step = b.step("test", "Run host tests without creating a Vulkan device");
    const vision_shape = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/vision_config_shape_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }), .filters = &.{"vision geometry:"} }));
    b.step("test-vision-shape-host", "Refuse unsafe Qwen vision divisors and position grids before loading weights").dependOn(&vision_shape.step);
    test_step.dependOn(&vision_shape.step);
    const sampler_topk = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/sampler_topk_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
    }) }));
    b.step("test-sampler-topk-host", "Compare bounded top-k with receiving-base probability bits and RNG state").dependOn(&sampler_topk.step);
    test_step.dependOn(&sampler_topk.step);
    const drafter_shape = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/drafter_quant_shape_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }), .filters = &.{"drafter shape:"} }));
    b.step("test-drafter-shape-host", "Reject incomplete drafter quantizer rows before allocating or reading").dependOn(&drafter_shape.step);
    test_step.dependOn(&drafter_shape.step);
    const sparse_shape = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/paged_kv_shape_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }), .filters = &.{"sparse KV shape:"} }));
    b.step("test-sparse-kv-shape-host", "Refuse invalid sparse KV geometry before allocation or Vulkan calls").dependOn(&sparse_shape.step);
    test_step.dependOn(&sparse_shape.step);
    const config_json_safety = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/config_json_safety_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }) }));
    b.step("test-config-json-safety-host", "Verify config.json head, GQA, MLA, float finiteness, and family geometry guards without a GPU").dependOn(&config_json_safety.step);
    test_step.dependOn(&config_json_safety.step);
    const speculate_safety = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/speculate_safety_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }), .filters = &.{"speculate safety:"} }));
    b.step("test-speculate-safety-host", "Verify speculative chain/tree slice bounds and lookahead clamping without a GPU").dependOn(&speculate_safety.step);
    test_step.dependOn(&speculate_safety.step);
    test_step.dependOn(&dynamic.step);
    const day0_mod = b.createModule(.{
        .root_source_file = b.path("src/day0_host_tests.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    });
    day0_mod.addImport("unicode", unicode_mod);
    linkPlatformLibs(day0_mod, b.graph.host.result.os.tag);
    const day0_run = b.addRunArtifact(b.addTest(.{ .root_module = day0_mod }));
    b.step("test-day0-host", "Verify Day-0 admission, pure-Zig SPIR-V synthesis, 0-ULP verifier, chip cache, and tuner without a GPU").dependOn(&day0_run.step);
    test_step.dependOn(&day0_run.step);
    test_step.dependOn(&sampler_safety_test.step);
    test_step.dependOn(&weights_moe_safety_run.step);
    test_step.dependOn(&server_http_test.step);
    test_step.dependOn(&tests.step);
    test_step.dependOn(vision_step);
    const round_mod = b.createModule(.{ .root_source_file = b.path("src/ergo_round_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(round_mod, target.result.os.tag);
    const round_compile = b.addTest(.{ .root_module = round_mod, .filters = &.{"Ergo round:"} });
    round_compile.step.dependOn(&host_compile.step);
    const round_run = b.addRunArtifact(round_compile);
    round_run.has_side_effects = true;
    b.step("test-ergo-roundings-host", "Ergo reference operation boundaries and shared shader preservation without a GPU").dependOn(&round_run.step);
    test_step.dependOn(&round_run.step);
    const phase_mod = b.createModule(.{ .root_source_file = b.path("src/ergo_rope64_test.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const phase_run = b.addRunArtifact(b.addTest(.{ .root_module = phase_mod }));
    phase_run.has_side_effects = true;
    b.step("test-ergo-rope64-host", "All native-window Ergo RoPE phases against FP64 trig, without a device").dependOn(&phase_run.step);
    const export_mod = b.createModule(.{ .root_source_file = b.path("src/ergo_spirv_export.zig"), .target = target, .optimize = optimize });
    const export_run = b.addRunArtifact(b.addTest(.{ .root_module = export_mod, .filters = &.{"export Ergo SPIR-V"} }));
    export_run.has_side_effects = true;
    b.step("export-ergo-shaders", "Write Ergo SPIR-V modules for offline validation").dependOn(&export_run.step);
    const gb10_mod = b.createModule(.{ .root_source_file = b.path("src/gb10_host_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(gb10_mod, target.result.os.tag);
    const gb10_compile = b.addTest(.{ .root_module = gb10_mod, .filters = &.{"GB10 control:"} });
    gb10_compile.step.dependOn(&host_compile.step);
    const gb10_run = b.addRunArtifact(gb10_compile);
    gb10_run.has_side_effects = true;
    b.step("test-gb10-host", "GB10 memory, scan and native BF16 controls without a GPU").dependOn(&gb10_run.step);
    test_step.dependOn(&gb10_run.step);
    {
        const gb10_export_mod = b.createModule(.{ .root_source_file = b.path("src/gb10_host_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
        linkPlatformLibs(gb10_export_mod, target.result.os.tag);
        const gb10_export_run = b.addRunArtifact(b.addTest(.{ .root_module = gb10_export_mod, .filters = &.{"GB10 export:"} }));
        gb10_export_run.has_side_effects = true;
        b.step("export-gb10-shaders", "Export actual Vulkan shaders for independent validation").dependOn(&gb10_export_run.step);
    }
    // Ergo and TFQ unit tests: their own roots, no Vulkan device either.
    const ergo_test_roots = [_][]const u8{ "src/tfq5.zig", "src/kernels_tfq5.zig", "src/kernels_ergo.zig", "src/ergo.zig" };
    var previous_compile = &round_compile.step;
    for (ergo_test_roots) |root| {
        const test_mod = b.createModule(.{
            .root_source_file = b.path(root),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        test_mod.addImport("mla_published_fixture", mla_fixture);
        linkPlatformLibs(test_mod, target.result.os.tag);
        const compiled = b.addTest(.{ .root_module = test_mod });
        compiled.step.dependOn(previous_compile);
        previous_compile = &compiled.step;
        test_step.dependOn(&b.addRunArtifact(compiled).step);
    }
    const gdn_mod = b.createModule(.{ .root_source_file = b.path("src/gdn_chunk_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    const gdn_run = b.addRunArtifact(b.addTest(.{ .root_module = gdn_mod }));
    b.step("test-gdn-chunk-host", "Chunked Gated DeltaNet scan: 0-ULP host parity, planted faults and shared SPIR-V arithmetic").dependOn(&gdn_run.step);
    const owner_mod = b.createModule(.{ .root_source_file = b.path("src/pipeline_owner_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    const owner_run = b.addRunArtifact(b.addTest(.{ .root_module = owner_mod }));
    b.step("test-pipeline-owner-host", "Single-owner pipeline cleanup and transfer fault-injection tests without a device").dependOn(&owner_run.step);
    const drafter_topk_mod = b.createModule(.{ .root_source_file = b.path("src/drafter_topk_spv_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    const drafter_topk_run = b.addRunArtifact(b.addTest(.{ .root_module = drafter_topk_mod }));
    b.step("test-drafter-topk-spv-host", "DFlash2 top-k16 SPIR-V subgroup reduction structural and exactness checks without a device").dependOn(&drafter_topk_run.step);
    const drafter_spv_mod = b.createModule(.{ .root_source_file = b.path("src/drafter_spv_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    const drafter_spv_run = b.addRunArtifact(b.addTest(.{ .root_module = drafter_spv_mod }));
    b.step("test-drafter-spv-host", "Drafter SPIR-V workgroup sum fast-path and exactness checks without a device").dependOn(&drafter_spv_run.step);
    const argmax_spv_mod = b.createModule(.{ .root_source_file = b.path("src/argmax_spv_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    linkPlatformLibs(argmax_spv_mod, b.graph.host.result.os.tag);
    const argmax_spv_run = b.addRunArtifact(b.addTest(.{ .root_module = argmax_spv_mod }));
    b.step("test-argmax-spv-host", "Argmax SPIR-V 1-barrier subgroup reduction structural and exactness checks without a device").dependOn(&argmax_spv_run.step);
    const regression_mod = b.createModule(.{ .root_source_file = b.path("src/inkling2_request_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(regression_mod, target.result.os.tag);
    const regression = b.addRunArtifact(b.addTest(.{ .root_module = regression_mod, .filters = &.{"Inkling memory:"} }));
    b.step("test-inkling2-effort-host", "Inkling request effort formatting and precedence without a Vulkan device").dependOn(&regression.step);
    const cache_mod = b.createModule(.{ .root_source_file = b.path("src/pack_cache_placement_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(cache_mod, target.result.os.tag);
    const cache_run = b.addRunArtifact(b.addTest(.{ .root_module = cache_mod, .filters = &.{"Inkling memory:"} }));
    b.step("test-pack-cache-placement-host", "Valid warm cache placement errors do not request a repack").dependOn(&cache_run.step);
    const memory_mod = b.createModule(.{ .root_source_file = b.path("src/inkling2_memory_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    linkPlatformLibs(memory_mod, target.result.os.tag);
    const memory_run = b.addRunArtifact(b.addTest(.{ .root_module = memory_mod, .filters = &.{"Inkling memory:"} }));
    b.step("test-inkling2-memory-host", "Inkling load budget, warm cache, KV transaction, OOM response and effort checks without a Vulkan device").dependOn(&memory_run.step);

    const audit_mod = b.createModule(.{
        .root_source_file = b.path("src/audit_safety_host_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    });
    audit_mod.addImport("unicode", unicode_mod);
    linkPlatformLibs(audit_mod, b.graph.host.result.os.tag);
    const audit_run = b.addRunArtifact(b.addTest(.{ .root_module = audit_mod, .filters = &.{"audit safety:"} }));
    b.step("test-audit-safety-host", "Verify vulkan_tf DMA lifetime, partial-init cleanup, bounds, and cache-flush guards without a GPU").dependOn(&audit_run.step);
    test_step.dependOn(&audit_run.step);

    const lbf11_dbg = b.createModule(.{
        .root_source_file = b.path("src/lbf11_shortlist_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    const lbf11_safe = b.createModule(.{
        .root_source_file = b.path("src/lbf11_shortlist_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    const lbf11_step = b.step("test-lbf11-shortlist-host", "Bit-exact LBF11 BF16 weight codec and Higham-certified ASCII_32K shortlist (Debug and ReleaseSafe)");
    lbf11_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lbf11_dbg })).step);
    lbf11_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lbf11_safe })).step);
}

fn linkPlatformLibs(mod: *std.Build.Module, os_tag: std.Target.Os.Tag) void {
    if (os_tag == .windows) {
        mod.linkSystemLibrary("ws2_32", .{});
        mod.linkSystemLibrary("kernel32", .{});
    } else if (os_tag == .linux) {
        mod.linkSystemLibrary("dl", .{});
    }
}

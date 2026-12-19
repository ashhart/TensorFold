const std = @import("std");

pub fn build(b: *std.Build) void {
    const host_safe = b.option(bool, "host-release-safe", "Run dynamic and cleanup host checks in ReleaseSafe") orelse false;
    const dynamic_mod = b.createModule(.{
        .root_source_file = b.path("src/batch_dynamic_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    });
    const dynamic = b.addRunArtifact(b.addTest(.{ .root_module = dynamic_mod }));
    b.step("test-dynamic-streams-host", "Dynamic scheduler and stream admission without a GPU").dependOn(&dynamic.step);
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const shaders_mod = b.createModule(.{
        .root_source_file = b.path("kernels/embed.zig"),
    });

    dynamic_mod.addImport("shaders", shaders_mod);

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    exe_mod.linkSystemLibrary("objc", .{});
    exe_mod.linkFramework("Metal", .{});
    exe_mod.linkFramework("Foundation", .{});
    exe_mod.linkFramework("ImageIO", .{});
    exe_mod.linkFramework("CoreGraphics", .{});
    exe_mod.linkFramework("CoreFoundation", .{});

    const exe = b.addExecutable(.{
        .name = "mlx_tf",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    lib_mod.linkSystemLibrary("objc", .{});
    lib_mod.linkFramework("Metal", .{});
    lib_mod.linkFramework("Foundation", .{});
    lib_mod.linkFramework("ImageIO", .{});
    lib_mod.linkFramework("CoreGraphics", .{});
    lib_mod.linkFramework("CoreFoundation", .{});

    const lib = b.addLibrary(.{
        .name = "mlxtf",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    b.installArtifact(lib);

    const vision_config = b.createModule(.{ .root_source_file = b.path("src/vision_config.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const vision_root = b.createModule(.{ .root_source_file = b.path("../../zig/engine_vision_config_host.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "vision_config", .module = vision_config }} });
    const vision_tests = b.addRunArtifact(b.addTest(.{ .root_module = vision_root }));
    const vision_guards = b.addRunArtifact(b.addTest(.{ .root_module = vision_config }));
    const vision_geom = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/vision_config_geometry_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }) }));
    const vision_step = b.step("test-vision-config-host", "Published and refused vision config geometry without a GPU");
    vision_step.dependOn(&vision_tests.step);
    vision_step.dependOn(&vision_guards.step);
    vision_step.dependOn(&vision_geom.step);
    const image_host_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/image.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) }));
    b.step("test-image-host", "Vision image resize, base64 decode, and patch packing bounds without Metal").dependOn(&image_host_run.step);
    vision_step.dependOn(&image_host_run.step);

    const bounds_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_bounds_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    });
    const bounds_test = b.addTest(.{ .root_module = bounds_mod, .filters = &.{"TFP5 header:"} });
    const bounds_step = b.step("test-tfq5-bounds-host", "Run TFQ header and shard bounds tests without a GPU");
    bounds_step.dependOn(&b.addRunArtifact(bounds_test).step);
    const tfpn_mod = b.createModule(.{ .root_source_file = b.path("src/tfq3.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const tfpn_test = b.addTest(.{ .root_module = tfpn_mod, .filters = &.{"tfpnShardSpans refuses"} });
    bounds_step.dependOn(&b.addRunArtifact(tfpn_test).step);
    const tfq8r_mod = b.createModule(.{ .root_source_file = b.path("src/tfq8r.zig"), .target = b.graph.host, .optimize = .Debug });
    const tfq8r_test = b.addRunArtifact(b.addTest(.{ .root_module = tfq8r_mod }));
    b.step("test-tfq8r", "TFQ8R codec container, bounds, scale policy and round trips without a GPU").dependOn(&tfq8r_test.step);

    const test_filter = b.option([]const u8, "test-filter", "Only tests containing this text");
    const mla_fixture = b.createModule(.{ .root_source_file = b.path("../../zig/mla_published_fixture.zig") });
    const mla_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/weights_mla_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }), .filters = if (test_filter) |filter| &.{filter} else &.{"MLA"} });
    mla_tests.root_module.addImport("mla_published_fixture", mla_fixture);
    b.step("test-mla-host", "Check split-MLA assembly before device upload").dependOn(&b.addRunArtifact(mla_tests).step);

    const config_parse_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/config_json_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = if (test_filter) |filter| &.{filter} else &.{} });
    const config_parse_step = b.step("test-config-parse-host", "Check config.json arch selection and model_type refusal without Metal");
    config_parse_step.dependOn(&b.addRunArtifact(config_parse_test).step);

    const request_shape_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/server_request_shape_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }), .filters = &.{} });
    const request_shape_step = b.step("test-request-shape-host", "Check HTTP request-shape refusals without Metal");
    request_shape_step.dependOn(&b.addRunArtifact(request_shape_test).step);

    const server_origin_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/server_origin.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) });
    b.step("test-server-origin-host", "Check the HTTP server's Host and Origin refusals and its CORS lines without Metal")
        .dependOn(&b.addRunArtifact(server_origin_test).step);

    const config_malformed_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/config_json_malformed_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = if (test_filter) |filter| &.{filter} else &.{} });
    const config_malformed_step = b.step("test-config-malformed-host", "Check config.json malformed-input handling without Metal");
    config_malformed_step.dependOn(&b.addRunArtifact(config_malformed_test).step);

    const prefill = b.step("test-prefill-exact-host", "Prefill defaults, workspace bounds and Metal-free macOS object emission");
    const prefill_test = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/prefill_host_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) }));
    prefill.dependOn(&prefill_test.step);
    const prefill_layout_safety = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/prefill_layout_safety_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = &.{"prefill layout:"} }));
    b.step("test-prefill-layout-safety-host", "Verify prefill MoE scratch group-sum ceiling and inferred shared-expert sizing without Metal").dependOn(&prefill_layout_safety.step);
    prefill.dependOn(&prefill_layout_safety.step);
    const prefill_object = b.addObject(.{ .name = "prefill_compile", .root_module = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    _ = prefill_object.getEmittedBin();
    prefill.dependOn(&prefill_object.step);

    const dynamic_cli = b.addObject(.{ .name = "dynamic-cli", .root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    _ = dynamic_cli.getEmittedBin();
    b.step("check-dynamic-macos", "Compile standalone CLI, server and C ABI without frameworks").dependOn(&dynamic_cli.step);
    b.top_level_steps.get("check-dynamic-macos").?.step.dependOn(&prefill_object.step);
    const exe_check = b.step("check-exe", "Compile the executable; emit a macOS object when building off macOS");
    exe_check.dependOn(if (b.graph.host.result.os.tag == .macos) &exe.step else &dynamic_cli.step);
    const lib_check = b.step("check-lib", "Compile the C library; emit a macOS object when building off macOS");
    lib_check.dependOn(if (b.graph.host.result.os.tag == .macos) &lib.step else &prefill_object.step);
    const prefill_gpu_source = b.path("src/prefill_exact_gpu.zig");
    const prefill_gpu_object = b.addObject(.{ .name = "prefill_gpu_compile", .root_module = b.createModule(.{
        .root_source_file = prefill_gpu_source,
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    _ = prefill_gpu_object.getEmittedBin();
    prefill.dependOn(&prefill_gpu_object.step);
    const prefill_gpu_module = b.createModule(.{
        .root_source_file = prefill_gpu_source,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    });
    prefill_gpu_module.linkSystemLibrary("objc", .{});
    prefill_gpu_module.linkFramework("Metal", .{});
    prefill_gpu_module.linkFramework("Foundation", .{});
    const prefill_gpu = b.addRunArtifact(b.addExecutable(.{ .name = "prefill_exact_gpu", .root_module = prefill_gpu_module }));
    if (b.option([]const u8, "prefill-model", "Local model directory for exact prefill GPU qualification")) |dir| prefill_gpu.addArg(dir);
    b.step("prefill-exact-gpu", "Compare full logit/token traces against default prefill on an M5 with local model weights").dependOn(&prefill_gpu.step);

    const test_step = b.step("test", "Run unit tests");
    const sampler_topk = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/sampler_topk_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
    }) }));
    b.step("test-sampler-topk-host", "Compare bounded top-k with receiving-base probability bits and RNG state").dependOn(&sampler_topk.step);
    test_step.dependOn(&sampler_topk.step);
    const completion_cleanup = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/server_completion_cleanup_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
    }) }));
    b.step("test-completion-cleanup-host", "Check chat text ownership at every allocation failure without Metal").dependOn(&completion_cleanup.step);
    test_step.dependOn(&completion_cleanup.step);
    const vision_cleanup = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/vision_buffer_cleanup_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
    }), .filters = &.{"vision cleanup:"} }));
    b.step("test-vision-cleanup-host", "Check vision upload and zero-buffer ownership under allocation failure").dependOn(&vision_cleanup.step);
    test_step.dependOn(&vision_cleanup.step);
    const vision_positions = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/vision_positions_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
    }), .filters = &.{"vision positions:"} }));
    b.step("test-vision-positions-host", "Check Qwen vision pos_embed and RoPE tables refuse checkpoint geometry they cannot hold").dependOn(&vision_positions.step);
    test_step.dependOn(&vision_positions.step);
    const codebook = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tfq3_convert.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = &.{ "TFQ codebook training", "TFQ convert bits:" } }));
    b.step("test-tfq3-codebook-host", "Check codebook training allocation ownership without Metal").dependOn(&codebook.step);
    test_step.dependOn(&codebook.step);
    test_step.dependOn(&prefill_layout_safety.step);
    test_step.dependOn(&dynamic.step);
    const drafter_bounds_step = b.step("test-drafter-bounds-host", "Check drafter bounds and backlog parity without Metal");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("src/drafter_bounds_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
        }) }));
        drafter_bounds_step.dependOn(&run.step);
    }
    test_step.dependOn(drafter_bounds_step);
    const backlog_step = b.step("test-drafter-backlog-host", "Batched drafter context backlog against the per-chunk loop, without Metal");
    backlog_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/drafter_backlog_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) })).step);
    test_step.dependOn(backlog_step);
    const drafter_samples_safety_step = b.step(
        "test-drafter-samples-safety-host",
        "Check drafter_backlog geometry bounds and model_samples tapRowBf16 null/OOB safety without Metal",
    );
    const drafter_samples_safety_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/drafter_samples_safety_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = &.{"drafter samples safety:"} }));
    drafter_samples_safety_step.dependOn(&drafter_samples_safety_run.step);
    test_step.dependOn(drafter_samples_safety_step);
    const staging_drafter_safety_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/staging_drafter_safety_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) }));
    const staging_drafter_safety_step = b.step(
        "test-staging-drafter-safety-host",
        "Check model_staging vis_buf ownership, Metal4 drain gates, and drafter dispatchQk bounds without Metal",
    );
    staging_drafter_safety_step.dependOn(&staging_drafter_safety_run.step);
    test_step.dependOn(staging_drafter_safety_step);
    test_step.dependOn(vision_step);
    test_step.dependOn(config_parse_step);
    test_step.dependOn(request_shape_step);
    const quant_geom_step = b.step("test-quant-geom-host", "Refuse mis-shaped quantized vision triples without a GPU");
    const quant_geom_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/quant_geom.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) }));
    quant_geom_step.dependOn(&quant_geom_run.step);
    test_step.dependOn(quant_geom_step);
    const pack_cache_safety_step = b.step("test-pack-cache-safety-host", "Verify .mlxtf pack cache QkDesc, buffer overlap, total_bytes, and save-layout bounds without Metal");
    const pack_cache_safety_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/pack_cache_safety_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }) }));
    pack_cache_safety_step.dependOn(&pack_cache_safety_run.step);
    test_step.dependOn(pack_cache_safety_step);
    test_step.dependOn(config_malformed_step);
    const ergo_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/ergo_ref_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    test_step.dependOn(&ergo_ref.step);
    b.step("test-ergo-ref-host", "Ergo's bf16 roundings in its reference math, without Metal").dependOn(&ergo_ref.step);

    const suffix_idx_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/suffix_index_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    test_step.dependOn(&suffix_idx_run.step);
    b.step("test-suffix-index-host", "Check O(1) epoch-stamped SuffixIndex reset and parity without Metal").dependOn(&suffix_idx_run.step);
    const tree_steps = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tree_steps_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    test_step.dependOn(&tree_steps.step);
    b.step("test-tree-steps-host", "Tree verify schedule bounds and base-exact schedules, without Metal").dependOn(&tree_steps.step);
    @import("build/verify_tree.zig").add(b, test_step, shaders_mod);

    const exact_accel = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/exact_accel_host_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    test_step.dependOn(&exact_accel.step);
    const exact_accel_step = b.step("test-exact-accel-host", "Encoder cache, Ergo RoPE, overlap exactness, no Metal");
    exact_accel_step.dependOn(&exact_accel.step);

    const sampler_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/sampler_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    test_step.dependOn(&sampler_host.step);
    b.step("test-sampler-host", "Check sampler penalty bit-exactness and O(|seen|) lookup without Metal").dependOn(&sampler_host.step);
    const p0_safety = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/p0_safety_host_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) }));
    test_step.dependOn(&p0_safety.step);
    const p0_step = b.step("test-p0-safety-host", "Tree bounds, TG slot exhaustion, drafter absorb chunking, and const-page exhaustion without Metal");
    p0_step.dependOn(&p0_safety.step);
    const reset_admission = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/reset_admission_host_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) }));
    test_step.dependOn(&reset_admission.step);
    p0_step.dependOn(&reset_admission.step);
    b.step("test-reset-admission-host", "Refused resets and unproven GPU completion block staging writes, without Metal").dependOn(&reset_admission.step);

    const st_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/safetensors.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) }));
    test_step.dependOn(&st_ref.step);
    const shard_admission = b.step("test-tfq5-shard-admission-host", "TFP5 per-rowblock metas are validated before R sizes their tables");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("src/tfq5_shard_admission_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
        }), .filters = &.{"TFP5 shard admission:"} }));
        shard_admission.dependOn(&run.step);
    }
    test_step.dependOn(shard_admission);
    b.step("test-safetensors-host", "Safetensors header and packed-embedding checks, without Metal").dependOn(&st_ref.step);
    const st_dtype = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/safetensors_dtype_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }), .filters = &.{"safetensors dtype:"} }));
    test_step.dependOn(&st_dtype.step);
    b.step("test-safetensors-dtype-host", "Every whole-byte safetensors dtype spans its bytes; shapes never overflow").dependOn(&st_dtype.step);

    const host_tok_bpe = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tokenizer_bpe_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const host_tok_bpe_run = b.addRunArtifact(host_tok_bpe);
    test_step.dependOn(&host_tok_bpe_run.step);
    b.step("test-tokenizer-bpe-host", "Check O(N log N) BPE merge parity and zero-alloc short chunks without Metal").dependOn(&host_tok_bpe_run.step);
    const pack_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/pack_validate.zig"),
        .link_libc = true,
        .target = b.graph.host,
        .optimize = .Debug,
    }), .filters = if (test_filter) |filter| &.{filter} else &.{} });
    const pack_validate_step = b.step("test-pack-validate-host", "Check byte-backed pack sources without Metal");
    pack_validate_step.dependOn(&b.addRunArtifact(pack_test).step);
    const pack_experts_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/pack_experts_test.zig"),
        .link_libc = true,
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = &.{"packQkExperts"} });
    pack_validate_step.dependOn(&b.addRunArtifact(pack_experts_test).step);
    const affine_spec_test = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/affine_spec_test.zig"),
        .link_libc = true,
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }), .filters = &.{"affineSpecOf"} });
    pack_validate_step.dependOn(&b.addRunArtifact(affine_spec_test).step);
    const loader_check = b.addObject(.{ .name = "weights-loader-check", .root_module = b.createModule(.{
        .root_source_file = b.path("src/weights_loader_check.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    b.step("check-weights-loader", "Compile the actual Metal loader without linking frameworks").dependOn(&loader_check.step);

    const model_check = b.addObject(.{ .name = "model-forward-check", .root_module = b.createModule(.{
        .root_source_file = b.path("src/model_compile_check.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    const model_check_step = b.step("check-model-macos", "Compile Metal 4 encoder, model forwards for macOS arm64");
    model_check_step.dependOn(&model_check.step);

    const affine_exact = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/affine_fast_exact_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    const affine_exact_run = b.addRunArtifact(affine_exact);
    test_step.dependOn(&affine_exact_run.step);
    b.step("test-affine-fast-host", "Check coalesced affine GEMV arithmetic without Metal").dependOn(&affine_exact_run.step);
    const tok_ws_chat = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tokenizer_ws_chat_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }), .filters = &.{"tokenizer ws/chat:"} }));
    test_step.dependOn(&tok_ws_chat.step);
    b.step("test-tokenizer-ws-chat-host", "Check WsRuns bounds, fast exit and legacy parity, and single-alloc chat formatting without Metal").dependOn(&tok_ws_chat.step);
    const pipes_ledger = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/model_pipelines_ledger_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    const pipes_ledger_run = b.addRunArtifact(pipes_ledger);
    test_step.dependOn(&pipes_ledger_run.step);
    b.step("test-pipelines-host", "Check pipeline compile cleanup without Metal").dependOn(&pipes_ledger_run.step);

    const host_config = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/ergo_config_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    const host_config_run = b.addRunArtifact(host_config);
    test_step.dependOn(&host_config_run.step);
    b.step("test-config-host", "Check model configuration without Metal").dependOn(&host_config_run.step);

    const host_tok = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tokenizer_ergo_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const host_tok_run = b.addRunArtifact(host_tok);
    test_step.dependOn(&host_tok_run.step);
    b.step("test-tokenizer-host", "Check mlx_tf tokenizer without Metal").dependOn(&host_tok_run.step);

    const host_tok_safety = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tokenizer_safety_test.zig"),
        .target = b.graph.host,
        .optimize = if (host_safe) .ReleaseSafe else .Debug,
        .link_libc = true,
    }) }));
    test_step.dependOn(&host_tok_safety.step);
    b.step("test-tokenizer-safety-host", "Check mlx_tf tokenizer bounds, sparse IDs, empty specials, and merge priority without Metal").dependOn(&host_tok_safety.step);

    const host_pcache = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/prefix_cache_state.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const host_pcache_run = b.addRunArtifact(host_pcache);
    test_step.dependOn(&host_pcache_run.step);
    b.step("test-prefix-cache-host", "Check HybridPrefixCache exact-hit, rollback, and eviction invariants without Metal").dependOn(&host_pcache_run.step);

    const host_drafter_chunk = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/drafter_chunk_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) });
    const host_drafter_chunk_run = b.addRunArtifact(host_drafter_chunk);
    test_step.dependOn(&host_drafter_chunk_run.step);
    b.step("test-drafter-chunk-host", "Check chunked >128 absorbContiguous bounds safety without Metal").dependOn(&host_drafter_chunk_run.step);

    const host_dual_rewind = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/dual_rewind_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    }) });
    const host_dual_rewind_run = b.addRunArtifact(host_dual_rewind);
    test_step.dependOn(&host_dual_rewind_run.step);
    b.step("test-dual-rewind-host", "Check dual_rewind layout, planning bounds, conv1d restore, and accuracy without Metal").dependOn(&host_dual_rewind_run.step);

    const test_tfq5_mod = b.createModule(.{
        .root_source_file = b.path("src/tfq5.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_tfq5_mod.addImport("mla_published_fixture", mla_fixture);
    test_tfq5_mod.linkSystemLibrary("objc", .{});
    test_tfq5_mod.linkFramework("Metal", .{});
    test_tfq5_mod.linkFramework("Foundation", .{});
    const test_tfq5 = b.addTest(.{ .root_module = test_tfq5_mod });
    test_step.dependOn(&b.addRunArtifact(test_tfq5).step);

    const test_ergo_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_ergo_mod.addImport("mla_published_fixture", mla_fixture);
    test_ergo_mod.linkSystemLibrary("objc", .{});
    test_ergo_mod.linkFramework("Metal", .{});
    test_ergo_mod.linkFramework("Foundation", .{});
    const test_ergo = b.addTest(.{ .root_module = test_ergo_mod });
    test_step.dependOn(&b.addRunArtifact(test_ergo).step);

    const test_nax_mod = b.createModule(.{
        .root_source_file = b.path("src/nax_fast_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_nax_mod.linkSystemLibrary("objc", .{});
    test_nax_mod.linkFramework("Metal", .{});
    test_nax_mod.linkFramework("Foundation", .{});
    const test_nax = b.addTest(.{ .root_module = test_nax_mod });
    test_step.dependOn(&b.addRunArtifact(test_nax).step);
    @import("build_turbo.zig").addSteps(b, target, optimize, shaders_mod, test_step);
}

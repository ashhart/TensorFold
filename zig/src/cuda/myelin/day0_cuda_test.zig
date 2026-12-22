//! Comprehensive host test suite for Day-0 CUDA: all 8 OpenKinds, all 9 architectures, 0-ULP gate, cache transfer.
const std = @import("std");
const abi = @import("../abi.zig");
const Driver = @import("../driver.zig").Driver;
const Function = @import("../module.zig").Function;
const nvrtc = @import("nvrtc.zig");
const ls = @import("launch_spec.zig");
const admit = @import("day0_cuda_admit.zig");
const cg = @import("day0_cuda_codegen.zig");
const ver = @import("day0_cuda_verify.zig");
const cache_mod = @import("day0_cuda_cache.zig");
const tuner_mod = @import("day0_cuda_tuner.zig");
const st = @import("day0_cuda_safetensors.zig");
const dk = @import("day0_cuda_kernels.zig");
const ver_seq = @import("day0_cuda_verify_seq.zig");
const dm = @import("day0_cuda_model.zig");
const ldr = @import("day0_cuda_model_load.zig");

test "day0 cuda: all 8 OpenKinds emit valid headerless clamped CUDA C++ across SM 80..121" {
    const a = std.testing.allocator;
    const sms = [_]u16{ 80, 86, 89, 110, 120, 121 };
    const keys = [_]cg.OpenKey{
        .{ .kind = .day0_qmv, .k = 2048, .n = 4096, .bits = 4, .group = 64 },
        .{ .kind = .day0_qmm, .k = 2048, .n = 4096, .bits = 8, .group = 64 },
        .{ .kind = .day0_gemv, .k = 2048, .n = 4096 },
        .{ .kind = .day0_gemm, .k = 2048, .n = 4096 },
        .{ .kind = .day0_add_norm, .k = 2048, .n = 1 },
        .{ .kind = .day0_attn, .k = 128, .n = 32 },
        .{ .kind = .day0_prefill, .k = 128, .n = 32 },
        .{ .kind = .day0_deltanet, .k = 128, .n = 128 },
    };
    for (keys, 0..) |key, ki| {
        const sm = sms[ki % sms.len];
        var sweep: [8]cg.CudaGenome = undefined;
        const cnt = cg.curatedSweep(key, sm, &sweep);
        try std.testing.expect(cnt >= 3);
        for (sweep[0..cnt]) |g| {
            const src = try cg.emitSource(a, key, g);
            defer a.free(src);
            try std.testing.expectEqual(@as(?[]const u8, null), ls.validateCudaSource(src, key.kind.entry()));
            try std.testing.expect(std.mem.indexOf(u8, src, "#include") == null);
            try std.testing.expect(std.mem.indexOf(u8, src, "/" ++ "*") == null);
            try std.testing.expect(std.mem.indexOf(u8, src, "clamp_f(") != null);
            try std.testing.expect(std.mem.indexOf(u8, src, "-15.0f, 15.0f") != null);
            const spec = cg.parseDay0LaunchSpec(src);
            try std.testing.expect(spec.base.has_block);
            try std.testing.expectEqual(@as(?[]const u8, null), ls.validateLaunchSpec(spec.base, 1024, 98304));
            try std.testing.expect(spec.cols_per_warp >= 1);
            try std.testing.expect(spec.tile_m >= 1 and spec.tile_n >= 1 and spec.tile_k >= 1);
        }
    }
    try std.testing.expect(std.mem.indexOf(u8, dk.all_core_source, "tanhf(clamp_f(") != null);
}

test "day0 cuda: admits all 9 target architectures and refuses unsupported configs fail-closed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: []const u8 = "";

    const configs = [_]struct { name: []const u8, json: []const u8 }{
        .{ .name = "olmo2", .json = "{\"model_type\":\"olmo2\",\"hidden_size\":4096,\"intermediate_size\":11008,\"num_hidden_layers\":32,\"num_attention_heads\":32,\"num_key_value_heads\":32,\"vocab_size\":100352,\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-6,\"rope_theta\":500000,\"hidden_act\":\"silu\",\"tie_word_embeddings\":false}" },
        .{ .name = "phi3", .json = "{\"model_type\":\"phi3\",\"hidden_size\":3072,\"intermediate_size\":8192,\"num_hidden_layers\":32,\"num_attention_heads\":32,\"num_key_value_heads\":32,\"vocab_size\":32064,\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-5,\"rope_theta\":10000,\"hidden_act\":\"silu\",\"rope_scaling\":{\"type\":\"longrope\",\"original_max_position_embeddings\":4096,\"short_factor\":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],\"long_factor\":[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2]}}" },
        .{ .name = "gemma3_text", .json = "{\"model_type\":\"gemma3\",\"text_config\":{\"model_type\":\"gemma3_text\",\"hidden_size\":2560,\"intermediate_size\":10240,\"num_hidden_layers\":34,\"num_attention_heads\":8,\"num_key_value_heads\":4,\"head_dim\":256,\"vocab_size\":262208,\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,\"rope_local_base_freq\":10000,\"hidden_activation\":\"gelu_pytorch_tanh\",\"sliding_window\":1024,\"sliding_window_pattern\":6,\"query_pre_attn_scalar\":256,\"attn_logit_softcapping\":50.0,\"final_logit_softcapping\":30.0}}" },
        .{ .name = "smollm3", .json = "{\"model_type\":\"smollm3\",\"hidden_size\":2048,\"intermediate_size\":11008,\"num_hidden_layers\":36,\"num_attention_heads\":16,\"num_key_value_heads\":4,\"vocab_size\":128256,\"max_position_embeddings\":65536,\"rms_norm_eps\":1e-6,\"rope_theta\":5000000,\"hidden_act\":\"silu\",\"no_rope_layer_interval\":4}" },
        .{ .name = "granite", .json = "{\"model_type\":\"granite\",\"hidden_size\":4096,\"intermediate_size\":12800,\"num_hidden_layers\":40,\"num_attention_heads\":32,\"num_key_value_heads\":8,\"vocab_size\":49155,\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-5,\"rope_theta\":10000000,\"hidden_act\":\"silu\",\"embedding_multiplier\":12.0,\"residual_multiplier\":0.22,\"attention_multiplier\":0.0078125,\"logits_scaling\":16.0}" },
        .{ .name = "llama", .json = "{\"model_type\":\"llama\",\"hidden_size\":4096,\"intermediate_size\":14336,\"num_hidden_layers\":32,\"num_attention_heads\":32,\"num_key_value_heads\":8,\"vocab_size\":128256,\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-5,\"rope_theta\":500000,\"hidden_act\":\"silu\",\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":1.0,\"high_freq_factor\":4.0,\"original_max_position_embeddings\":8192}}" },
        .{ .name = "qwen3_5", .json = "{\"model_type\":\"qwen3_5\",\"hidden_size\":2048,\"intermediate_size\":6144,\"num_hidden_layers\":4,\"num_attention_heads\":16,\"num_key_value_heads\":4,\"head_dim\":128,\"vocab_size\":151936,\"max_position_embeddings\":32768,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,\"hidden_act\":\"silu\",\"attn_output_gate\":true,\"layer_types\":[\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"],\"linear_conv_kernel_dim\":4,\"linear_num_key_heads\":16,\"linear_num_value_heads\":32,\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,\"quantization\":{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"}}" },
        .{ .name = "mixtral", .json = "{\"model_type\":\"mixtral\",\"hidden_size\":4096,\"intermediate_size\":14336,\"num_hidden_layers\":32,\"num_attention_heads\":32,\"num_key_value_heads\":8,\"vocab_size\":32000,\"max_position_embeddings\":32768,\"rms_norm_eps\":1e-5,\"rope_theta\":1000000,\"hidden_act\":\"silu\",\"num_local_experts\":8,\"num_experts_per_tok\":2,\"norm_topk_prob\":true}" },
        .{ .name = "muse_glimmer", .json = "{\"model_type\":\"muse_glimmer\",\"hidden_size\":3072,\"intermediate_size\":1536,\"moe_intermediate_size\":1536,\"num_hidden_layers\":24,\"num_attention_heads\":24,\"num_key_value_heads\":4,\"head_dim\":128,\"vocab_size\":131072,\"max_position_embeddings\":65536,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,\"hidden_act\":\"silu\",\"qk_scale_factor\":1.4142135,\"output_multiplier\":0.5,\"num_experts\":64,\"num_experts_per_tok\":6,\"shared_expert_intermediate_size\":1536,\"scoring_func\":\"sigmoid\"}" },
        .{ .name = "deepseek_v42", .json = "{\"model_type\":\"deepseek_v42\",\"hidden_size\":2048,\"intermediate_size\":4096,\"num_hidden_layers\":4,\"num_attention_heads\":16,\"num_key_value_heads\":4,\"head_dim\":128,\"vocab_size\":65536,\"max_position_embeddings\":32768,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,\"hidden_act\":\"silu\",\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}}" },
        .{ .name = "unseen_mxfp4", .json = "{\"model_type\":\"unseen_mxfp4\",\"hidden_size\":2048,\"intermediate_size\":4096,\"num_hidden_layers\":4,\"num_attention_heads\":16,\"num_key_value_heads\":4,\"head_dim\":128,\"vocab_size\":65536,\"max_position_embeddings\":32768,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,\"hidden_act\":\"silu\",\"quantization_config\":{\"quant_method\":\"mxfp4\",\"bits\":4,\"group_size\":32}}" },
        .{ .name = "unseen_exl3", .json = "{\"model_type\":\"unseen_exl3\",\"hidden_size\":2048,\"intermediate_size\":4096,\"num_hidden_layers\":4,\"num_attention_heads\":16,\"num_key_value_heads\":4,\"head_dim\":128,\"vocab_size\":65536,\"max_position_embeddings\":32768,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,\"hidden_act\":\"silu\",\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":4.5}}" },
        .{ .name = "unseen_fitq", .json = "{\"model_type\":\"unseen_fitq\",\"hidden_size\":2048,\"intermediate_size\":4096,\"num_hidden_layers\":4,\"num_attention_heads\":16,\"num_key_value_heads\":4,\"head_dim\":128,\"vocab_size\":65536,\"max_position_embeddings\":32768,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,\"hidden_act\":\"silu\",\"quantization_config\":{\"quant_method\":\"fitq\",\"code\":\"t4\"}}" },
    };

    for (configs) |tc| {
        why = "";
        const c_opt = try admit.config(a, tc.json, &why);
        if (c_opt == null) {
            std.debug.print("failed to admit {s}: {s}\n", .{ tc.name, why });
            return error.UnexpectedRefusal;
        }
        const c = c_opt.?;
        try std.testing.expectEqualStrings(tc.name, c.model_type);
        if (std.mem.eql(u8, tc.name, "muse_glimmer")) {
            try std.testing.expectApproxEqAbs(@as(f32, 1.4142135), c.qk_scale_factor, 1e-4);
            try std.testing.expectApproxEqAbs(@as(f32, 0.5), c.output_multiplier, 1e-4);
            try std.testing.expectEqual(@as(?[]const u8, null), try admit.tensor(a, c, "model.layers.0.self_attn.gate_proj.weight", .bf16, &.{ 3072, 3072 }));
            try std.testing.expectEqual(@as(?[]const u8, null), try admit.tensor(a, c, "model.layers.0.self_attn.gate_proj.weight", .bf16, &.{ 24, 3072 }));
        }
        if (std.mem.eql(u8, tc.name, "smollm3")) {
            try std.testing.expect(!c.isNoRope(0));
            try std.testing.expect(c.isNoRope(3));
        }
        if (std.mem.eql(u8, tc.name, "gemma3_text")) {
            try std.testing.expect(c.norm_add_one);
            try std.testing.expectEqual(admit.Act.gelu_tanh, c.act);
            try std.testing.expectEqual(admit.LayerKind.sliding_attention, c.layerKind(0));
            try std.testing.expectEqual(admit.LayerKind.full_attention, c.layerKind(5));
        }
    }

    // Fail-closed checks on unsupported configs and tensors
    try std.testing.expect((try admit.config(a, "{\"model_type\":\"deepseek_v3\",\"kv_lora_rank\":512}", &why)) == null);
    try std.testing.expect((try admit.config(a, "{\"model_type\":\"mpt\",\"alibi\":true}", &why)) == null);
    const base_c = (try admit.config(a, configs[5].json, &why)).?;
    try std.testing.expect((try admit.tensor(a, base_c, "model.layers.0.self_attn.q_proj.weight", .other, &.{ 4096, 4096 })) != null);
    try std.testing.expect((try admit.tensor(a, base_c, "model.layers.0.unknown_op.weight", .bf16, &.{ 4096, 4096 })) != null);
}

test "day0 cuda: 0-ULP verifier rejects 1-ULP planted fault and enforces 4 MiB verification weight cap" {
    var ref_bf16: [128]u16 = undefined;
    ver.fillDetBf16(&ref_bf16, 0x1234, 1.0);
    var cand_bf16 = ref_bf16;

    const ok = ver.verifyOutputsExact(std.mem.sliceAsBytes(&ref_bf16), std.mem.sliceAsBytes(&cand_bf16));
    try std.testing.expect(ok.passed_exact);
    try std.testing.expectEqual(@as(u16, 0), ok.max_ulp);

    // Plant a single 1-ULP fault at element 42 -> MUST fail closed!
    cand_bf16[42] +%= 1;
    const bad = ver.verifyOutputsExact(std.mem.sliceAsBytes(&ref_bf16), std.mem.sliceAsBytes(&cand_bf16));
    try std.testing.expect(!bad.passed_exact);
    try std.testing.expectEqual(@as(u16, 1), bad.max_ulp);
    try std.testing.expectEqual(@as(usize, 42), bad.first_bad_idx);

    // Bounded <= 4 MiB verification weight budget check for huge projections
    const big_gemv: cg.OpenKey = .{ .kind = .day0_gemv, .k = 8192, .n = 131072 };
    const cap_n = ver.capNByBudget(big_gemv);
    try std.testing.expect(@as(usize, cap_n) * big_gemv.k * 2 <= ver.max_verify_weight_bytes);
    const big_qmv: cg.OpenKey = .{ .kind = .day0_qmv, .k = 8192, .n = 131072, .bits = 4, .group = 64 };
    const cap_qn = ver.capNByBudget(big_qmv);
    const qrow_bytes: usize = (big_qmv.k * 4) / 8 + 4 * (big_qmv.k / 64);
    try std.testing.expect(@as(usize, cap_qn) * qrow_bytes <= ver.max_verify_weight_bytes);
}

test "day0 cuda: hardware-keyed atomic persistent cache, monotonic upsert, and cross-model nearest-shape transfer" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    try std.testing.expectEqual(@as(?[]u8, null), try cache_mod.defaultCachePath(a, null, 121, "NVIDIA GB10", "/models/a"));
    const path = (try cache_mod.defaultCachePath(a, dir, 121, "NVIDIA GB10", "/models/a")).?;
    const path_b = (try cache_mod.defaultCachePath(a, dir, 121, "NVIDIA GB10", "/models/b")).?;
    defer a.free(path_b);
    const hash_a = cache_mod.modelIdentityHash("/models/a");
    const want_suffix = try std.fmt.allocPrint(a, "day0-cuda-sm121-nvidia-gb10-{s}.myelin", .{hash_a});
    defer a.free(want_suffix);
    try std.testing.expect(std.mem.endsWith(u8, path, want_suffix));
    try std.testing.expect(!std.mem.eql(u8, path, path_b));

    var c1: cache_mod.ScheduleCache = .{ .path = path };
    defer c1.deinit(a);
    const g_fast: cg.CudaGenome = .{ .block_x = 256, .warps = 8, .cols_per_warp = 4, .unroll = 2, .vec_width = 4, .tile_m = 1, .tile_n = 4, .tile_k = 16, .smem_stages = 1, .sm_arch = 121 };
    const g_slow: cg.CudaGenome = .{ .block_x = 128, .warps = 4, .cols_per_warp = 2, .unroll = 1, .vec_width = 4, .tile_m = 1, .tile_n = 2, .tile_k = 16, .smem_stages = 0, .sm_arch = 121 };

    try std.testing.expect(c1.upsert(.{ .kind = .day0_qmv, .k = 2048, .n = 4096, .bits = 4, .group = 64, .genome = g_fast, .base_us = 100.0, .best_us = 70.0, .gain_pct = 30.0, .bit_exact = true }));
    // Slower regression must NOT overwrite existing faster winner
    try std.testing.expect(!c1.upsert(.{ .kind = .day0_qmv, .k = 2048, .n = 4096, .bits = 4, .group = 64, .genome = g_slow, .base_us = 100.0, .best_us = 85.0, .gain_pct = 15.0, .bit_exact = true }));
    // Non-exact entry must NEVER be cached
    try std.testing.expect(!c1.upsert(.{ .kind = .day0_qmv, .k = 2048, .n = 4096, .bits = 4, .group = 64, .genome = g_slow, .base_us = 100.0, .best_us = 10.0, .gain_pct = 90.0, .bit_exact = false }));
    // Add a distant shape donor too
    try std.testing.expect(c1.upsert(.{ .kind = .day0_qmv, .k = 8192, .n = 32768, .bits = 4, .group = 64, .genome = g_slow, .base_us = 400.0, .best_us = 300.0, .gain_pct = 25.0, .bit_exact = true }));
    try std.testing.expect(c1.saveAtomic(a, io));

    // Reload from disk in a fresh cache instance
    var c2: cache_mod.ScheduleCache = .{};
    defer c2.deinit(a);
    c2.load(a, io, path);
    try std.testing.expectEqual(@as(usize, 2), c2.count);
    const exact = c2.findExact(.{ .kind = .day0_qmv, .k = 2048, .n = 4096, .bits = 4, .group = 64 }).?;
    try std.testing.expect(exact.genome.eql(g_fast));

    // Cross-model nearest-shape transfer for a new unseen model shape (k=2560, n=5120) picks (2048, 4096) first!
    var donors: [3]cg.CudaGenome = undefined;
    const nd = c2.findNearestTransfers(.{ .kind = .day0_qmv, .k = 2560, .n = 5120, .bits = 4, .group = 64 }, &donors);
    try std.testing.expectEqual(@as(usize, 2), nd);
    try std.testing.expect(donors[0].eql(g_fast));
    try std.testing.expect(donors[1].eql(g_slow));

    // Symlink safety: saveAtomic must replace a symlink atomically without writing through it.
    const victim = try std.fs.path.join(a, &.{ dir, "cuda-victim.txt" });
    defer a.free(victim);
    try tmp.dir.writeFile(io, .{ .sub_path = "cuda-victim.txt", .data = "UNTOUCHED" });
    try tmp.dir.symLink(io, victim, "cuda-sym.myelin", .{});
    var c3: cache_mod.ScheduleCache = .{ .path = try std.fs.path.join(a, &.{ dir, "cuda-sym.myelin" }) };
    defer c3.deinit(a);
    try std.testing.expect(c3.upsert(.{ .kind = .day0_qmv, .k = 2048, .n = 4096, .bits = 4, .group = 64, .genome = g_fast, .base_us = 100.0, .best_us = 70.0, .gain_pct = 30.0, .bit_exact = true }));
    try std.testing.expect(c3.saveAtomic(a, io));
    const got = try tmp.dir.readFileAlloc(io, "cuda-victim.txt", a, .limited(64));
    defer a.free(got);
    try std.testing.expectEqualStrings("UNTOUCHED", got);
}

test "day0 cuda: tuner priority order (cache -> transfer -> sweep -> mutate), idle gating, and status JSON" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var tuner = try tuner_mod.Day0CudaTuner.init(a, io, 120, "NVIDIA GeForce RTX 5090", "muse_glimmer", "/models/muse", 98304, dir, true);
    defer tuner.deinit();

    const g_donor: cg.CudaGenome = .{ .block_x = 256, .warps = 8, .cols_per_warp = 4, .unroll = 2, .vec_width = 4, .tile_m = 1, .tile_n = 4, .tile_k = 16, .smem_stages = 1, .sm_arch = 120 };
    _ = tuner.cache.upsert(.{ .kind = .day0_gemv, .k = 3072, .n = 3072, .genome = g_donor, .base_us = 50.0, .best_us = 35.0, .gain_pct = 30.0, .bit_exact = true });

    var drv: Driver = .{ .lib = undefined, .api = undefined };
    const base_f: Function = .{ .d = &drv, .handle = @ptrFromInt(1) };
    const slot = tuner.registerTarget(.{ .kind = .day0_gemv, .k = 3072, .n = 6144 }, base_f).?;
    try std.testing.expectEqual(@as(usize, 0), slot);

    // Idle gating: must NOT step while actively serving (< 250ms idle)
    tuner.noteInfer(1_000_000_000);
    try std.testing.expect(!tuner.shouldStep(1_100_000_000));
    try std.testing.expect(tuner.shouldStep(1_300_000_000));

    // Nearest-shape donor comes first as cross-model transfer!
    const sug1 = tuner.suggestNextCandidate(slot).?;
    try std.testing.expectEqual(tuner_mod.CandidateOrigin.transfer, sug1.origin);
    try std.testing.expect(sug1.genome.eql(g_donor));

    const status = try tuner.renderStatusJson(a);
    defer a.free(status);
    try std.testing.expect(std.mem.indexOf(u8, status, "\"backend\":\"cuda\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, status, "\"arch\":\"muse_glimmer\"") != null);

    const pckg = try tuner.renderPckgJson(a, slot);
    defer a.free(pckg);
    try std.testing.expect(std.mem.indexOf(u8, pckg, "\"schema\":\"myelin.pckg.v1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, pckg, "\"backend\":\"cuda\"") != null);
}

test "day0 cuda: NVRTC compileGenome enforces IEEE flags and rejects fast-math on mock NVRTC" {
    const Mock = struct {
        var opts_count: usize = 0;
        var opts_storage: [8][64]u8 = undefined;
        var opts_lens: [8]usize = @splat(0);
        fn verFn(ma: *c_int, mi: *c_int) callconv(.c) nvrtc.Result {
            ma.* = 13;
            mi.* = 0;
            return nvrtc.success;
        }
        fn create(p: *nvrtc.Program, _: [*:0]const u8, _: ?[*:0]const u8, _: c_int, _: ?[*]const [*:0]const u8, _: ?[*]const [*:0]const u8) callconv(.c) nvrtc.Result {
            p.* = @ptrFromInt(0x10);
            return nvrtc.success;
        }
        fn destroy(_: *nvrtc.Program) callconv(.c) nvrtc.Result {
            return nvrtc.success;
        }
        fn compile(_: nvrtc.Program, n: c_int, opts: ?[*]const [*:0]const u8) callconv(.c) nvrtc.Result {
            opts_count = @min(@as(usize, @intCast(n)), opts_storage.len);
            for (0..opts_count) |i| {
                const s = std.mem.span(opts.?[i]);
                const len = @min(s.len, opts_storage[i].len);
                @memcpy(opts_storage[i][0..len], s[0..len]);
                opts_lens[i] = len;
            }
            return nvrtc.success;
        }
        fn logSz(_: nvrtc.Program, sz: *usize) callconv(.c) nvrtc.Result {
            sz.* = 1;
            return nvrtc.success;
        }
        fn logGet(_: nvrtc.Program, dst: [*]u8) callconv(.c) nvrtc.Result {
            dst[0] = 0;
            return nvrtc.success;
        }
        fn ptxSz(_: nvrtc.Program, sz: *usize) callconv(.c) nvrtc.Result {
            sz.* = 8;
            return nvrtc.success;
        }
        fn ptxGet(_: nvrtc.Program, dst: [*]u8) callconv(.c) nvrtc.Result {
            @memcpy(dst[0..8], ".ver 8\n\x00");
            return nvrtc.success;
        }
        fn loadEx(m: *abi.Module, _: ?*const anyopaque, _: c_uint, _: ?[*]c_int, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            m.* = @ptrFromInt(0x20);
            return abi.success;
        }
        fn getFn(f: *abi.Function, _: abi.Module, _: [*:0]const u8) callconv(.c) abi.Result {
            f.* = @ptrFromInt(0x30);
            return abi.success;
        }
        fn fnAttr(v: *c_int, _: abi.FunctionAttribute, _: abi.Function) callconv(.c) abi.Result {
            v.* = 1024;
            return abi.success;
        }
        fn setAttr(_: abi.Function, _: abi.FunctionAttribute, _: c_int) callconv(.c) abi.Result {
            return abi.success;
        }
        fn unload(_: abi.Module) callconv(.c) abi.Result {
            return abi.success;
        }
    };
    const nv: nvrtc.Nvrtc = .{ .lib = undefined, .api = .{ .nvrtcVersion = Mock.verFn, .nvrtcCreateProgram = Mock.create, .nvrtcDestroyProgram = Mock.destroy, .nvrtcCompileProgram = Mock.compile, .nvrtcGetProgramLogSize = Mock.logSz, .nvrtcGetProgramLog = Mock.logGet, .nvrtcGetPTXSize = Mock.ptxSz, .nvrtcGetPTX = Mock.ptxGet } };
    var drv: Driver = .{ .lib = undefined, .api = undefined };
    drv.api.cuModuleLoadDataEx = Mock.loadEx;
    drv.api.cuModuleGetFunction = Mock.getFn;
    drv.api.cuFuncGetAttribute = Mock.fnAttr;
    drv.api.cuFuncSetAttribute = Mock.setAttr;
    drv.api.cuModuleUnload = Mock.unload;

    var err_buf: [256]u8 = undefined;
    var err_len: usize = 0;
    const key: cg.OpenKey = .{ .kind = .day0_gemm, .k = 1024, .n = 2048 };
    var cand = try cg.compileGenome(std.testing.allocator, &drv, &nv, key, .{ .warps = 4, .tile_m = 32, .tile_n = 32, .tile_k = 16, .smem_stages = 2, .sm_arch = 121 }, 98304, &err_buf, &err_len);
    defer cand.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("--gpu-architecture=compute_121", Mock.opts_storage[0][0..Mock.opts_lens[0]]);
    for (0..Mock.opts_count) |i| {
        try std.testing.expect(std.mem.indexOf(u8, Mock.opts_storage[i][0..Mock.opts_lens[i]], "fast_math") == null);
    }

    // RoPE table sanity across yarn + longrope
    var rt = try st.computeRopeTable(std.testing.allocator, 128, 1000000.0, .{ .kind = .yarn, .factor = 4.0 }, 32768, false);
    defer rt.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 64), rt.inv_freq.len);
    try std.testing.expect(rt.mscale > 1.0);
}

test "day0 cuda: tuner table overflow returns null and never aliases slot 0" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tuner = try tuner_mod.Day0CudaTuner.init(a, io, 120, "GPU \"A\"\\B\nC", "arch\"x", "/models/x", 98304, null, false);
    defer tuner.deinit();

    var drv: Driver = .{ .lib = undefined, .api = undefined };
    const slot0_f: Function = .{ .d = &drv, .handle = @ptrFromInt(0x100) };
    for (0..tuner_mod.max_targets) |i| {
        const f: Function = .{ .d = &drv, .handle = @ptrFromInt(0x100 + i) };
        const s = tuner.registerTarget(.{ .kind = .day0_gemv, .k = 1024, .n = @intCast(64 + i * 64) }, f);
        try std.testing.expectEqual(@as(?usize, i), s);
    }
    const overflow_f: Function = .{ .d = &drv, .handle = @ptrFromInt(0x9999) };
    const overflow_key: cg.OpenKey = .{ .kind = .day0_attn, .k = 128, .n = 32 };
    try std.testing.expectEqual(@as(?usize, null), tuner.registerTarget(overflow_key, overflow_f));
    const choice = tuner.resolveDispatch(overflow_key, overflow_f);
    try std.testing.expect(choice.func.handle == overflow_f.handle);
    try std.testing.expect(choice.func.handle != slot0_f.handle);

    const status = try tuner.renderStatusJson(a);
    defer a.free(status);
    try std.testing.expect(std.mem.indexOf(u8, status, "\"chip\":\"GPU \\\"A\\\"\\\\B\\nC\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, status, "\"arch\":\"arch\\\"x\"") != null);
}

test "day0 cuda: Mixtral, plural shared_experts, q/k_layernorm, and gated qkv_proj parity" {
    const a = std.testing.allocator;
    var mixtral_shards: st.ShardSet = .{ .gpa = a };
    defer mixtral_shards.deinit();
    try mixtral_shards.tensors.append(a, .{ .name = try a.dupe(u8, "model.layers.0.block_sparse_moe.gate.weight"), .file_idx = 0, .dtype = .bf16, .rank = 2, .shape = .{ 8, 4096, 1, 1 }, .offset = 0, .nbytes = 0 });
    try mixtral_shards.tensors.append(a, .{ .name = try a.dupe(u8, "model.layers.0.mlp.shared_experts.gate_proj.weight"), .file_idx = 0, .dtype = .bf16, .rank = 2, .shape = .{ 2048, 4096, 1, 1 }, .offset = 0, .nbytes = 0 });
    try mixtral_shards.tensors.append(a, .{ .name = try a.dupe(u8, "model.layers.0.self_attn.q_layernorm.weight"), .file_idx = 0, .dtype = .bf16, .rank = 1, .shape = .{ 128, 1, 1, 1 }, .offset = 0, .nbytes = 0 });
    try mixtral_shards.tensors.append(a, .{ .name = try a.dupe(u8, "model.layers.0.self_attn.k_layernorm.weight"), .file_idx = 0, .dtype = .bf16, .rank = 1, .shape = .{ 128, 1, 1, 1 }, .offset = 0, .nbytes = 0 });
    try mixtral_shards.tensors.append(a, .{ .name = try a.dupe(u8, "model.layers.0.self_attn.qkv_proj.weight"), .file_idx = 0, .dtype = .bf16, .rank = 2, .shape = .{ 10240, 4096, 1, 1 }, .offset = 0, .nbytes = 0 });
    try mixtral_shards.tensors.append(a, .{ .name = try a.dupe(u8, "model.norm.bias"), .file_idx = 0, .dtype = .bf16, .rank = 1, .shape = .{ 4096, 1, 1, 1 }, .offset = 0, .nbytes = 0 });

    const nm = ldr.resolveMoeNaming(&mixtral_shards, 0);
    try std.testing.expectEqualStrings("block_sparse_moe.gate", nm.router_prefix);
    try std.testing.expectEqualStrings("block_sparse_moe.experts", nm.experts_prefix);
    try std.testing.expectEqualStrings("w1", nm.gate_name);
    try std.testing.expectEqualStrings("w3", nm.up_name);
    try std.testing.expectEqualStrings("w2", nm.down_name);
    try std.testing.expectEqualStrings("mlp.shared_experts", nm.shared_prefix.?);
    try std.testing.expect(ldr.findAttnNormWeight(&mixtral_shards, 0, true) != null);
    try std.testing.expect(ldr.findAttnNormWeight(&mixtral_shards, 0, false) != null);

    var cfg: admit.Config = .{ .model_type = "mixtral", .vocab = 32000, .hidden = 4096, .layers = 1, .heads = 32, .kv_heads = 8, .head_dim = 128, .intermediate = 14336, .max_pos = 32768, .eps = 1e-5, .rope_theta = 1000000.0 };
    dm.Day0CudaModel.refineConfigFromTensors(&cfg, mixtral_shards.tensors.items);
    try std.testing.expect(cfg.attn_output_gate);
    try std.testing.expect(cfg.is_layernorm);
}

test "day0 cuda: safeKvHeads guarantees in-bounds GQA division and LongRoPE short/long mscale" {
    for ([_]u32{ 1, 2, 3, 4, 6, 8, 12, 14, 18, 22, 30, 32, 64 }) |heads| {
        const kv = ver_seq.safeKvHeads(heads);
        try std.testing.expect(kv >= 1 and kv <= heads);
        try std.testing.expectEqual(@as(u32, 0), heads % kv);
        const last_kh = (heads - 1) / (heads / kv);
        try std.testing.expect(last_kh < kv);
    }

    const sf = [_]f32{ 1.0, 1.5, 2.0, 2.5 };
    const lf = [_]f32{ 4.0, 6.0, 8.0, 10.0 };
    const rope: admit.Rope = .{ .kind = .longrope, .orig_max_pos = 4096.0, .short_factor = &sf, .long_factor = &lf };
    var short_t = try st.computeRopeTable(std.testing.allocator, 8, 10000.0, rope, 4096, false);
    defer short_t.deinit(std.testing.allocator);
    var long_t = try st.computeRopeTable(std.testing.allocator, 8, 10000.0, rope, 131072, false);
    defer long_t.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(f32, 1.0), short_t.mscale);
    try std.testing.expect(long_t.mscale > 1.0);
    try std.testing.expect(short_t.inv_freq[0] > long_t.inv_freq[0]);
}

test "day0 cuda admit: hostile >u32 quant and MoE shared_width values fail closed without panic" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const base =
        \\"model_type":"deepseek_v42","hidden_size":2048,"intermediate_size":4096,
        \\"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":4,
        \\"head_dim":128,"vocab_size":32000,"max_position_embeddings":4096,
        \\"rms_norm_eps":1e-6,"rope_theta":1000000.0,"hidden_act":"silu"
    ;
    const cases = [_][]const u8{
        "\"quantization_config\":{\"quant_method\":\"nvfp4\",\"bits\":5000000000,\"group_size\":16}",
        "\"quantization_config\":{\"quant_method\":\"mxfp4\",\"bits\":4,\"group_size\":5000000000}",
        "\"num_experts\":8,\"num_experts_per_tok\":2,\"shared_expert_intermediate_size\":5000000000",
        "\"num_experts\":8,\"num_experts_per_tok\":2,\"moe_intermediate_size\":1048576,\"n_shared_experts\":10000",
    };
    for (cases) |frag| {
        const raw = try std.fmt.allocPrint(a, "{{{s},{s}}}", .{ base, frag });
        var why: []const u8 = "";
        try std.testing.expect((try admit.config(a, raw, &why)) == null);
        try std.testing.expect(why.len > 0);
    }
}

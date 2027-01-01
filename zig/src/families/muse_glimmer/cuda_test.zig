//! Host unit tests for Muse-Glimmer-1.5-30B CUDA config, manifest admission, KV/VRAM layout, and launches.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kernels = @import("cuda_kernels.zig");
const Config = cfg_mod.Config;
const Dtype = cfg_mod.Dtype;
const t = std.testing;

fn buildFull30bJson(gpa: std.mem.Allocator, dtype_str: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa,
        \\{{"architectures":["MuseGlimmerForConditionalGeneration"],"dtype":"{s}","image_token_id":200092,
        \\"model_type":"muse_glimmer","quantization_config":null,"video_token_id":200091,
        \\"vision_config":{{"hidden_size":1536}},
        \\"text_config":{{"attention_bias":false,"bos_token_id":200000,"eos_token_id":200001,
        \\"final_logit_softcapping":20.0,"head_dim":128,"hidden_activation":"silu","hidden_size":6656,
        \\"intermediate_size":19968,"max_position_embeddings":1048576,"model_type":"muse_glimmer_text",
        \\"num_attention_heads":32,"num_hidden_layers":52,"num_key_value_heads":2,
        \\"output_multiplier":0.19611613513818404,"pad_token_id":200018,"post_norm_eps":1e-8,
        \\"qk_scale_factor":3.87,"quantization_config":null,"rms_norm_eps":1e-5,
        \\"rope_parameters":{{"rope_theta":500000.0,"rope_type":"default"}},"sliding_window":2048,
        \\"tie_word_embeddings":false,"vocab_size":202048,"layer_types":[
    , .{dtype_str});
    for (0..52) |i| {
        if (i > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, if (i % 4 == 3) "\"full_attention\"" else "\"sliding_attention\"");
    }
    try out.appendSlice(gpa, "],\"layer_rope_theta\":[");
    for (0..52) |i| {
        if (i > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, if (i % 4 == 3) "0" else "500000.0");
    }
    try out.appendSlice(gpa, "]}}");
    return out.toOwnedSlice(gpa);
}

test "muse_glimmer cuda config: parses published 30B multimodal BF16 and FP16 configs" {
    const bf16_json = try buildFull30bJson(t.allocator, "bfloat16");
    defer t.allocator.free(bf16_json);
    const gen_json = "{\"eos_token_id\":[200001,200008]}";
    const c = try Config.parse(t.allocator, bf16_json, gen_json);
    try t.expectEqual(@as(usize, 52), c.layers);
    try t.expectEqual(@as(usize, 6656), c.hidden);
    try t.expectEqual(@as(usize, 32), c.heads);
    try t.expectEqual(@as(usize, 2), c.kv_heads);
    try t.expectEqual(@as(usize, 16), c.gqaRatio());
    try t.expectEqual(@as(usize, 128), c.head_dim);
    try t.expectEqual(@as(usize, 19968), c.intermediate);
    try t.expectEqual(@as(usize, 202048), c.vocab);
    try t.expectEqual(@as(usize, 1_048_576), c.max_position);
    try t.expectEqual(@as(usize, 2048), c.sliding_window);
    try t.expectEqual(Dtype.bf16, c.dtype);
    try t.expectEqual(@as(usize, 39), c.slidingCount());
    try t.expectEqual(@as(usize, 13), c.fullCount());
    try t.expect(c.is_multimodal and c.has_vision_config);
    try t.expectEqualStrings("model.language_model.", c.tensorPrefix());
    try t.expect(c.isEos(200001) and c.isEos(200008) and !c.isEos(42));
    for (0..52) |i| {
        const full = (i % 4 == 3);
        try t.expectEqual(full, c.isFull(i));
        try t.expectEqual(!full, c.usesRope(i));
        try t.expectEqual(if (full) @as(f64, 0.0) else @as(f64, 500000.0), c.layer_theta[i]);
    }
    try t.expectApproxEqAbs(@as(f64, 1.0 / @sqrt(128.0)), c.smScale(), 1e-12);
    try t.expectApproxEqAbs(@as(f64, 3.87), c.qk_scale_factor, 1e-12);
    try t.expectEqual(@as(u64, 0), c.windowStart(0, 2047));
    try t.expectEqual(@as(u64, 1), c.windowStart(0, 2048));
    try t.expectEqual(@as(u64, 0), c.windowStart(3, 500000));
    try t.expectEqual(@as(u64, 5), c.kvSlotIndex(0, 2053));
    try t.expectEqual(@as(u64, 2053), c.kvSlotIndex(3, 2053));
    const fp16_json = try buildFull30bJson(t.allocator, "float16");
    defer t.allocator.free(fp16_json);
    const c16 = try Config.parse(t.allocator, fp16_json, null);
    try t.expectEqual(Dtype.fp16, c16.dtype);
    try t.expectEqual(@as(i32, 1), c16.dtype.isFp16());
}

test "muse_glimmer cuda config: standalone text, JSON nulls, and safe u32 token bounds" {
    const standalone =
        \\{"model_type":"muse_glimmer_text","dtype":"bfloat16","quantization_config":null,
        \\"vision_config":null,"rope_parameters":null,"bos_token_id":null,"pad_token_id":null,
        \\"eos_token_id":null,"num_hidden_layers":4,"hidden_size":256,"num_attention_heads":16,
        \\"num_key_value_heads":2,"head_dim":128,"intermediate_size":512,"vocab_size":1024,
        \\"max_position_embeddings":4096,"sliding_window":64,"rms_norm_eps":1e-5,
        \\"post_norm_eps":1e-8,"qk_scale_factor":3.87,"output_multiplier":0.1961,
        \\"final_logit_softcapping":20.0,"hidden_activation":"silu","attention_bias":false,
        \\"tie_word_embeddings":false,
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\"layer_rope_theta":[500000.0,500000.0,500000.0,0]}
    ;
    const ok = try Config.parse(t.allocator, standalone, null);
    try t.expect(!ok.is_multimodal and !ok.has_vision_config);
    try t.expectEqualStrings("model.", ok.tensorPrefix());
    try t.expect(ok.slidingCount() == 3 and ok.fullCount() == 1);
    const bad_mt = "{\"model_type\":\"other_model\"}";
    try t.expectError(error.UnsupportedModelType, Config.parse(t.allocator, bad_mt, null));
    const bad_inner_mt =
        \\{"model_type":"muse_glimmer","text_config":{"model_type":123}}
    ;
    try t.expectError(error.BadConfig, Config.parse(t.allocator, bad_inner_mt, null));
    const bad_bos =
        \\{"model_type":"muse_glimmer_text","bos_token_id":5000000000,"num_hidden_layers":4,
        \\"hidden_size":256,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,
        \\"intermediate_size":512,"vocab_size":1024,"max_position_embeddings":4096,"sliding_window":64,
        \\"rms_norm_eps":1e-5,"layer_types":["sliding_attention","sliding_attention",
        \\"sliding_attention","full_attention"]}
    ;
    try t.expectError(error.InvalidConfig, Config.parse(t.allocator, bad_bos, null));
    const bad_eos =
        \\{"model_type":"muse_glimmer_text","eos_token_id":[1,9999999999],"num_hidden_layers":4,
        \\"hidden_size":256,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,
        \\"intermediate_size":512,"vocab_size":1024,"max_position_embeddings":4096,"sliding_window":64,
        \\"rms_norm_eps":1e-5,"layer_types":["sliding_attention","sliding_attention",
        \\"sliding_attention","full_attention"]}
    ;
    try t.expectError(error.InvalidConfig, Config.parse(t.allocator, bad_eos, null));
    try t.expectError(error.InvalidConfig, Config.parse(t.allocator, standalone, "{\"eos_token_id\":-5}"));
    const bad_quant =
        \\{"model_type":"muse_glimmer_text","quantization_config":{"quant_method":"fp8"},
        \\"num_hidden_layers":4,"hidden_size":256,"num_attention_heads":16,"num_key_value_heads":2,
        \\"head_dim":128,"intermediate_size":512,"vocab_size":1024,"max_position_embeddings":4096,
        \\"sliding_window":64,"rms_norm_eps":1e-5,"layer_types":["sliding_attention","sliding_attention",
        \\"sliding_attention","full_attention"]}
    ;
    try t.expectError(error.UnsupportedDtype, Config.parse(t.allocator, bad_quant, null));
    const bad_full_rope =
        \\{"model_type":"muse_glimmer_text","num_hidden_layers":4,"hidden_size":256,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":512,
        \\"vocab_size":1024,"max_position_embeddings":4096,"sliding_window":64,"rms_norm_eps":1e-5,
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\"layer_rope_theta":[500000.0,500000.0,500000.0,500000.0]}
    ;
    try t.expectError(error.UnsupportedRope, Config.parse(t.allocator, bad_full_rope, null));
    const bad_tied =
        \\{"model_type":"muse_glimmer_text","tie_word_embeddings":true,"num_hidden_layers":4,"hidden_size":256,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":512,
        \\"vocab_size":1024,"max_position_embeddings":4096,"sliding_window":64,"rms_norm_eps":1e-5,
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"]}
    ;
    try t.expectError(error.Unsupported, Config.parse(t.allocator, bad_tied, null));
}

test "muse_glimmer cuda layout: exact 30B weight bytes, 1M 64-bit KV offsets, and FP8 KV refusal" {
    const raw = try buildFull30bJson(t.allocator, "bfloat16");
    defer t.allocator.free(raw);
    const c = try Config.parse(t.allocator, raw, null);
    try t.expectEqual(@as(u64, 55_709_561_856), try layout.textWeightBytes(&c));
    try t.expectError(error.UnsupportedOption, layout.admitOptions(&c, .{ .context = 4096, .kv8 = true }));
    try t.expectError(error.VisionNotEnabled, layout.admitOptions(&c, .{ .context = 4096, .vision = true }));
    try t.expectError(error.ContextOverWindow, layout.admitOptions(&c, .{ .context = 1_048_577 }));
    const kv_1m = try layout.kvPlan(&c, 1_048_576);
    try t.expectEqual(@as(u64, 39 * 2048 * 1024), kv_1m.sliding_bytes);
    try t.expectEqual(@as(u64, 13 * 1_048_576 * 1024), kv_1m.full_bytes);
    try t.expect(kv_1m.stream_bytes > (@as(u64, 1) << 33));
    try t.expect(kv_1m.per_layer[51].v_offset > (@as(u64, 1) << 32));
    const gb10_free: u64 = 120 * (@as(u64, 1) << 30);
    const fit_1m = try layout.fitStreams(&c, gb10_free, .{ .context = 1_048_576, .lanes = 2, .lanes_fixed = true });
    try t.expectEqual(@as(usize, 2), fit_1m.streams);
    try t.expect(fit_1m.total_bytes < gb10_free);
    const fit_32k = try layout.fitStreams(&c, gb10_free, .{ .context = 32768, .lanes = 8, .lanes_fixed = true });
    try t.expectEqual(@as(usize, 8), fit_32k.streams);
    try t.expectError(error.ParallelPastMemory, layout.fitStreams(&c, gb10_free, .{ .context = 1_048_576, .lanes = 8, .lanes_fixed = true }));
    const tight: u64 = 32 * (@as(u64, 1) << 30);
    try t.expectError(error.NoStreamFits, layout.fitStreams(&c, tight, .{ .context = 4096, .lanes = 1 }));
    const max_ctx = try layout.maxContextForStreams(&c, gb10_free, 1, 2048, layout.default_safety_reserve);
    try t.expectEqual(@as(usize, 1_048_576), max_ctx);
}

fn appendLayerManifest(gpa: std.mem.Allocator, c: *const Config, entries: *std.ArrayList(layout.TensorEntry), names: *std.ArrayList([]u8)) !void {
    const pfx = c.tensorPrefix();
    const q_dim = c.heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const emb = try std.fmt.allocPrint(gpa, "{s}embed_tokens.weight", .{pfx});
    try names.append(gpa, emb);
    try entries.append(gpa, .{ .name = emb, .dtype = c.dtype, .ndim = 2, .shape = .{ c.vocab, c.hidden } });
    const nrm = try std.fmt.allocPrint(gpa, "{s}norm.weight", .{pfx});
    try names.append(gpa, nrm);
    try entries.append(gpa, .{ .name = nrm, .dtype = c.dtype, .ndim = 1, .shape = .{ c.hidden, 0 } });
    try entries.append(gpa, .{ .name = "lm_head.weight", .dtype = c.dtype, .ndim = 2, .shape = .{ c.vocab, c.hidden } });
    for (0..c.layers) |i| {
        const specs = [_]struct { suffix: []const u8, ndim: u8, s0: usize, s1: usize }{
            .{ .suffix = "input_layernorm.weight", .ndim = 1, .s0 = c.hidden, .s1 = 0 },
            .{ .suffix = "post_attention_layernorm.weight", .ndim = 1, .s0 = c.hidden, .s1 = 0 },
            .{ .suffix = "pre_feedforward_layernorm.weight", .ndim = 1, .s0 = c.hidden, .s1 = 0 },
            .{ .suffix = "post_feedforward_layernorm.weight", .ndim = 1, .s0 = c.hidden, .s1 = 0 },
            .{ .suffix = "self_attn.q_proj.weight", .ndim = 2, .s0 = q_dim, .s1 = c.hidden },
            .{ .suffix = "self_attn.k_proj.weight", .ndim = 2, .s0 = kv_dim, .s1 = c.hidden },
            .{ .suffix = "self_attn.v_proj.weight", .ndim = 2, .s0 = kv_dim, .s1 = c.hidden },
            .{ .suffix = "self_attn.gate_proj.weight", .ndim = 2, .s0 = q_dim, .s1 = c.hidden },
            .{ .suffix = "self_attn.o_proj.weight", .ndim = 2, .s0 = c.hidden, .s1 = q_dim },
            .{ .suffix = "mlp.gate_proj.weight", .ndim = 2, .s0 = c.intermediate, .s1 = c.hidden },
            .{ .suffix = "mlp.up_proj.weight", .ndim = 2, .s0 = c.intermediate, .s1 = c.hidden },
            .{ .suffix = "mlp.down_proj.weight", .ndim = 2, .s0 = c.hidden, .s1 = c.intermediate },
        };
        for (specs) |sp| {
            const nm = try std.fmt.allocPrint(gpa, "{s}layers.{d}.{s}", .{ pfx, i, sp.suffix });
            try names.append(gpa, nm);
            try entries.append(gpa, .{ .name = nm, .dtype = c.dtype, .ndim = sp.ndim, .shape = .{ sp.s0, sp.s1 } });
        }
    }
}

test "muse_glimmer cuda manifest: multimodal 627 text, standalone model.* prefix, and fail-closed admission" {
    const raw = try buildFull30bJson(t.allocator, "bfloat16");
    defer t.allocator.free(raw);
    const c = try Config.parse(t.allocator, raw, null);
    var entries: std.ArrayList(layout.TensorEntry) = .empty;
    defer entries.deinit(t.allocator);
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| t.allocator.free(n);
        names.deinit(t.allocator);
    }
    try appendLayerManifest(t.allocator, &c, &entries, &names);
    try entries.append(t.allocator, .{ .name = "model.vision_tower.patch_embedder.patch_embedding.weight", .dtype = .bf16, .ndim = 2, .shape = .{ 1536, 588 } });
    try entries.append(t.allocator, .{ .name = "model.vision_adapter.fc1.weight", .dtype = .bf16, .ndim = 2, .shape = .{ 4096, 6144 } });
    try entries.append(t.allocator, .{ .name = "model.vision_projection.weight", .dtype = .bf16, .ndim = 2, .shape = .{ 6656, 4096 } });
    const summary = try layout.validateManifest(t.allocator, &c, entries.items, false);
    try t.expectEqual(@as(usize, 627), summary.text_tensors);
    try t.expectEqual(@as(usize, 3), summary.ignored_vision_tensors);
    try t.expectEqual(@as(u64, 55_709_561_856), summary.text_bytes);
    try t.expectError(error.VisionNotEnabled, layout.validateManifest(t.allocator, &c, entries.items, true));
    // Fail-closed: any unrecognized non-vision tensor (e.g., quantization scale) is refused.
    try entries.append(t.allocator, .{ .name = "model.language_model.layers.0.self_attn.q_proj.weight_scale", .dtype = .bf16, .ndim = 1, .shape = .{ 1, 0 } });
    try t.expectError(error.UnexpectedTensor, layout.validateManifest(t.allocator, &c, entries.items, false));
    _ = entries.pop();
    entries.items[0].dtype = .fp16;
    try t.expectError(error.UnsupportedDtype, layout.validateManifest(t.allocator, &c, entries.items, false));
    entries.items[0].dtype = .bf16;
    entries.items[0].shape[1] = 4096;
    try t.expectError(error.InvalidShape, layout.validateManifest(t.allocator, &c, entries.items, false));
    entries.items[0].shape[1] = 6656;
    _ = entries.pop();
    _ = entries.pop();
    _ = entries.pop();
    _ = entries.pop();
    try t.expectError(error.MissingTensor, layout.validateManifest(t.allocator, &c, entries.items, false));

    // Standalone muse_glimmer_text checkpoint using bare "model.*" prefix.
    const bare_json =
        \\{"model_type":"muse_glimmer_text","dtype":"bfloat16","num_hidden_layers":4,"hidden_size":256,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":512,
        \\"vocab_size":1024,"max_position_embeddings":4096,"sliding_window":64,"rms_norm_eps":1e-5,
        \\"post_norm_eps":1e-8,"qk_scale_factor":3.87,"output_multiplier":0.1961,"final_logit_softcapping":20.0,
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\"layer_rope_theta":[500000.0,500000.0,500000.0,0]}
    ;
    const cb = try Config.parse(t.allocator, bare_json, null);
    var b_entries: std.ArrayList(layout.TensorEntry) = .empty;
    defer b_entries.deinit(t.allocator);
    var b_names: std.ArrayList([]u8) = .empty;
    defer {
        for (b_names.items) |n| t.allocator.free(n);
        b_names.deinit(t.allocator);
    }
    try appendLayerManifest(t.allocator, &cb, &b_entries, &b_names);
    const b_sum = try layout.validateManifest(t.allocator, &cb, b_entries.items, false);
    try t.expectEqual(@as(usize, 51), b_sum.text_tensors);
    try t.expectEqual(@as(usize, 0), b_sum.ignored_vision_tensors);
}

test "muse_glimmer cuda kernels: fake driver loads all 8 symbols and packs exact launch grids" {
    const Rec = struct {
        const Call = struct { gx: c_uint, gy: c_uint, bx: c_uint };
        var loaded_mods: usize = 0;
        var loaded_fns: usize = 0;
        var calls: [16]Call = undefined;
        var call_n: usize = 0;
        fn loadMod(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
            loaded_mods += 1;
            out.* = @ptrFromInt(0x1000 + loaded_mods);
            return 0;
        }
        fn unloadMod(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn getFn(out: *cuda.abi.Function, _: cuda.abi.Module, _: [*:0]const u8) callconv(.c) cuda.abi.Result {
            loaded_fns += 1;
            out.* = @ptrFromInt(0x2000 + loaded_fns);
            return 0;
        }
        fn launch(_: cuda.abi.Function, gx: c_uint, gy: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            calls[call_n] = .{ .gx = gx, .gy = gy, .bx = bx };
            call_n += 1;
            return 0;
        }
    };
    Rec.loaded_mods = 0;
    Rec.loaded_fns = 0;
    Rec.call_n = 0;
    var drv: cuda.Driver = undefined;
    drv.api.cuModuleLoadData = Rec.loadMod;
    drv.api.cuModuleUnload = Rec.unloadMod;
    drv.api.cuModuleGetFunction = Rec.getFn;
    drv.api.cuLaunchKernel = Rec.launch;
    if (!kernels.available) try t.expectError(error.BuiltWithoutKernels, kernels.Ops.load(&drv));
    const fake_img align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var ops = try kernels.Ops.loadImages(&drv, &fake_img, &fake_img);
    defer ops.unload();
    try t.expectEqual(@as(usize, 2), Rec.loaded_mods);
    try t.expectEqual(kernels.contracts.len, Rec.loaded_fns);
    const st: cuda.Stream = .{ .d = &drv, .handle = null };
    try ops.launchEmbed(st, 4, 0x10, 0x20, 0x30, 6656, 202048, 1e-5, .bf16);
    try ops.launchCenteredRmsNorm(st, 4, 0x30, true, 0x40, 0x50, 6656, 1e-5, .bf16);
    try ops.launchPlainRmsNorm(st, 4, 0x30, true, 0x40, 0x50, 6656, 1e-5, .bf16);
    try ops.launchPostNormResidual(st, 4, 0x30, 0x50, 0x60, 0x70, 0x80, 6656, 1e-8, 1e-5, false, .fp16);
    try ops.launchRopeKvWrite(st, 4, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 32, 2, 128, 2048, 2048, 500000.0, 3.87, 1e-5, .bf16);
    try ops.launchAttnGateSigmoid(st, 0x10, 0x20, 0x30, 4 * 4096, .bf16);
    try ops.launchSwiglu(st, 0x10, 0x20, 0x30, 4 * 19968, .fp16);
    try ops.launchLogitSoftcap(st, 0x10, 202048, 0.19611613, 20.0);
    try ops.launchArgmaxF32(st, 4, 0x10, 0x20, 0x30, 202048);
    try ops.launchGqaDecodeGated(st, 4, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 32, 2, 1_048_576, 0, 0.08838835, .bf16);
    try ops.launchEmbed(st, 0, 0x10, 0x20, 0x30, 6656, 202048, 1e-5, .bf16);
    try t.expectEqual(@as(usize, 10), Rec.call_n);
    try t.expectEqual(@as(c_uint, 4), Rec.calls[0].gx);
    try t.expectEqual(@as(c_uint, 256), Rec.calls[0].bx);
    try t.expectEqual(@as(c_uint, 512), Rec.calls[3].bx);
    try t.expectEqual(@as(c_uint, 4), Rec.calls[8].gx);
    try t.expectEqual(@as(c_uint, 256), Rec.calls[8].bx);
    try t.expectEqual(@as(c_uint, 8), Rec.calls[9].gx);
    try t.expectEqual(@as(c_uint, 4), Rec.calls[9].gy);
    try t.expectEqual(@as(c_uint, 128), Rec.calls[9].bx);
}

test "muse_glimmer launchAttention keeps 16/8 Split-KV across rows <= 128 within allocated part_o" {
    const q4k = @import("cuda_q4_kernels.zig");
    const fwd = @import("cuda_forward.zig");
    const wts_mod = @import("cuda_weights.zig");
    const kv_mod = @import("cuda_kv.zig");
    const lin_mod = @import("cuda_linear.zig");
    const Rec = struct {
        const Call = struct { func: usize, gx: c_uint, gy: c_uint, gz: c_uint, tree: [2]u64 = .{ 0, 0 } };
        var next_ptr: u64 = 0x10_0000;
        var flash_fn: usize = 0;
        var has_prefill = false;
        var reduce_fn: usize = 0;
        var next_fn: usize = 1;
        var alloc_sizes: [32]usize = @splat(0);
        var alloc_ptrs: [32]u64 = @splat(0);
        var alloc_n: usize = 0;
        var calls: [32]Call = undefined;
        var call_n: usize = 0;
        fn alloc(out: *cuda.abi.DevicePtr, bytes: usize) callconv(.c) cuda.abi.Result {
            const addr = next_ptr;
            next_ptr += (bytes + 255) & ~@as(usize, 255);
            if (alloc_n < alloc_sizes.len) {
                alloc_ptrs[alloc_n] = addr;
                alloc_sizes[alloc_n] = bytes;
                alloc_n += 1;
            }
            out.* = addr;
            return 0;
        }
        fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn htod(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn memset(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn loadMod(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
            out.* = @ptrFromInt(0x1000);
            return 0;
        }
        fn unloadMod(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn getFn(out: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
            const id = next_fn;
            next_fn += 1;
            const s = std.mem.span(name);
            for ([_][]const u8{ "tf_mg_gqa_prefill_full", "tf_mg_gqa_prefill_sliding" }, 0..) |sym, i| {
                if (!std.mem.eql(u8, s, sym)) continue;
                if (!has_prefill) return cuda.abi.error_not_found;
                out.* = @ptrFromInt(0x501 + i);
                return 0;
            }
            if (std.mem.eql(u8, s, "tf_mg_gqa_flash_mma")) flash_fn = id;
            if (std.mem.eql(u8, s, "tf_mg_gqa_reduce_gated")) reduce_fn = id;
            out.* = @ptrFromInt(id);
            return 0;
        }
        fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            const id = @intFromPtr(f);
            calls[call_n] = .{ .func = id, .gx = gx, .gy = gy, .gz = gz };
            // the attention entries alone take tree masks and a tree base, as arguments 9 and 10
            if (id == flash_fn or id == 0x501 or id == 0x502) for (&calls[call_n].tree, params.?[9..11]) |*p, a| {
                p.* = @as(*align(1) const u64, @ptrCast(a.?)).*;
            };
            call_n += 1;
            return 0;
        }
        fn sizeOfPtr(ptr: u64) usize {
            for (alloc_ptrs[0..alloc_n], alloc_sizes[0..alloc_n]) |ap, sz| if (ap == ptr) return sz;
            return 0;
        }
    };
    Rec.next_ptr = 0x10_0000;
    Rec.flash_fn = 0;
    Rec.reduce_fn = 0;
    Rec.next_fn = 1;
    Rec.alloc_n = 0;
    Rec.call_n = 0;
    var drv: cuda.Driver = undefined;
    drv.api.cuMemAlloc_v2 = Rec.alloc;
    drv.api.cuMemFree_v2 = Rec.free;
    drv.api.cuMemcpyHtoD_v2 = Rec.htod;
    drv.api.cuMemsetD8Async = Rec.memset;
    drv.api.cuStreamSynchronize = Rec.sync;
    drv.api.cuModuleLoadData = Rec.loadMod;
    drv.api.cuModuleUnload = Rec.unloadMod;
    drv.api.cuModuleGetFunction = Rec.getFn;
    drv.api.cuLaunchKernel = Rec.launch;

    var cfg: Config = .{
        .layers = 2,
        .hidden = 256,
        .heads = 4,
        .kv_heads = 1,
        .head_dim = 128,
        .intermediate = 512,
        .vocab = 256,
        .max_position = 4096,
        .sliding_window = 64,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.2,
        .final_logit_softcapping = 20.0,
    };
    cfg.layer_kind[0] = .sliding;
    cfg.layer_kind[1] = .full;
    cfg.layer_theta[0] = 500000.0;

    const fake_img align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var ops = try kernels.Ops.loadImages(&drv, &fake_img, &fake_img);
    defer ops.unload();
    var q4_ops = try q4k.Q4Ops.loadImage(&drv, &ops, &fake_img);
    defer q4_ops.unload();
    const st: cuda.Stream = .{ .d = &drv, .handle = null };
    var kv = try kv_mod.KvCache.init(t.allocator, &drv, st, &cfg, 256, 1, 130);
    defer kv.deinit();
    var dummy_w: wts_mod.Weights = undefined;
    dummy_w.config = cfg;
    dummy_w.q4 = null;
    dummy_w.nvfp4 = null;
    dummy_w.exl3 = null;
    var dummy_lin: lin_mod.LinearRunner = undefined;
    var eng = try fwd.Engine.init(t.allocator, &drv, st, &ops, &dummy_w, &kv, &dummy_lin, 130);
    defer eng.deinit();
    try eng.attachTurbo(&q4_ops, false);

    const part_o_bytes = Rec.sizeOfPtr(eng.sc.part_o);
    try t.expectEqual(@as(usize, 64 * cfg.heads * 16 * cfg.head_dim * @sizeOf(f32)), part_o_bytes);

    for ([_]u32{ 1, 16, 24, 32, 48, 64, 96, 128 }) |rows| {
        for ([_]bool{ true, false }) |is_full| {
            const want_splits: c_uint = if (is_full) 16 else 8;
            const want_chunks: usize = if (rows > 64) 2 else 1;
            Rec.call_n = 0;
            try eng.launchAttention(rows, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 256, if (is_full) 0 else 64, is_full);
            try t.expectEqual(want_chunks * 2, Rec.call_n);
            var rem = rows;
            for (0..want_chunks) |ci| {
                const take = @min(@as(u32, 64), rem);
                rem -= take;
                const c_flash = Rec.calls[ci * 2];
                const c_red = Rec.calls[ci * 2 + 1];
                try t.expectEqual(Rec.flash_fn, c_flash.func);
                try t.expectEqual(want_splits, c_flash.gz);
                try t.expectEqual((take + 15) >> 4, c_flash.gy);
                try t.expect(@as(usize, take) * cfg.heads * want_splits * cfg.head_dim * @sizeOf(f32) <= part_o_bytes);
                try t.expectEqual(Rec.reduce_fn, c_red.func);
                try t.expectEqual(take, c_red.gy);
            }
        }
    }
    Rec.call_n = 0;
    try eng.launchAttention(129, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 256, 0, true);
    try t.expectEqual(@as(usize, 1), Rec.call_n);
    try t.expectEqual(Rec.flash_fn, Rec.calls[0].func);
    try t.expectEqual(@as(c_uint, 1), Rec.calls[0].gz);

    // Exercise prompt tails, older images, unrelated windows and the generic large-row branch.
    var nv_ops: @import("cuda_nvfp4.zig").Ops = undefined;
    eng.nv.ops = &nv_ops;
    dummy_w.config.heads = 32;
    dummy_w.config.kv_heads = 2;
    for ([_]bool{ false, true }) |available| {
        Rec.has_prefill = available;
        try eng.prefill_mma.load(ops.attn_mod);
        for ([_]u32{ 1, 15, 16, 17, 128, 129 }) |rows| {
            for ([_]u32{ 0, 2047, 2048, 2049 }) |window| {
                eng.prompt_pass = true;
                Rec.call_n = 0;
                try eng.launchAttention(rows, 1, 2, 3, 4, 5, 6, 3072, window, window == 0);
                const want: usize = if (!available) Rec.flash_fn else switch (window) {
                    0 => 0x501,
                    2048 => 0x502,
                    else => Rec.flash_fn,
                };
                try t.expectEqual(1, Rec.call_n);
                try t.expectEqual(Rec.Call{ .func = want, .gx = 8, .gy = (rows + 15) / 16, .gz = 1 }, Rec.calls[0]);
            }
        }
    }
    for ([_]bool{ false, true }) |tree| {
        eng.active_tree = tree;
        eng.prompt_pass = tree;
        Rec.call_n = 0;
        try eng.launchAttention(129, 1, 2, 3, 4, 5, 6, 3072, 0, true);
        try t.expectEqual(@as(usize, 1), Rec.call_n);
        try t.expectEqual(Rec.flash_fn, Rec.calls[0].func);
    }
    eng.active_tree = false; // a shared round hands each tree its own masks and base without the engine's flag
    for ([_]u32{ 0, 2048 }) |window| {
        Rec.call_n = 0;
        try eng.launchAttentionOver(.{ 1, 2 }, 16, 1, 2, 3, 4, 5, 6, 3072, window, window == 0);
        try t.expectEqual(Rec.Call{ .func = Rec.flash_fn, .gx = 8, .gy = 1, .gz = 1 }, Rec.calls[0]);
    }
    eng.active_tree = true;
    eng.prompt_pass = false;
    try t.expect(eng.sc.tree_masks != 0 and eng.sc.tree_base_dev != 0);
    for ([_]u32{ 0, 2048 }) |window| {
        Rec.call_n = 0;
        try eng.launchAttention(16, 1, 2, 3, 4, 5, 6, 3072, window, window == 0);
        try t.expectEqual(@as(usize, 2), Rec.call_n);
        const splits: c_uint = if (window == 0) 16 else 8;
        try t.expectEqual(Rec.Call{ .func = Rec.flash_fn, .gx = 8, .gy = 1, .gz = splits, .tree = .{ eng.sc.tree_masks, eng.sc.tree_base_dev } }, Rec.calls[0]);
        try t.expectEqual(Rec.reduce_fn, Rec.calls[1].func);
    }
    eng.active_tree = false;
    for ([_]u32{ 1, 16, 128 }) |rows| {
        for ([_]u32{ 0, 2048 }) |window| {
            Rec.call_n = 0;
            try eng.launchAttention(rows, 1, 2, 3, 4, 5, 6, 3072, window, window == 0);
            try t.expectEqual(@as(usize, if (rows == 128) 4 else 2), Rec.call_n);
            try t.expectEqual(Rec.flash_fn, Rec.calls[0].func);
            try t.expectEqual(@as(u32, if (window == 0) 16 else 8), Rec.calls[0].gz);
            try t.expectEqual(Rec.reduce_fn, Rec.calls[1].func);
        }
    }
    dummy_w.config = cfg;

    Rec.alloc_n = 0;
    var eng16 = try fwd.Engine.init(t.allocator, &drv, st, &ops, &dummy_w, &kv, &dummy_lin, 16);
    defer eng16.deinit();
    try eng16.attachTurbo(&q4_ops, false);
    const part16_bytes = Rec.sizeOfPtr(eng16.sc.part_o);
    try t.expectEqual(@as(usize, 16 * cfg.heads * 16 * cfg.head_dim * @sizeOf(f32)), part16_bytes);
    Rec.call_n = 0;
    try eng16.launchAttention(32, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 256, 0, true);
    try t.expectEqual(@as(usize, 4), Rec.call_n);
    for (0..2) |ci| {
        try t.expectEqual(@as(c_uint, 16), Rec.calls[ci * 2].gz);
        try t.expectEqual(@as(c_uint, 1), Rec.calls[ci * 2].gy);
        try t.expectEqual(@as(c_uint, 16), Rec.calls[ci * 2 + 1].gy);
    }

    const qkvg_cols = 2 * cfg.heads * cfg.head_dim + 2 * cfg.kv_heads * cfg.head_dim;
    const sk_cols = @max(cfg.hidden, qkvg_cols);
    try t.expectEqual(@as(usize, 8 * 16 * sk_cols * @sizeOf(f32)), Rec.sizeOfPtr(eng16.sc.q4_splitk));
    for ([_]struct { rows: u32, want_qkvg: c_uint, want_raw: u32 }{
        .{ .rows = 1, .want_qkvg = 4, .want_raw = 8 },
        .{ .rows = 16, .want_qkvg = 4, .want_raw = 8 },
        .{ .rows = 17, .want_qkvg = 4, .want_raw = 8 },
        .{ .rows = 64, .want_qkvg = 4, .want_raw = 8 },
        .{ .rows = 128, .want_qkvg = 4, .want_raw = 8 },
        .{ .rows = 129, .want_qkvg = 1, .want_raw = 1 },
    }) |tc| {
        Rec.call_n = 0;
        try q4_ops.launchQkvgEx(st, 0x10, 0x20, 0x30, 0x40, 256, 0x50, 0x60, 0x70, 64, 0x80, 0x90, 0xa0, 64, 0xb0, 0xc0, 0xd0, 256, 0xe0, tc.rows, 2048, 4);
        try t.expectEqual(tc.want_qkvg, Rec.calls[0].gz);
        try t.expectEqual(@as(usize, if (tc.want_qkvg > 1) 2 else 1), Rec.call_n);
        Rec.call_n = 0;
        const sp = try q4_ops.launchGemmRawSplitk(st, 0x10, 0x20, 0x30, 0x40, 0x50, tc.rows, 256, 2048, false, 8);
        try t.expectEqual(tc.want_raw, sp);
        try t.expectEqual(@as(c_uint, tc.want_raw), Rec.calls[0].gz);
    }

    // An engine that runs out of host memory as it starts gives back what it has, once.
    const Start = struct {
        fn run(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, o: *const kernels.Ops, w: *const wts_mod.Weights, cache: *kv_mod.KvCache, lin: *lin_mod.LinearRunner) !void {
            var e = try fwd.Engine.init(gpa, d, s, o, w, cache, lin, 16);
            e.deinit();
        }
    };
    try t.checkAllAllocationFailures(t.allocator, Start.run, .{ &drv, st, &ops, &dummy_w, &kv, &dummy_lin });
}

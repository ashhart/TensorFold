//! Adversarial host parity tests for Mistral 5 Flash-422B/24B/95B, Tekken v15, TOOL_CALLS, and min_p=0.005.
const std = @import("std");
const config = @import("config.zig");
const config_json = @import("config_json.zig");
const config_m5 = @import("config_mistral5.zig");
const tok_mod = @import("tokenizer.zig");
const tok_tekken = @import("tokenizer_tekken.zig");
const tool_mistral = @import("tool_mistral.zig");

const nano_95b_params =
    \\{
    \\  "model_type": "mistral_large5",
    \\  "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
    \\  "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
    \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
    \\  "residual": {"wide_residual": {"num_residuals": 3}},
    \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768},
    \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128},
    \\  "mtp": {"n_layers": 1, "depth": 3}
    \\}
;

const flash_422b_pattern =
    "M-M-M-M-" ++
    "M*EMEMEMEMM*EMEMEMEMM*EMEMEMEMM*EMEMEMEMM*EMEMEMEM" ++
    "M*EMEMEMEMM*EMEMEMEMM*EMEMEMEMM*EMEMEMEMM*EMEMEMEM" ++
    "M*EMEMEMEMM*EMEMEMEMM*EMEMEMEM" ++
    "M-M-M-";

const flash_422b_params =
    \\{
    \\  "model_type": "mistral5_flash",
    \\  "dim": 6144, "n_layers": 144, "head_dim": 256, "hidden_dim": 24576,
    \\  "n_heads": 32, "n_kv_heads": 2, "norm_eps": 1e-5, "vocab_size": 262144,
    \\  "hybrid_layer_pattern": "
++ flash_422b_pattern ++
    \\",
    \\  "gdp": {"n_qk_heads": 48, "n_v_heads": 48, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
    \\  "residual": {"wide_residual": {"num_residuals": 4}},
    \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 1024},
    \\  "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128},
    \\  "mtp": {"n_layers": 1, "depth": 4}
    \\}
;

const mistral5_24b_params =
    \\{
    \\  "model_type": "mistral5",
    \\  "dim": 5120, "n_layers": 40, "head_dim": 128, "hidden_dim": 14336,
    \\  "n_heads": 32, "n_kv_heads": 8, "norm_eps": 1e-5, "vocab_size": 131072,
    \\  "hybrid_layer_pattern": "GGGGA",
    \\  "gdp": {"n_qk_heads": 32, "n_v_heads": 32, "qk_head_dim": 128, "v_head_dim": 128, "conv_kernel_size": 4, "num_householder": 2},
    \\  "residual": {"wide_residual": {"num_residuals": 2}},
    \\  "mtp": {"depth": 2}
    \\}
;

const flash_422b_92_params =
    \\{
    \\  "dim": 5632, "n_layers": 92, "head_dim": 256, "hidden_dim": 22528,
    \\  "n_heads": 32, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
    \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
    \\  "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
    \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 7168, "expert_latent_dim": 1536},
    \\  "residual": {"wide_residual": {"num_residuals": 3}},
    \\  "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128},
    \\  "mtp": {"n_layers": 1, "depth": 3}
    \\}
;

test "mistral5 parity: 95B, Flash-422B (92->52 and 144->85 blocks), and 24B params.json parse and pass geometry" {
    const a = std.testing.allocator;

    const c95 = try config_json.Methods.parseJson(a, nano_95b_params);
    try config.checkKernelGeometry(c95);
    try std.testing.expectEqual(config.Arch.nemochonk, c95.arch);
    try std.testing.expectEqual(@as(usize, 40), c95.num_layers);
    try std.testing.expectEqual(@as(usize, 32), c95.numLinearLayers());
    try std.testing.expectEqual(@as(usize, 8), c95.numFullLayers());
    try std.testing.expectEqual(@as(usize, 24), c95.nc_gdp_heads);
    try std.testing.expectEqual(@as(usize, 128), c95.nc_gdp_qk_dim);
    try std.testing.expectEqual(@as(usize, 64), c95.nc_gdp_v_dim);
    try std.testing.expectEqual(@as(usize, 3), c95.nc_gdp_householder);
    try std.testing.expectEqual(@as(usize, 3), c95.nc_num_residuals);
    try std.testing.expectEqual(@as(usize, 512), c95.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 10), c95.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 768), c95.nc_expert_latent_dim);
    try std.testing.expect(c95.has_shared_expert);
    try std.testing.expectEqual(@as(usize, 3), c95.num_nextn_predict_layers);
    try std.testing.expectEqual(config.LayerKind.linear, c95.layer_kinds[0]);
    try std.testing.expect(!c95.layer_is_moe[0]);
    try std.testing.expectEqual(config.LayerKind.full, c95.layer_kinds[3]);
    try std.testing.expect(c95.layer_is_moe[3]);
    try std.testing.expect(c95.isEos(2));

    const c422 = try config_json.Methods.parseJson(a, flash_422b_params);
    try config.checkKernelGeometry(c422);
    try std.testing.expectEqual(config.Arch.nemochonk, c422.arch);
    try std.testing.expectEqual(@as(usize, 6144), c422.hidden_size);
    try std.testing.expectEqual(@as(usize, 85), c422.num_layers);
    try std.testing.expectEqual(@as(usize, 72), c422.numLinearLayers());
    try std.testing.expectEqual(@as(usize, 13), c422.numFullLayers());
    try std.testing.expectEqual(@as(usize, 48), c422.nc_gdp_heads);
    try std.testing.expectEqual(@as(usize, 4), c422.nc_num_residuals);
    try std.testing.expectEqual(@as(usize, 8), c422.nc_dsa_ix_heads);
    try std.testing.expectEqual(@as(usize, 4), c422.num_nextn_predict_layers);

    const c422_92 = try config_json.Methods.parseJson(a, flash_422b_92_params);
    try config.checkKernelGeometry(c422_92);
    try std.testing.expectEqual(config.Arch.nemochonk, c422_92.arch);
    try std.testing.expectEqual(@as(usize, 5632), c422_92.hidden_size);
    try std.testing.expectEqual(@as(usize, 52), c422_92.num_layers);
    try std.testing.expectEqual(@as(usize, 40), c422_92.numLinearLayers());
    try std.testing.expectEqual(@as(usize, 12), c422_92.numFullLayers());
    try std.testing.expectEqual(@as(usize, 40), c422_92.nc_gdp_heads);

    const c24 = try config_json.Methods.parseJson(a, mistral5_24b_params);
    try config.checkKernelGeometry(c24);
    try std.testing.expectEqual(config.Arch.nemochonk, c24.arch);
    try std.testing.expectEqual(@as(usize, 40), c24.num_layers);
    try std.testing.expectEqual(@as(usize, 32), c24.numLinearLayers());
    try std.testing.expectEqual(@as(usize, 8), c24.numFullLayers());
    try std.testing.expectEqual(@as(usize, 0), c24.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 2), c24.num_nextn_predict_layers);
}

test "mistral5 parity: malformed hybrid patterns, nested objects, and invalid dims fail closed" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"hybrid_layer_pattern\":\"\"}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"hybrid_layer_pattern\":\"-M-M\"}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"hybrid_layer_pattern\":\"M--M\"}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"hybrid_layer_pattern\":\"MEEM\"}",
        "{\"dim\":1024,\"n_layers\":6,\"n_heads\":8,\"vocab_size\":32000,\"hybrid_layer_pattern\":\"M*E\"}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"hybrid_layer_pattern\":\"M*ZX\"}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"n_kv_heads\":3,\"vocab_size\":32000}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"norm_eps\":0}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"moe\":\"bad\"}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"gdp\":123}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"moe\":{\"num_experts\":8,\"num_experts_per_tok\":0}}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"moe\":{\"num_experts\":8,\"num_experts_per_tok\":9}}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"residual\":{\"wide_residual\":{\"num_residuals\":0}}}",
        "{\"dim\":4611686018427387904,\"n_layers\":1,\"n_heads\":1,\"vocab_size\":100}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"n_kv_heads\":-1,\"vocab_size\":32000}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"head_dim\":\"bad\",\"vocab_size\":32000}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"norm_eps\":1e-50}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"moe\":{\"num_experts\":8,\"num_experts_per_tok\":2,\"routed_scale\":1e308}}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"gdp\":{\"n_qk_heads\":0}}",
        "{\"dim\":1024,\"n_layers\":4,\"n_heads\":8,\"vocab_size\":32000,\"gdp\":{\"n_qk_heads\":8,\"n_v_heads\":4}}",
    };
    for (cases) |raw| {
        try std.testing.expectError(error.InvalidConfig, config_json.Methods.parseJson(a, raw));
    }

    // Large dim >= (1 << 62) with explicit hidden_dim must not overflow hidden_size * 4 fallback.
    const huge_with_hd =
        \\{"dim":4611686018427387904,"hidden_dim":12288,"n_layers":1,"n_heads":1,"vocab_size":100}
    ;
    const c_huge = try config_json.Methods.parseJson(a, huge_with_hd);
    try std.testing.expectEqual(@as(usize, 4611686018427387904), c_huge.hidden_size);
    try std.testing.expectEqual(@as(usize, 12288), c_huge.intermediate_size);

    const p_null_pair = try std.json.parseFromSlice(std.json.Value, a, "{\"hybrid_layer_pattern\":null,\"gdp\":null}", .{});
    defer p_null_pair.deinit();
    try std.testing.expect(!config_m5.matches(p_null_pair.value.object));

    const too_many = "{\"dim\":1024,\"n_layers\":130,\"n_heads\":8,\"vocab_size\":32000,\"hybrid_layer_pattern\":\"" ++
        "MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM" ++
        "MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM" ++
        "MMMMMMMMMMMMMMMMMMMMMMMMMMMMM*\"}";
    try std.testing.expectError(error.TooManyLayers, config_json.Methods.parseJson(a, too_many));
}

test "mistral5 parity: Tekken v11/v15 special tokens, encoding round-trip, and overflow refusals" {
    const a = std.testing.allocator;
    const v15_json =
        \\{
        \\  "config": {"default_num_special_tokens": 1000, "default_vocab_size": 1024},
        \\  "special_tokens": [
        \\    {"rank": 1, "token_str": "<s>"},
        \\    {"rank": 2, "token_str": "</s>"},
        \\    {"rank": 3, "token_str": "[INST]"},
        \\    {"rank": 4, "token_str": "[/INST]"},
        \\    {"rank": 5, "token_str": "[AVAILABLE_TOOLS]"},
        \\    {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]"},
        \\    {"rank": 9, "token_str": "[TOOL_CALLS]"},
        \\    {"rank": 10, "token_str": "[TOOL_RESULTS]"},
        \\    {"rank": 11, "token_str": "[/TOOL_RESULTS]"},
        \\    {"rank": 12, "token_str": "[CALL_ID]"},
        \\    {"rank": 13, "token_str": "[TOOL_CONTENT]"},
        \\    {"rank": 17, "token_str": "[SYSTEM_PROMPT]"},
        \\    {"rank": 18, "token_str": "[/SYSTEM_PROMPT]"},
        \\    {"rank": 34, "token_str": "[ARGS]"},
        \\    {"rank": 35, "token_str": "[THINK]"},
        \\    {"rank": 36, "token_str": "[/THINK]"},
        \\    {"rank": 40, "token_str": "[MODEL_SETTINGS]"},
        \\    {"rank": 41, "token_str": "[/MODEL_SETTINGS]"}
        \\  ],
        \\  "vocab": [
        \\    {"rank": 0, "token_bytes": "cg=="},
        \\    {"rank": 1, "token_bytes": "ZQ=="},
        \\    {"rank": 2, "token_bytes": "YQ=="},
        \\    {"rank": 3, "token_bytes": "ZA=="},
        \\    {"rank": 4, "token_bytes": "cmVhZA=="},
        \\    {"rank": 5, "token_bytes": "ew=="},
        \\    {"rank": 6, "token_bytes": "fQ=="}
        \\  ]
        \\}
    ;

    var tok = try tok_tekken.loadTekkenJson(a, v15_json);
    defer tok.deinit();

    try std.testing.expectEqual(tok_mod.ChatStyle.mistral5, tok.chat_style);
    try std.testing.expectEqual(@as(?u32, 9), tok.specialId("[TOOL_CALLS]"));
    try std.testing.expectEqual(@as(?u32, 34), tok.specialId("[ARGS]"));
    try std.testing.expectEqual(@as(?u32, 35), tok.specialId("[THINK]"));
    try std.testing.expectEqual(@as(?u32, 40), tok.specialId("[MODEL_SETTINGS]"));

    const ids = try tok.encode(a, "[TOOL_CALLS]read[ARGS]{}");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 9, 1004, 34, 1005, 1006 }, ids);

    try std.testing.expectError(
        error.InvalidTokenizer,
        tok_tekken.loadTekkenJson(a, "{\"config\":{\"default_num_special_tokens\":-1}}"),
    );
    try std.testing.expectError(
        error.InvalidTokenizer,
        tok_tekken.loadTekkenJson(a, "{\"config\":{\"default_vocab_size\":0}}"),
    );
}

test "mistral5 parity: [TOOL_CALLS] .object/.string round-trip never degrades to {} and scanJson recovers" {
    const a = std.testing.allocator;
    const req_json =
        \\{
        \\  "tool_calls": [
        \\    {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "/tmp/a.zig", "lines": [1, 20]}}},
        \\    {"id": "call_2", "type": "function", "function": {"name": "grep", "arguments": "{\"pattern\":\"min_p\"}"}},
        \\    {"id": "call_3", "type": "function", "function": {"name": "empty_str", "arguments": "   "}}
        \\  ]
        \\}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, req_json, .{});
    defer parsed.deinit();

    var owned_strs: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_strs.items) |s| a.free(s);
        owned_strs.deinit(a);
    }

    const rendered = (try tool_mistral.formatAssistantMessageWithToolCalls(
        a,
        &owned_strs,
        "Checking.",
        parsed.value.object.get("tool_calls"),
    )).?;
    const want_rendered =
        "Checking.[TOOL_CALLS]read[ARGS]{\"path\":\"/tmp/a.zig\",\"lines\":[1,20]}" ++
        "[TOOL_CALLS]grep[ARGS]{\"pattern\":\"min_p\"}" ++
        "[TOOL_CALLS]empty_str[ARGS]{}";
    try std.testing.expectEqualStrings(want_rendered, rendered);

    const rewritten = try tool_mistral.rewrite(a, rendered);
    defer a.free(rewritten);
    const want_rewritten =
        "Checking.<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"/tmp/a.zig\",\"lines\":[1,20]}}</tool_call>" ++
        "<tool_call>{\"name\":\"grep\",\"arguments\":{\"pattern\":\"min_p\"}}</tool_call>" ++
        "<tool_call>{\"name\":\"empty_str\",\"arguments\":{}}</tool_call>";
    try std.testing.expectEqualStrings(want_rewritten, rewritten);

    const broken_single = "[TOOL_CALLS]eval[ARGS]{\"a\":[{\"x\":\"1\"}[TOOL_CALLS]read[ARGS]{\"path\":\"pkg.json\"}";
    const rec_single = try tool_mistral.rewrite(a, broken_single);
    defer a.free(rec_single);
    try std.testing.expectEqualStrings(
        "[TOOL_CALLS]eval[ARGS]{\"a\":[{\"x\":\"1\"}<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"pkg.json\"}}</tool_call>",
        rec_single,
    );

    const broken_arr = "[TOOL_CALLS][{\"name\":\"bad\",\"arguments\":{\"x\":1}[TOOL_CALLS]read[ARGS]{\"p\":\"ok\"}";
    const rec_arr = try tool_mistral.rewrite(a, broken_arr);
    defer a.free(rec_arr);
    try std.testing.expect(std.mem.endsWith(u8, rec_arr, "<tool_call>{\"name\":\"read\",\"arguments\":{\"p\":\"ok\"}}</tool_call>"));

    const tag_in_str = "[TOOL_CALLS]read[ARGS]{\"path\":\"a[TOOL_CALLS]b\"}";
    const kept = try tool_mistral.rewrite(a, tag_in_str);
    defer a.free(kept);
    try std.testing.expectEqualStrings("<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a[TOOL_CALLS]b\"}}</tool_call>", kept);

    const arr_empty = "[TOOL_CALLS][{\"name\":\"ping\",\"arguments\":\"\"},{\"name\":\"go\",\"arguments\":{\"k\":7}}]";
    const rw_arr = try tool_mistral.rewrite(a, arr_empty);
    defer a.free(rw_arr);
    try std.testing.expectEqualStrings(
        "<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call><tool_call>{\"name\":\"go\",\"arguments\":{\"k\":7}}</tool_call>",
        rw_arr,
    );
}

test "mistral5 parity: official model-card min_p = 0.005 default helper and request resolution" {
    const a = std.testing.allocator;
    const m5_def = config_m5.samplingDefaults(.nemochonk);
    try std.testing.expectEqual(@as(f32, 1.0), m5_def.temperature);
    try std.testing.expectEqual(@as(f32, 1.0), m5_def.top_p);
    try std.testing.expectEqual(@as(f32, 0.005), m5_def.min_p);
    try std.testing.expectEqual(@as(f32, 0.005), config_m5.defaultMinP(.nemochonk));
    try std.testing.expectEqual(@as(f32, 0.0), config_m5.defaultMinP(.qwen35_hybrid));
    try std.testing.expectEqual(@as(f32, 0.0), config_m5.defaultMinP(null));

    const p_empty = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
    defer p_empty.deinit();
    try std.testing.expectEqual(@as(f32, 0.005), config_m5.resolveMinP(.nemochonk, p_empty.value.object));
    try std.testing.expectEqual(@as(f32, 0.0), config_m5.resolveMinP(.qwen2_dense, p_empty.value.object));

    const p_null = try std.json.parseFromSlice(std.json.Value, a, "{\"min_p\":null}", .{});
    defer p_null.deinit();
    try std.testing.expectEqual(@as(f32, 0.005), config_m5.resolveMinP(.nemochonk, p_null.value.object));

    const p_explicit = try std.json.parseFromSlice(std.json.Value, a, "{\"min_p\":0.02}", .{});
    defer p_explicit.deinit();
    try std.testing.expectEqual(@as(f32, 0.02), config_m5.resolveMinP(.nemochonk, p_explicit.value.object));

    const p_zero = try std.json.parseFromSlice(std.json.Value, a, "{\"min_p\":0}", .{});
    defer p_zero.deinit();
    try std.testing.expectEqual(@as(f32, 0.0), config_m5.resolveMinP(.nemochonk, p_zero.value.object));

    const p_oob = try std.json.parseFromSlice(std.json.Value, a, "{\"min_p\":1.5}", .{});
    defer p_oob.deinit();
    try std.testing.expectEqual(@as(f32, 0.005), config_m5.resolveMinP(.nemochonk, p_oob.value.object));
}

test "mistral5 parity: OOM unwind across config parse, Tekken load, and TOOL_CALLS serialize/rewrite" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            _ = try config_json.Methods.parseJson(alloc, nano_95b_params);
            _ = try config_json.Methods.parseJson(alloc, flash_422b_params);

            const tek =
                \\{"config":{"default_num_special_tokens":16,"default_vocab_size":20},
                \\"special_tokens":[{"rank":1,"token_str":"<s>"},{"rank":9,"token_str":"[TOOL_CALLS]"},{"rank":10,"token_str":"[ARGS]"}],
                \\"vocab":[{"rank":0,"token_bytes":"YQ=="},{"rank":1,"token_bytes":"Yg=="}]}
            ;
            var tok = try tok_tekken.loadTekkenJson(alloc, tek);
            defer tok.deinit();

            const req =
                \\{"tool_calls":[{"function":{"name":"read","arguments":{"p":"x","n":1}}}]}
            ;
            const parsed = try std.json.parseFromSlice(std.json.Value, alloc, req, .{});
            defer parsed.deinit();

            var strs: std.ArrayList([]u8) = .empty;
            defer {
                for (strs.items) |s| alloc.free(s);
                strs.deinit(alloc);
            }
            const msg = (try tool_mistral.formatAssistantMessageWithToolCalls(
                alloc,
                &strs,
                "Go:",
                parsed.value.object.get("tool_calls"),
            )).?;
            const rw = try tool_mistral.rewrite(alloc, msg);
            if (rw.ptr != msg.ptr) alloc.free(rw);
        }
    };
    var no_resize = std.testing.FailingAllocator.init(std.testing.allocator, .{ .resize_fail_index = 0 });
    try std.testing.checkAllAllocationFailures(no_resize.allocator(), Runner.run, .{});
}

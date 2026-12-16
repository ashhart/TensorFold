//! Inkling 2 Mini Base on host: config, EOS, names, production config admission and a scalar oracle (no Metal).
const std = @import("std");
const config = @import("config.zig");
const names = @import("names.zig");
const plan = @import("plan.zig");
const mini_base = @import("mini_base.zig");
const affine4_pack = @import("metal/affine4_pack.zig");
const admission = @import("metal/admission.zig");
const st = @import("core").safetensors;

const t = std.testing;
const mini_instruct_json = @embedFile("fixtures/mini_config.json");
const small_json = @embedFile("fixtures/config.json");

const CountSink = struct {
    total: usize = 0,
    vision: usize = 0,
    backbone: usize = 0,

    pub fn put(self: *@This(), name: []const u8, _: st.DType, _: []const u64) !void {
        self.total += 1;
        if (std.mem.startsWith(u8, name, "model.visual.")) {
            self.vision += 1;
        } else if (std.mem.startsWith(u8, name, "model.llm.")) {
            self.backbone += 1;
        }
    }
};

pub fn buildFlatBaseJson(a: std.mem.Allocator, model_type: []const u8, eos_field: []const u8, vision_field: []const u8, quant_field: []const u8) ![]u8 {
    return std.fmt.allocPrint(a,
        \\{{
        \\  "architectures": ["Inkling2LoopForCausalLM"],
        \\  "model_type": "{s}",
        \\  {s}
        \\  {s}
        \\  {s}
        \\  "model_max_length": 1048576,
        \\  "hidden_size": 2304,
        \\  "num_hidden_layers": 24,
        \\  "vocab_size": 201024,
        \\  "unpadded_vocab_size": 200058,
        \\  "num_attention_heads": 24,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "swa_num_attention_heads": 24,
        \\  "swa_num_key_value_heads": 8,
        \\  "swa_head_dim": 128,
        \\  "sliding_window_size": 1024,
        \\  "d_rel": 16,
        \\  "rel_extent": 1024,
        \\  "log_scaling_n_floor": 8192,
        \\  "log_scaling_alpha": 0.1,
        \\  "rms_norm_eps": 1e-06,
        \\  "use_value_norm_no_gamma": true,
        \\  "qk_l2_clip_threshold": 22.627416997969522,
        \\  "rel_l2_clip_threshold": 8.0,
        \\  "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
        \\  "sconv_kernel_size": 4,
        \\  "final_logit_softcapping": 30.0,
        \\  "n_layers_per_attn_res_block": 6,
        \\  "n_routed_experts": 128,
        \\  "num_experts_per_tok": 8,
        \\  "n_shared_experts": 0,
        \\  "intermediate_size": 1152,
        \\  "mlp_gate_softcap": 4.0,
        \\  "mlp_up_softcap": 25.0,
        \\  "route_scale": 8.0,
        \\  "use_gate_bias": true,
        \\  "tie_word_embeddings": false,
        \\  "loop_config": {{
        \\    "core_start": 6,
        \\    "core_end": 18,
        \\    "num_passes": 3,
        \\    "gate_rank": 64,
        \\    "is_varloop": false
        \\  }}
        \\}}
    , .{ model_type, eos_field, vision_field, quant_field });
}

fn expectBitwiseEqual(lhs: []const f32, rhs: []const f32) !void {
    try t.expectEqual(lhs.len, rhs.len);
    for (lhs, rhs) |x, y| {
        try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
}

fn hasBitwiseDifference(lhs: []const f32, rhs: []const f32) bool {
    if (lhs.len != rhs.len) return true;
    for (lhs, rhs) |x, y| {
        if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) return true;
    }
    return false;
}

test "inkling2 mini base: Instruct config, EOS, vision, and weight layout stay identical" {
    var why: config.Why = .{};
    const inst = try config.parse(t.allocator, mini_instruct_json, &why);
    try t.expectEqual(config.Variant.instruct, inst.variant);
    try t.expect(inst.has_vision);
    try t.expectEqual(@as(u32, 200006), inst.eos);
    try t.expectEqualSlices(u32, &.{200006}, inst.eosSlice());
    try admission.admitConfig(&inst);
    try t.expect(mini_base.visionAdmissionRefusal(&inst, true) == null);

    var prec: [24]plan.Precision = undefined;
    for (&prec, 0..) |*p, i| p.* = if (i < 20) .nvfp4 else .mxfp8;
    var sink: CountSink = .{};
    try names.all(&inst, &prec, .model, &sink);
    try t.expect(sink.backbone > 0);
    try t.expect(sink.vision > 0);

    const small = try config.parse(t.allocator, small_json, &why);
    try t.expectEqual(config.Variant.instruct, small.variant);
    try t.expect(small.has_vision);
    try t.expectEqual(@as(u32, 200006), small.eos);
}

test "inkling2 mini base: multimodal VLM Base and text-only CausalLM Base configs admit cleanly" {
    const a = t.allocator;
    var why: config.Why = .{};

    const vlm_base_json = try std.mem.replaceOwned(u8, a, mini_instruct_json, "\"eos_token_id\": 200006,", "\"eos_token_id\": 199999,");
    defer a.free(vlm_base_json);
    const vlm_base = try config.parse(a, vlm_base_json, &why);
    try t.expectEqual(config.Variant.base, vlm_base.variant);
    try t.expect(vlm_base.has_vision);
    try t.expectEqual(@as(u32, 199999), vlm_base.eos);
    try t.expectEqualSlices(u32, &.{199999}, vlm_base.eosSlice());
    try admission.admitConfig(&vlm_base);

    const vlm_arr_json = try std.mem.replaceOwned(u8, a, mini_instruct_json, "\"eos_token_id\": 200006,", "\"eos_token_id\": [199999, 199999, 200006],");
    defer a.free(vlm_arr_json);
    const vlm_arr = try config.parse(a, vlm_arr_json, &why);
    try t.expectEqual(config.Variant.base, vlm_arr.variant);
    try t.expectEqualSlices(u32, &.{ 199999, 200006 }, vlm_arr.eosSlice());

    const flat_nvfp4 = try buildFlatBaseJson(
        a,
        "inkling2_loop_text",
        "\"eos_token_id\": 199999,",
        "",
        "\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\"},",
    );
    defer a.free(flat_nvfp4);
    const base_nvfp4 = try config.parse(a, flat_nvfp4, &why);
    try t.expectEqual(config.Variant.base, base_nvfp4.variant);
    try t.expect(!base_nvfp4.has_vision);
    try t.expectEqual(@as(u32, 199999), base_nvfp4.eos);
    try t.expectEqual(config.Quant.modelopt_nvfp4, base_nvfp4.quant);
    try admission.admitConfig(&base_nvfp4);
    try t.expect(mini_base.visionAdmissionRefusal(&base_nvfp4, false) == null);
    try t.expect(mini_base.visionAdmissionRefusal(&base_nvfp4, true) != null);

    const flat_affine = try buildFlatBaseJson(
        a,
        "inkling2_loop",
        "\"eos_token_id\": [199999],",
        "\"vision_config\": null,",
        "\"quantization\": {\"mode\": \"affine\", \"bits\": 4, \"group_size\": 64},",
    );
    defer a.free(flat_affine);
    const base_affine = try config.parse(a, flat_affine, &why);
    try t.expectEqual(config.Variant.base, base_affine.variant);
    try t.expect(!base_affine.has_vision);
    try t.expectEqual(config.Quant.mlx_affine4, base_affine.quant);
    try admission.admitConfig(&base_affine);

    var prec: [24]plan.Precision = undefined;
    for (&prec, 0..) |*p, i| p.* = if (i < 20) .nvfp4 else .mxfp8;
    var inst_sink: CountSink = .{};
    const inst = try config.parse(a, mini_instruct_json, &why);
    try names.all(&inst, &prec, .model, &inst_sink);

    var base_sink: CountSink = .{};
    try names.all(&base_nvfp4, &prec, .model, &base_sink);
    try t.expectEqual(inst_sink.backbone, base_sink.backbone);
    try t.expectEqual(@as(usize, 0), base_sink.vision);
    try t.expectEqual(base_sink.backbone, base_sink.total);
}

test "inkling2 mini base: the scalar host oracle (synthetic weights, not Metal) agrees bitwise for Base and Instruct" {
    const a = t.allocator;
    var why: config.Why = .{};

    const inst = try config.parse(a, mini_instruct_json, &why);
    const vlm_base_json = try std.mem.replaceOwned(u8, a, mini_instruct_json, "\"eos_token_id\": 200006,", "\"eos_token_id\": 199999,");
    defer a.free(vlm_base_json);
    const vlm_base = try config.parse(a, vlm_base_json, &why);

    const flat_base_json = try buildFlatBaseJson(
        a,
        "inkling2_loop_text",
        "\"eos_token_id\": 199999,",
        "",
        "\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\"},",
    );
    defer a.free(flat_base_json);
    const text_base = try config.parse(a, flat_base_json, &why);

    for ([_]u32{ 1, 42, 1024, 199998 }) |tok| {
        var r_inst = try mini_base.evalSharedForwardContract(a, &inst, tok, 64, 96, .{});
        defer r_inst.deinit(a);
        var r_vlm = try mini_base.evalSharedForwardContract(a, &vlm_base, tok, 64, 96, .{});
        defer r_vlm.deinit(a);
        var r_text = try mini_base.evalSharedForwardContract(a, &text_base, tok, 64, 96, .{});
        defer r_text.deinit(a);

        try t.expectEqual(@as(u32, 48), r_inst.visit_count);
        try t.expectEqual(r_inst.visit_count, r_vlm.visit_count);
        try t.expectEqual(r_inst.visit_count, r_text.visit_count);
        try expectBitwiseEqual(r_inst.hidden, r_vlm.hidden);
        try expectBitwiseEqual(r_inst.hidden, r_text.hidden);
        try expectBitwiseEqual(r_inst.logits, r_vlm.logits);
        try expectBitwiseEqual(r_inst.logits, r_text.logits);
        try t.expectEqual(r_inst.argmax_token, r_vlm.argmax_token);
        try t.expectEqual(r_inst.argmax_token, r_text.argmax_token);
    }
}

test "inkling2 mini base: EOS stop isolation, oracle faults and production admitConfig refusals" {
    const a = t.allocator;
    var why: config.Why = .{};

    const inst = try config.parse(a, mini_instruct_json, &why);
    const flat_base_json = try buildFlatBaseJson(
        a,
        "inkling2_loop_text",
        "\"eos_token_id\": 199999,",
        "",
        "\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\"},",
    );
    defer a.free(flat_base_json);
    const base = try config.parse(a, flat_base_json, &why);

    const end_msg: u32 = 200010;
    try t.expect(mini_base.shouldStopOnToken(&base, 199999, end_msg, false));
    try t.expect(!mini_base.shouldStopOnToken(&base, 200006, end_msg, false));
    try t.expect(!mini_base.shouldStopOnToken(&base, end_msg, end_msg, false));
    try t.expect(mini_base.shouldStopOnToken(&inst, 200006, end_msg, false));
    try t.expect(mini_base.shouldStopOnToken(&inst, end_msg, end_msg, false));

    try t.expect(mini_base.shouldStopOnToken(&base, end_msg, end_msg, true));

    var good = try mini_base.evalSharedForwardContract(a, &base, 42, 64, 96, .{});
    defer good.deinit(a);
    var bad_pass = try mini_base.evalSharedForwardContract(a, &base, 42, 64, 96, .{ .override_passes = 2 });
    defer bad_pass.deinit(a);
    try t.expect(bad_pass.visit_count != good.visit_count);
    try t.expect(hasBitwiseDifference(good.logits, bad_pass.logits));

    var mutated_pass = base;
    mutated_pass.text.loop.?.passes = 2;
    try t.expectError(error.UnsupportedInkling2Loop, admission.admitConfig(&mutated_pass));

    var bad_cap = try mini_base.evalSharedForwardContract(a, &base, 42, 64, 96, .{ .override_logit_cap = 20.0 });
    defer bad_cap.deinit(a);
    try t.expect(hasBitwiseDifference(good.logits, bad_cap.logits));

    var mutated_cap = base;
    mutated_cap.text.logit_cap = 20.0;
    try t.expectError(error.UnsupportedInkling2Constants, admission.admitConfig(&mutated_cap));

    const empty_eos = try buildFlatBaseJson(a, "inkling2_loop_text", "\"eos_token_id\": [],", "", "");
    defer a.free(empty_eos);
    try t.expectError(error.BadConfig, config.parse(a, empty_eos, &why));

    const oob_eos = try buildFlatBaseJson(a, "inkling2_loop_text", "\"eos_token_id\": [199999, 250000],", "", "");
    defer a.free(oob_eos);
    try t.expectError(error.BadConfig, config.parse(a, oob_eos, &why));

    const str_eos = try buildFlatBaseJson(a, "inkling2_loop_text", "\"eos_token_id\": \"199999\",", "", "");
    defer a.free(str_eos);
    try t.expectError(error.BadConfig, config.parse(a, str_eos, &why));

    const too_many_eos = try buildFlatBaseJson(a, "inkling2_loop_text", "\"eos_token_id\": [1,2,3,4,5],", "", "");
    defer a.free(too_many_eos);
    try t.expectError(error.BadConfig, config.parse(a, too_many_eos, &why));

    const no_loop_causal = try std.mem.replaceOwned(u8, a, flat_base_json, "\"loop_config\":", "\"unused_loop\":");
    defer a.free(no_loop_causal);
    try t.expectError(error.BadConfig, config.parse(a, no_loop_causal, &why));

    var fake_idx = affine4_pack.HeaderIndex.init(a);
    defer fake_idx.deinit();
    try fake_idx.map.put(fake_idx.arena.allocator(), "model.vision_tower.embeddings.cls_token", .{ .dtype = .bf16, .rank = 1, .bytes = 2048 });
    var prec: [24]plan.Precision = undefined;
    for (&prec, 0..) |*p, i| p.* = if (i < 20) .nvfp4 else .mxfp8;
    const wp = try plan.build(&base.text, &prec);
    var affine_base = base;
    affine_base.quant = .mlx_affine4;
    try t.expectError(error.UnexpectedVisionWeights, affine4_pack.admitHeaders(&fake_idx, &affine_base, &wp));
}

//! Ling-3.3-flash official DSpark draft model (LingV3ForCausalLMDSparkMLA) config parser and validator.
const std = @import("std");
const cfg = @import("config.zig");

pub const max_layers: usize = 8;
pub const max_taps: usize = 8;
pub const max_block: usize = 16;

pub const Config = struct {
    layers: u32 = 3,
    hidden: u32 = 4096,
    vocab: u32 = 157184,
    target_layers: u32 = 72,
    heads: u32 = 64,
    q_lora: u32 = 1536,
    kv_lora: u32 = 512,
    qk_nope: u32 = 128,
    qk_rope: u32 = 64,
    v_dim: u32 = 128,
    experts: u32 = 128,
    topk: u32 = 4,
    moe_inter: u32 = 1280,
    shared_inter: u32 = 1280,
    n_group: u32 = 8,
    topk_group: u32 = 4,
    routed_scale: f32 = 2.5,
    block: u32 = 5,
    mask: u32 = 156894,
    window: u32 = 2048,
    markov_rank: u32 = 256,
    conf_with_markov: bool = true,
    namespaced: bool = true,
    eps: f32 = 1e-6,
    theta: f64 = 20_000_000.0,
    mrope_section: [3]u32 = .{ 12, 10, 10 },
    taps: [max_taps]u32 = .{ 55, 63, 71, 0, 0, 0, 0, 0 },
    tap_count: u32 = 3,

    pub fn tapIds(c: *const Config) []const u32 {
        return c.taps[0..c.tap_count];
    }
    pub fn tapWidth(c: *const Config) u32 {
        return c.hidden * c.tap_count;
    }
    pub fn qkDim(c: *const Config) u32 {
        return c.qk_nope + c.qk_rope;
    }
    pub fn qWidth(c: *const Config) u32 {
        return c.heads * c.qkDim();
    }
    pub fn kvWidth(c: *const Config) u32 {
        return c.kv_lora + c.qk_rope;
    }
    pub fn outWidth(c: *const Config) u32 {
        return c.heads * c.v_dim;
    }
    pub fn kvbWidth(c: *const Config) u32 {
        return c.heads * (c.qk_nope + c.v_dim);
    }
    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }
    pub fn depth(c: *const Config) u32 {
        // Ling-3.3 DSpark sets sample_from_anchor=true: all `block` query rows propose drafts.
        return c.block;
    }
    pub fn smScale(c: *const Config) f32 {
        return @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c.qkDim()))));
    }
};

fn obj(v: std.json.Value) !std.json.ObjectMap {
    return if (v == .object) v.object else error.BadDSparkConfig;
}

fn uintOpt(o: std.json.ObjectMap, k: []const u8) !?u32 {
    const v = o.get(k) orelse return null;
    if (v == .null) return null;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.BadDSparkConfig;
    return @intCast(v.integer);
}

fn uintReq(o: std.json.ObjectMap, k: []const u8) !u32 {
    return (try uintOpt(o, k)) orelse error.BadDSparkConfig;
}

fn numOpt(o: std.json.ObjectMap, k: []const u8) !?f64 {
    const v = o.get(k) orelse return null;
    if (v == .null) return null;
    const out: f64 = switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |n| n,
        else => return error.BadDSparkConfig,
    };
    return if (std.math.isFinite(out)) out else error.BadDSparkConfig;
}

fn boolOpt(o: std.json.ObjectMap, k: []const u8) !?bool {
    const v = o.get(k) orelse return null;
    if (v == .null) return null;
    if (v != .bool) return error.BadDSparkConfig;
    return v.bool;
}

/// Returns true when `raw` JSON contains a `"dspark_config"` object.
pub fn isDSparkConfig(gpa: std.mem.Allocator, raw: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const dc = parsed.value.object.get("dspark_config") orelse return false;
    return dc == .object;
}

/// Parse and validate a LingV3ForCausalLMDSparkMLA config.json against a Ling target config.
pub fn parse(gpa: std.mem.Allocator, raw: []const u8, target: *const cfg.Config) !Config {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch return error.BadDSparkConfig;
    defer parsed.deinit();
    const root = try obj(parsed.value);
    const ds = try obj(root.get("dspark_config") orelse return error.BadDSparkConfig);
    const tc = if (root.get("text_config")) |v| try obj(v) else root;

    const arch = ds.get("architectures") orelse return error.BadDSparkConfig;
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "LingV3ForCausalLMDSparkMLA"))
    {
        return error.UnsupportedDSpark;
    }

    if (ds.get("attention_type")) |at| {
        if (at != .string or !std.mem.eql(u8, at.string, "mla")) return error.UnsupportedDSpark;
    }
    if (ds.get("markov_head_type")) |mh| {
        if (mh != .string or !std.mem.eql(u8, mh.string, "vanilla")) return error.UnsupportedDSpark;
    }
    if (ds.get("quantization_config")) |qc| {
        if (qc != .null) return error.UnsupportedDSpark;
    }

    var c = Config{
        .layers = try uintReq(ds, "num_hidden_layers"),
        .hidden = (try uintOpt(ds, "hidden_size")) orelse (try uintOpt(tc, "hidden_size")) orelse target.hidden,
        .vocab = (try uintOpt(ds, "vocab_size")) orelse (try uintOpt(tc, "vocab_size")) orelse target.vocab,
        .target_layers = (try uintOpt(ds, "num_target_layers")) orelse target.layers,
        .heads = (try uintOpt(ds, "num_attention_heads")) orelse target.mla_heads,
        .q_lora = (try uintOpt(ds, "q_lora_rank")) orelse target.q_lora,
        .kv_lora = (try uintOpt(ds, "kv_lora_rank")) orelse target.kv_lora,
        .qk_nope = (try uintOpt(ds, "qk_nope_head_dim")) orelse target.nope,
        .qk_rope = (try uintOpt(ds, "qk_rope_head_dim")) orelse target.rope_dim,
        .v_dim = (try uintOpt(ds, "v_head_dim")) orelse target.v_dim,
        .experts = try uintReq(ds, "num_experts"),
        .topk = try uintReq(ds, "num_experts_per_tok"),
        .moe_inter = (try uintOpt(ds, "moe_intermediate_size")) orelse (try uintOpt(tc, "moe_intermediate_size")) orelse target.moe_inter,
        .shared_inter = (try uintOpt(ds, "moe_shared_expert_intermediate_size")) orelse (try uintOpt(tc, "moe_shared_expert_intermediate_size")) orelse target.shared_inter,
        .n_group = (try uintOpt(ds, "n_group")) orelse (try uintOpt(tc, "n_group")) orelse target.n_group,
        .topk_group = (try uintOpt(ds, "topk_group")) orelse (try uintOpt(tc, "topk_group")) orelse target.topk_group,
        .routed_scale = @floatCast((try numOpt(ds, "routed_scaling_factor")) orelse (try numOpt(tc, "routed_scaling_factor")) orelse target.routed_scale),
        .block = try uintReq(ds, "block_size"),
        .mask = try uintReq(ds, "mask_token_id"),
        .window = (try uintOpt(ds, "swa_window_size")) orelse 2048,
        .markov_rank = try uintReq(ds, "markov_rank"),
        .conf_with_markov = (try boolOpt(ds, "confidence_head_with_markov")) orelse true,
        .eps = @floatCast((try numOpt(ds, "rms_norm_eps")) orelse (try numOpt(tc, "rms_norm_eps")) orelse target.eps),
        .theta = (try numOpt(ds, "rope_theta")) orelse (try numOpt(tc, "rope_theta")) orelse target.rope_theta,
        .mrope_section = target.mrope_section,
    };

    if (root.get("dspark_bundle_format")) |bf| {
        c.namespaced = (bf == .string and std.mem.eql(u8, bf.string, "namespaced_safetensors"));
    } else {
        c.namespaced = false;
    }

    const taps_val = ds.get("target_layer_ids") orelse return error.BadDSparkConfig;
    if (taps_val != .array or taps_val.array.items.len == 0 or taps_val.array.items.len > max_taps) {
        return error.BadDSparkConfig;
    }
    c.tap_count = @intCast(taps_val.array.items.len);
    for (taps_val.array.items, 0..) |tv, i| {
        if (tv != .integer or tv.integer < 0 or tv.integer >= target.layers) return error.DraftForAnotherTarget;
        const tid: u32 = @intCast(tv.integer);
        for (c.taps[0..i]) |prev| if (prev == tid) return error.BadDSparkConfig;
        c.taps[i] = tid;
    }

    if (c.hidden != target.hidden or c.vocab != target.vocab or c.target_layers != target.layers) {
        return error.DraftForAnotherTarget;
    }
    if (c.layers == 0 or c.layers > max_layers or c.block == 0 or c.block > max_block) return error.UnsupportedDSpark;
    if (c.mask >= c.vocab or c.window == 0) return error.BadDSparkConfig;
    if (c.kv_lora != 512 or c.qk_nope != 128 or c.qk_rope != 64 or c.v_dim != 128) return error.UnsupportedDSpark;
    if (c.markov_rank != 256) return error.UnsupportedDSpark;
    if (c.experts == 0 or c.experts > 512 or c.topk == 0 or c.topk > c.experts) return error.UnsupportedDSpark;
    if (c.n_group == 0 or c.experts % c.n_group != 0 or c.topk_group == 0 or c.topk_group > c.n_group) return error.BadDSparkConfig;
    if ((c.hidden & 255) != 0 or (c.q_lora & 255) != 0 or (c.moe_inter & 255) != 0) return error.UnsupportedDSpark;
    if (c.heads == 0 or (c.heads & 7) != 0) return error.UnsupportedDSpark;

    return c;
}

test "parse valid Ling-3.3-flash-dspark config" {
    const a = std.testing.allocator;
    const target_json = @embedFile("fixtures/config.json");
    var why: cfg.Why = .{};
    const target = try cfg.parse(a, target_json, &why);

    const ds_json =
        \\{
        \\  "dspark_bundle_format": "namespaced_safetensors",
        \\  "dspark_bundle_version": 1,
        \\  "text_config": {
        \\    "hidden_size": 4096,
        \\    "vocab_size": 157184,
        \\    "moe_intermediate_size": 1280,
        \\    "moe_shared_expert_intermediate_size": 1280,
        \\    "n_group": 8,
        \\    "topk_group": 4,
        \\    "routed_scaling_factor": 2.5,
        \\    "rope_theta": 20000000,
        \\    "rms_norm_eps": 1e-6
        \\  },
        \\  "dspark_config": {
        \\    "architectures": ["LingV3ForCausalLMDSparkMLA"],
        \\    "attention_type": "mla",
        \\    "num_hidden_layers": 3,
        \\    "num_attention_heads": 64,
        \\    "num_target_layers": 72,
        \\    "target_layer_ids": [55, 63, 71],
        \\    "block_size": 5,
        \\    "mask_token_id": 156894,
        \\    "markov_rank": 256,
        \\    "markov_head_type": "vanilla",
        \\    "confidence_head_with_markov": true,
        \\    "quantization_config": null,
        \\    "swa_window_size": 2048,
        \\    "num_experts": 128,
        \\    "num_experts_per_tok": 4,
        \\    "q_lora_rank": 1536,
        \\    "kv_lora_rank": 512,
        \\    "qk_nope_head_dim": 128,
        \\    "qk_rope_head_dim": 64,
        \\    "v_head_dim": 128
        \\  }
        \\}
    ;
    try std.testing.expect(isDSparkConfig(a, ds_json));
    const c = try parse(a, ds_json, &target);
    try std.testing.expectEqual(@as(u32, 3), c.layers);
    try std.testing.expectEqual(@as(u32, 5), c.block);
    try std.testing.expectEqual(@as(u32, 5), c.depth());
    try std.testing.expectEqual(@as(u32, 128), c.experts);
    try std.testing.expectEqual(@as(u32, 4), c.topk);
    try std.testing.expectEqual(@as(u32, 2048), c.window);
    try std.testing.expectEqual(@as(u32, 2176), c.ring());
    try std.testing.expectEqualSlices(u32, &.{ 55, 63, 71 }, c.tapIds());
    try std.testing.expect(c.namespaced);
}

test "reject malformed or mismatched DSpark config" {
    const a = std.testing.allocator;
    const target_json = @embedFile("fixtures/config.json");
    var why: cfg.Why = .{};
    const target = try cfg.parse(a, target_json, &why);

    const bad_taps =
        \\{"dspark_config":{"architectures":["LingV3ForCausalLMDSparkMLA"],"num_hidden_layers":3,"target_layer_ids":[55,63,99],"block_size":5,"mask_token_id":156894,"markov_rank":256,"num_experts":128,"num_experts_per_tok":4}}
    ;
    try std.testing.expectError(error.DraftForAnotherTarget, parse(a, bad_taps, &target));

    const bad_rank =
        \\{"dspark_config":{"architectures":["LingV3ForCausalLMDSparkMLA"],"num_hidden_layers":3,"target_layer_ids":[55,63,71],"block_size":5,"mask_token_id":156894,"markov_rank":128,"num_experts":128,"num_experts_per_tok":4}}
    ;
    try std.testing.expectError(error.UnsupportedDSpark, parse(a, bad_rank, &target));

    const bad_hidden =
        \\{"dspark_config":{"architectures":["LingV3ForCausalLMDSparkMLA"],"hidden_size":2048,"num_hidden_layers":3,"target_layer_ids":[55,63,71],"block_size":5,"mask_token_id":156894,"markov_rank":256,"num_experts":128,"num_experts_per_tok":4}}
    ;
    try std.testing.expectError(error.DraftForAnotherTarget, parse(a, bad_hidden, &target));

    const bad_vocab =
        \\{"dspark_config":{"architectures":["LingV3ForCausalLMDSparkMLA"],"vocab_size":128000,"num_hidden_layers":3,"target_layer_ids":[55,63,71],"block_size":5,"mask_token_id":10,"markov_rank":256,"num_experts":128,"num_experts_per_tok":4}}
    ;
    try std.testing.expectError(error.DraftForAnotherTarget, parse(a, bad_vocab, &target));

    const bad_target_layers =
        \\{"dspark_config":{"architectures":["LingV3ForCausalLMDSparkMLA"],"num_target_layers":64,"num_hidden_layers":3,"target_layer_ids":[55,63,71],"block_size":5,"mask_token_id":156894,"markov_rank":256,"num_experts":128,"num_experts_per_tok":4}}
    ;
    try std.testing.expectError(error.DraftForAnotherTarget, parse(a, bad_target_layers, &target));

    const dup_taps =
        \\{"dspark_config":{"architectures":["LingV3ForCausalLMDSparkMLA"],"num_hidden_layers":3,"target_layer_ids":[55,55,71],"block_size":5,"mask_token_id":156894,"markov_rank":256,"num_experts":128,"num_experts_per_tok":4}}
    ;
    try std.testing.expectError(error.BadDSparkConfig, parse(a, dup_taps, &target));

    const quant_ds =
        \\{"dspark_config":{"architectures":["LingV3ForCausalLMDSparkMLA"],"quantization_config":{"quant_method":"fp8"},"num_hidden_layers":3,"target_layer_ids":[55,63,71],"block_size":5,"mask_token_id":156894,"markov_rank":256,"num_experts":128,"num_experts_per_tok":4}}
    ;
    try std.testing.expectError(error.UnsupportedDSpark, parse(a, quant_ds, &target));
}

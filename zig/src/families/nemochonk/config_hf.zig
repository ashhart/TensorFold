//! NemoChonk config from a Transformers `config.json` (`text_config`), as EXL3 quants ship it, into `Config`.
const std = @import("std");
const config = @import("config.zig");

const Config = config.Config;
const Obj = std.json.ObjectMap;

/// True when `bytes` is a Transformers NemoChonk config: `model_type` "nemochonk" and a `text_config` object.
pub fn isHfConfig(bytes: []const u8) bool {
    return std.mem.indexOf(u8, bytes, "\"text_config\"") != null and
        std.mem.indexOf(u8, bytes, "\"nemochonk_text\"") != null;
}

fn int(o: Obj, key: []const u8) !u32 {
    const v = o.get(key) orelse return error.BadNemochonkConfig;
    if (v != .integer or v.integer < 0) return error.BadNemochonkConfig;
    return std.math.cast(u32, v.integer) orelse error.BadNemochonkConfig;
}

fn float(o: Obj, key: []const u8, default: f32) !f32 {
    const v = o.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        .null => default,
        else => error.BadNemochonkConfig,
    };
}

fn boolean(o: Obj, key: []const u8, default: bool) !bool {
    const v = o.get(key) orelse return default;
    if (v != .bool) return error.BadNemochonkConfig;
    return v.bool;
}

fn string(o: Obj, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// Parse a Transformers `config.json`: the text model's keys are renamed to `params.json`'s, then `config.parse` runs.
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadNemochonkConfig;
    const tv = parsed.value.object.get("text_config") orelse return error.BadNemochonkConfig;
    if (tv != .object) return error.BadNemochonkConfig;
    const t = tv.object;
    const mt = string(t, "model_type") orelse return error.BadNemochonkConfig;
    if (!std.mem.eql(u8, mt, "nemochonk_text")) return error.BadNemochonkConfig;
    const pattern = string(t, "hybrid_layer_pattern") orelse return error.BadNemochonkConfig;
    if (try int(t, "gdp_n_v_heads") != try int(t, "gdp_n_qk_heads")) return error.BadNemochonkConfig;
    if (!std.mem.eql(u8, string(t, "ffn_type") orelse "", "squared_relu")) return error.UnsupportedNemochonkFfn;
    const bias_space = string(t, "moe_router_bias_space") orelse "score";
    if (!std.mem.eql(u8, bias_space, "score") and !std.mem.eql(u8, bias_space, "logit")) return error.BadNemochonkConfig;

    // One `params.json` document with the same values, so the block pattern and its checks stay in one parser.
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const w = &out.writer;
    try w.print(
        \\{{"dim":{d},"n_layers":{d},"head_dim":{d},"hidden_dim":{d},"n_heads":{d},"n_kv_heads":{d},
        \\"norm_eps":{e},"vocab_size":{d},"max_position_embeddings":{d},"squared_relu_tanh_clamp_scale":{e},
        \\"unemb_logits_in_fp32":{},"hybrid_layer_pattern":"{s}",
    , .{
        try int(t, "hidden_size"),                    pattern.len,
        try int(t, "head_dim"),                       try int(t, "intermediate_size"),
        try int(t, "num_attention_heads"),            try int(t, "num_key_value_heads"),
        try float(t, "rms_norm_eps", 1e-5),           try int(t, "vocab_size"),
        try int(t, "max_position_embeddings"),        try float(t, "squared_relu_tanh_clamp_scale", 16.0),
        try boolean(t, "unemb_logits_in_fp32", true), pattern,
    });
    try w.print(
        \\"gdp":{{"n_qk_heads":{d},"n_v_heads":{d},"qk_head_dim":{d},"v_head_dim":{d},"conv_kernel_size":{d},
        \\"num_householder":{d},"decay_lower_bound":{e}}},
    , .{
        try int(t, "gdp_n_qk_heads"),                 try int(t, "gdp_n_v_heads"),
        try int(t, "gdp_qk_head_dim"),                try int(t, "gdp_v_head_dim"),
        try int(t, "gdp_conv_kernel_size"),           try int(t, "gdp_num_householder"),
        try float(t, "gdp_decay_lower_bound", -1e30),
    });
    try w.print(
        \\"residual":{{"wide_residual":{{"num_residuals":{d},"retention":{{"max_forget":{e}}}}}}},
        \\"moe":{{"num_experts":{d},"num_experts_per_tok":{d},"routed_scale":{e},"expert_hidden_dim":{d},
        \\"num_shared_experts":{d},"expert_latent_dim":{d},"shortcut_moe_pos1":{},"router_bias_space":"{s}"}},
        \\"dsa":{{"topk":{d},"n_heads":{d},"head_dim":{d},"norm_eps":{e}}}
    , .{
        try int(t, "wide_residual_num_streams"),   try float(t, "wide_residual_max_forget", 0.1),
        try int(t, "moe_num_experts"),             try int(t, "moe_num_experts_per_tok"),
        try float(t, "moe_routed_scale", 3.16),    try int(t, "moe_expert_hidden_dim"),
        try int(t, "moe_num_shared_experts"),      try int(t, "moe_expert_latent_dim"),
        try boolean(t, "moe_shortcut_pos1", true), bias_space,
        try int(t, "dsa_topk"),                    try int(t, "dsa_n_heads"),
        try int(t, "dsa_head_dim"),                try float(t, "dsa_norm_eps", 1e-6),
    });
    if (t.get("mtp_num_hidden_layers")) |_| if (try int(t, "mtp_num_hidden_layers") > 0) try w.print(
        \\,"mtp":{{"n_layers":{d},"depth":{d},"is_moe":{},"shortcut_moe":{},
        \\"dsa":{{"topk":{d},"n_heads":{d},"head_dim":{d},"norm_eps":{e}}}}}
    , .{
        try int(t, "mtp_num_hidden_layers"), try int(t, "mtp_depth"),
        try boolean(t, "mtp_is_moe", true),  try boolean(t, "mtp_shortcut_moe", false),
        try int(t, "mtp_dsa_topk"),          try int(t, "mtp_dsa_n_heads"),
        try int(t, "mtp_dsa_head_dim"),      try float(t, "mtp_dsa_norm_eps", 1e-6),
    });
    try w.writeAll("}");
    var c = try config.parse(gpa, out.written());
    if (c.num_blocks != try int(t, "num_hidden_layers")) return error.BadNemochonkConfig;
    c.router_bias_on_logits = std.mem.eql(u8, bias_space, "logit");
    return c;
}

/// `dir`'s configuration: `params.json` when present (the release), else `config.json` (an EXL3 quant).
pub fn loadFromDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const params = try std.fs.path.join(gpa, &.{ dir, "params.json" });
    defer gpa.free(params);
    if (std.Io.Dir.cwd().access(io, params, .{})) |_| {
        return Config.loadFromDir(gpa, io, dir);
    } else |_| {}
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 * 1024 * 1024));
    defer gpa.free(bytes);
    return parse(gpa, bytes);
}

/// A copy of the 3.12 bpw quant's `text_config`, for this family's host tests.
pub const sample_for_tests = sample;
const sample =
    \\{"architectures":["NemoChonkForConditionalGeneration"],"model_type":"nemochonk","text_config":{
    \\"dsa_head_dim":128,"dsa_n_heads":4,"dsa_norm_eps":1e-06,"dsa_topk":2048,"ffn_type":"squared_relu",
    \\"gdp_conv_kernel_size":4,"gdp_decay_lower_bound":null,"gdp_n_qk_heads":24,"gdp_n_v_heads":24,
    \\"gdp_num_householder":3,"gdp_qk_head_dim":128,"gdp_v_head_dim":64,"head_dim":256,"hidden_size":3072,
    \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    \\"intermediate_size":12288,"max_position_embeddings":1048576,"model_type":"nemochonk_text",
    \\"moe_expert_hidden_dim":4096,"moe_expert_latent_dim":768,"moe_num_experts":512,"moe_num_experts_per_tok":10,
    \\"moe_num_shared_experts":1,"moe_routed_scale":3.16,"moe_router_bias_space":"score","moe_shortcut_pos1":true,
    \\"mtp_depth":3,"mtp_dsa_head_dim":128,"mtp_dsa_n_heads":4,"mtp_dsa_norm_eps":1e-06,"mtp_dsa_topk":2048,
    \\"mtp_is_moe":true,"mtp_num_hidden_layers":1,"mtp_shortcut_moe":true,"num_attention_heads":16,
    \\"num_hidden_layers":40,"num_key_value_heads":1,"rms_norm_eps":1e-05,"squared_relu_tanh_clamp_scale":16.0,
    \\"unemb_logits_in_fp32":true,"vocab_size":262144,"wide_residual_max_forget":0.1,"wide_residual_num_streams":3}}
;

test "NemoChonk HIP config: the EXL3 quant's config.json gives params.json's blocks and dimensions" {
    try std.testing.expect(isHfConfig(sample));
    const c = try parse(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(u32, 40), c.num_blocks);
    try std.testing.expectEqual(@as(u32, 72), c.sublayers);
    try std.testing.expectEqual(@as(u32, 32), c.num_gdp);
    try std.testing.expectEqual(@as(u32, 8), c.num_dsa);
    try std.testing.expectEqual(@as(u32, 28), c.num_moe);
    try std.testing.expectEqual(@as(u32, 4), c.num_dense_ffn);
    try std.testing.expectEqual(@as(u32, 16896), c.gdpQDim() + c.gdpKDim() + c.gdpVDim());
    try std.testing.expectEqual(@as(u32, 4), c.ix_heads);
    try std.testing.expectEqual(@as(u32, 128), c.ix_dim);
    try std.testing.expectEqual(@as(f32, -1e30), c.gdp_decay_lower_bound);
    try std.testing.expect(!c.router_bias_on_logits);
    try std.testing.expect(c.fp8_kv_cache); // absent from config.json: params.json's default stays
    try std.testing.expect(c.mtp != null and c.mtp.?.shortcut_moe and c.mtp.?.depth == 3);
    try std.testing.expectEqual(config.MixerKind.dsa, c.blocks()[3].mixer);
    try std.testing.expectEqual(config.FfnKind.moe, c.blocks()[3].ffn);
}

test "NemoChonk HIP config: refusals for another FFN, unequal GDP heads and a wrong block count" {
    const a = std.testing.allocator;
    const swaps = [_][2][]const u8{
        .{ "\"squared_relu\"", "\"silu\"" },
        .{ "\"gdp_n_v_heads\":24", "\"gdp_n_v_heads\":12" },
        .{ "\"num_hidden_layers\":40", "\"num_hidden_layers\":72" },
        .{ "\"model_type\":\"nemochonk_text\"", "\"model_type\":\"other\"" },
    };
    for (swaps) |s| {
        const bad = try std.mem.replaceOwned(u8, a, sample, s[0], s[1]);
        defer a.free(bad);
        try std.testing.expect(std.meta.isError(parse(a, bad)));
    }
}

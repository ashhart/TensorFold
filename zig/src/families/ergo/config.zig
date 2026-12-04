//! Amazon-FMR/Ergo (`model_type == "ergo"`, `ErgoForCausalLM`) architecture config & DSpark draft metadata.
const std = @import("std");

pub const model_type: []const u8 = "ergo";
pub const architecture: []const u8 = "ErgoForCausalLM";
pub const default_rms_norm_eps: f32 = 1e-12;
pub const default_rope_theta: f32 = 1_000_000.0;
pub const default_routed_scaling_factor: f64 = 2.8284271247461903;

/// Companion `Amazon-FMR/Ergo-dspark` speculative draft model metadata.
pub const DSparkConfig = struct {
    num_layers: u32 = 5,
    block_size: u32 = 8,
    mask_token_id: u32 = 4,
    rms_norm_eps: f32 = default_rms_norm_eps,
    markov_rank: u32 = 256,
    target_layer_ids: [5]u32 = .{ 1, 16, 31, 46, 61 },

    pub fn isTapLayer(self: DSparkConfig, layer: u32) bool {
        for (self.target_layer_ids) |id| {
            if (id == layer) return true;
        }
        return false;
    }
};

/// Parsed `config.json` metadata for Amazon-FMR/Ergo (`1.1T` total / `55B` active MoE, 1M context).
pub const Config = struct {
    num_hidden_layers: u32 = 64,
    hidden_size: u32 = 8192,
    vocab_size: u32 = 262144,
    max_position_embeddings: u32 = 1048576,
    num_attention_heads: u32 = 64,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 128,
    sliding_window: u32 = 512,
    local_layer_period: u32 = 4,
    rope_theta: f32 = default_rope_theta,
    global_attention_scale: f32 = 1.0,
    rms_norm_eps: f32 = default_rms_norm_eps,
    dense_intermediate_size: u32 = 32768,
    num_dense_blocks: u32 = 1,
    moe_expert_output_rms_norm: bool = true,
    num_experts: u32 = 256,
    top_k: u32 = 8,
    moe_intermediate_size: u32 = 4096,
    shared_intermediate_size: u32 = 8192,
    routed_scaling_factor: f32 = @floatCast(default_routed_scaling_factor),
    bos_token_id: u32 = 2,
    pad_token_id: u32 = 0,
    eos_token_ids: [2]u32 = .{ 1, 248 },
    dspark: DSparkConfig = .{},

    /// Uses the configured interval of global layers; other layers use local attention.
    pub fn isLocalLayer(self: Config, layer: u32) bool {
        return ((layer + 1) % self.local_layer_period) != 0;
    }

    pub fn isGlobalLayer(self: Config, layer: u32) bool {
        return !self.isLocalLayer(layer);
    }

    /// Layers before num_dense_blocks use the dense FFN; later layers use routed experts.
    pub fn isMoeLayer(self: Config, layer: u32) bool {
        return layer >= self.num_dense_blocks;
    }

    pub fn localLayerCount(self: Config) u32 {
        var n: u32 = 0;
        for (0..self.num_hidden_layers) |l| {
            if (self.isLocalLayer(@intCast(l))) n += 1;
        }
        return n;
    }

    pub fn globalLayerCount(self: Config) u32 {
        return self.num_hidden_layers - self.localLayerCount();
    }

    pub fn validate(self: Config) !void {
        if (self.num_experts == 0 or self.num_experts > 256) return Required.bad("num_experts");
        if (self.num_hidden_layers == 0 or self.num_hidden_layers > 128) return Required.bad("num_hidden_layers");
        if (self.num_dense_blocks > self.num_hidden_layers) return Required.bad("num_dense_blocks");
        if (!self.moe_expert_output_rms_norm) return Required.bad("moe_expert_output_rms_norm");
        if (self.hidden_size == 0 or (self.hidden_size % 128) != 0) return error.BadConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or (self.num_attention_heads % self.num_key_value_heads) != 0) return error.BadConfig;
        if (self.head_dim == 0 or (self.head_dim % 2) != 0) return error.BadConfig;
        if (self.local_layer_period == 0 or self.sliding_window == 0) return error.BadConfig;
        if (self.rms_norm_eps <= 0.0 or !std.math.isFinite(self.rms_norm_eps)) return error.BadConfig;
        if (self.top_k == 0 or self.top_k > self.num_experts or self.top_k > 32) return error.BadConfig;
        if (self.moe_intermediate_size == 0 or (self.moe_intermediate_size % 128) != 0) return error.BadConfig;
    }

    /// Parses `config.json` for `model_type == "ergo"` and `architectures` containing `"ErgoForCausalLM"`.
    pub fn parse(gpa: std.mem.Allocator, json_bytes: []const u8) !Config {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch return error.BadConfig;
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadConfig;
        const o = parsed.value.object;
        const model_type_value = o.get("model_type") orelse return Required.bad("model_type");
        if (model_type_value != .string) return Required.bad("model_type");
        const mt = if (o.get("model_type")) |v| (if (v == .string) v.string else "") else "";
        if (!std.mem.eql(u8, mt, model_type)) return error.NotErgo;
        if (o.get("architectures")) |av| {
            if (av != .array or av.array.items.len == 0) return error.NotErgo;
            var ok = false;
            for (av.array.items) |item| {
                if (item == .string and std.mem.eql(u8, item.string, architecture)) ok = true;
            }
            if (!ok) return error.NotErgo;
        }
        var cfg: Config = .{};
        cfg.num_hidden_layers = try Required.integer(o, "num_hidden_layers", 1);
        cfg.hidden_size = try Required.integer(o, "hidden_size", 1);
        cfg.vocab_size = try Required.integer(o, "vocab_size", 1);
        cfg.max_position_embeddings = try Required.integer(o, "max_position_embeddings", 1);
        cfg.num_attention_heads = try Required.integer(o, "num_attention_heads", 1);
        cfg.num_key_value_heads = try Required.integer(o, "num_key_value_heads", 1);
        cfg.head_dim = try Required.integer(o, "head_dim", 1);
        cfg.sliding_window = try Required.integer(o, "local_attention_window", 1);
        cfg.local_layer_period = try Required.integer(o, "global_attention_every_n_layers", 1);
        cfg.rope_theta = try Required.number(o, "rope_theta");
        cfg.global_attention_scale = try Required.scale(o, "global_attention_scale");
        cfg.rms_norm_eps = try Required.number(o, "rms_norm_eps");
        cfg.dense_intermediate_size = try Required.integer(o, "first_dense_intermediate_size", 1);
        cfg.num_experts = try Required.integer(o, "num_experts", 1);
        cfg.top_k = try Required.integer(o, "num_experts_per_tok", 1);
        cfg.moe_intermediate_size = try Required.integer(o, "moe_intermediate_size", 1);
        cfg.shared_intermediate_size = try Required.integer(o, "shared_intermediate_size", 1);
        cfg.routed_scaling_factor = try Required.number(o, "moe_routed_scaling_factor");
        cfg.num_dense_blocks = try Required.integer(o, "num_dense_blocks", 0);
        cfg.moe_expert_output_rms_norm = try Required.flag(o, "moe_expert_output_rms_norm");
        try Required.routing(o);
        try cfg.validate();
        return cfg;
    }
};

const Required = struct {
    const fields = @import("config_fields");
    const Fault = error{ InvalidErgoConfig_model_type, InvalidErgoConfig_num_hidden_layers, InvalidErgoConfig_hidden_size, InvalidErgoConfig_vocab_size, InvalidErgoConfig_max_position_embeddings, InvalidErgoConfig_num_attention_heads, InvalidErgoConfig_num_key_value_heads, InvalidErgoConfig_head_dim, InvalidErgoConfig_local_attention_window, InvalidErgoConfig_global_attention_every_n_layers, InvalidErgoConfig_rope_theta, InvalidErgoConfig_global_attention_scale, InvalidErgoConfig_rms_norm_eps, InvalidErgoConfig_first_dense_intermediate_size, InvalidErgoConfig_num_experts, InvalidErgoConfig_num_experts_per_tok, InvalidErgoConfig_moe_intermediate_size, InvalidErgoConfig_shared_intermediate_size, InvalidErgoConfig_moe_routed_scaling_factor, InvalidErgoConfig_moe_expert_output_rms_norm, InvalidErgoConfig_num_dense_blocks, InvalidErgoConfig_moe_routing_method };
    fn bad(comptime key: []const u8) Fault {
        return @field(Fault, "InvalidErgoConfig_" ++ key);
    }
    fn integer(o: std.json.ObjectMap, comptime key: []const u8, min: i64) Fault!u32 {
        var problem: fields.Problem = .{};
        const reader: fields.Reader = .{ .object = o, .source = "config.json Ergo", .problem = &problem };
        return reader.requiredInt(u32, key, .{ .min = min, .max = std.math.maxInt(u32) }) catch bad(key);
    }
    /// A present scale; the published configs write null, which is no extra scale (1.0), as mlx_tf reads it.
    fn scale(o: std.json.ObjectMap, comptime key: []const u8) Fault!f32 {
        if (o.get(key)) |v| if (v == .null) return 1.0;
        return number(o, key);
    }
    fn number(o: std.json.ObjectMap, comptime key: []const u8) Fault!f32 {
        var problem: fields.Problem = .{};
        const reader: fields.Reader = .{ .object = o, .source = "config.json Ergo", .problem = &problem };
        const value = reader.requiredFloat(key) catch return bad(key);
        const narrow: f32 = @floatCast(value);
        if (!std.math.isFinite(value) or !std.math.isFinite(narrow)) return bad(key);
        if ((std.mem.eql(u8, key, "rms_norm_eps") or std.mem.eql(u8, key, "rope_theta")) and narrow <= 0) return bad(key);
        return narrow;
    }
    fn flag(o: std.json.ObjectMap, comptime key: []const u8) Fault!bool {
        var problem: fields.Problem = .{};
        const reader: fields.Reader = .{ .object = o, .source = "config.json Ergo", .problem = &problem };
        const v = reader.value(key) catch return bad(key);
        return fields.flag(v, reader.at(key), &problem) catch bad(key);
    }
    fn routing(o: std.json.ObjectMap) Fault!void {
        const v = o.get("moe_routing_method") orelse return bad("moe_routing_method");
        if (v != .string or !std.mem.eql(u8, v.string, "sigmoid_topk")) return bad("moe_routing_method");
    }
};

test "Ergo family config: parses ErgoForCausalLM metadata, 3:1 schedule, and DSpark tap layers" {
    const json = @import("config_keys_test.zig").sample_json;
    const cfg = try Config.parse(std.testing.allocator, json);
    try std.testing.expectEqual(@as(u32, 48), cfg.localLayerCount());
    try std.testing.expectEqual(@as(u32, 16), cfg.globalLayerCount());
    try std.testing.expect(!cfg.isMoeLayer(0));
    try std.testing.expect(cfg.isMoeLayer(1));
    try std.testing.expect(cfg.dspark.isTapLayer(1));
    try std.testing.expect(cfg.dspark.isTapLayer(61));
    try std.testing.expect(!cfg.dspark.isTapLayer(0));
    try std.testing.expectError(error.NotErgo, Config.parse(std.testing.allocator, "{\"model_type\":\"glm5_next\"}"));
}

test {
    _ = @import("config_keys_test.zig");
}

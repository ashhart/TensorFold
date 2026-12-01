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
    num_experts: u32 = 256,
    top_k: u32 = 8,
    moe_intermediate_size: u32 = 4096,
    shared_intermediate_size: u32 = 8192,
    routed_scaling_factor: f32 = @floatCast(default_routed_scaling_factor),
    bos_token_id: u32 = 2,
    pad_token_id: u32 = 0,
    eos_token_ids: [2]u32 = .{ 1, 248 },
    dspark: DSparkConfig = .{},

    /// 3:1 hybrid attention schedule: `(l + 1) % 4 != 0` is local (512-tok sliding window + interleaved RoPE),
    /// `(l + 1) % 4 == 0` (layers 3, 7, 11, ..., 63) is global full-causal NoPE.
    pub fn isLocalLayer(self: Config, layer: u32) bool {
        return ((layer + 1) % self.local_layer_period) != 0;
    }

    pub fn isGlobalLayer(self: Config, layer: u32) bool {
        return !self.isLocalLayer(layer);
    }

    /// Layer 0 is a dense non-gated ReLU^2 FFN; layers 1..63 are 2-projection ReLU^2 MoE + shared expert.
    pub fn isMoeLayer(self: Config, layer: u32) bool {
        _ = self;
        return layer >= 1;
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
        if (self.num_hidden_layers == 0 or self.hidden_size == 0 or (self.hidden_size % 128) != 0) return error.BadConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or (self.num_attention_heads % self.num_key_value_heads) != 0) return error.BadConfig;
        if (self.head_dim == 0 or (self.head_dim % 2) != 0) return error.BadConfig;
        if (self.local_layer_period == 0 or self.sliding_window == 0) return error.BadConfig;
        if (self.rms_norm_eps <= 0.0 or !std.math.isFinite(self.rms_norm_eps)) return error.BadConfig;
        if (self.num_experts == 0 or self.top_k == 0 or self.top_k > self.num_experts or self.top_k > 32) return error.BadConfig;
        if (self.moe_intermediate_size == 0 or (self.moe_intermediate_size % 128) != 0) return error.BadConfig;
    }

    /// Parses `config.json` for `model_type == "ergo"` and `architectures` containing `"ErgoForCausalLM"`.
    pub fn parse(gpa: std.mem.Allocator, json_bytes: []const u8) !Config {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch return error.BadConfig;
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadConfig;
        const o = parsed.value.object;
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
        if (getU32(o, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
        if (getU32(o, "hidden_size")) |v| cfg.hidden_size = v;
        if (getU32(o, "vocab_size")) |v| cfg.vocab_size = v;
        if (getU32(o, "max_position_embeddings")) |v| cfg.max_position_embeddings = v;
        if (getU32(o, "num_attention_heads")) |v| cfg.num_attention_heads = v;
        if (getU32(o, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
        if (getU32(o, "head_dim")) |v| cfg.head_dim = v;
        if (getU32(o, "sliding_window")) |v| cfg.sliding_window = v;
        if (getU32(o, "local_layer_period")) |v| cfg.local_layer_period = v;
        if (getF32(o, "rope_theta")) |v| cfg.rope_theta = v;
        if (getF32(o, "global_attention_scale")) |v| cfg.global_attention_scale = v;
        if (getF32(o, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
        if (getU32(o, "intermediate_size")) |v| cfg.dense_intermediate_size = v;
        if (getU32(o, "num_experts") orelse getU32(o, "num_routed_experts")) |v| cfg.num_experts = v;
        if (getU32(o, "num_experts_per_tok") orelse getU32(o, "top_k")) |v| cfg.top_k = v;
        if (getU32(o, "moe_intermediate_size")) |v| cfg.moe_intermediate_size = v;
        if (getU32(o, "shared_intermediate_size") orelse getU32(o, "shared_expert_intermediate_size")) |v| cfg.shared_intermediate_size = v;
        if (getF32(o, "routed_scaling_factor")) |v| cfg.routed_scaling_factor = v;
        try cfg.validate();
        return cfg;
    }
};

fn getU32(o: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = o.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return null;
    return std.math.cast(u32, v.integer);
}

fn getF32(o: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = o.get(key) orelse return null;
    return switch (v) {
        .float => @floatCast(v.float),
        .integer => @floatFromInt(v.integer),
        else => null,
    };
}

test "Ergo family config: parses ErgoForCausalLM metadata, 3:1 schedule, and DSpark tap layers" {
    const json =
        \\{"model_type":"ergo","architectures":["ErgoForCausalLM"],"num_hidden_layers":64,"hidden_size":8192,"rms_norm_eps":1e-12}
    ;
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

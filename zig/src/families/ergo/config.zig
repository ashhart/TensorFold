//! Native Ergo (1.1T MXFP4) architecture config and synthetic-only validation (#5951).
const std = @import("std");
const config_fields = @import("config_fields");
const cf = config_fields.Family(error.BadErgoConfig);
const u32_range: config_fields.Ints = .{ .min = 0, .max = std.math.maxInt(u32) };

pub const Config = struct {
    hidden: u32 = 8192,
    layers: u32 = 64,
    vocab: u32 = 262144,
    max_pos: u32 = 1048576,
    heads: u32 = 64,
    kv_heads: u32 = 8,
    head_dim: u32 = 128,
    local_window: u32 = 512,
    global_every_n: u32 = 4,
    rope_theta: f64 = 1_000_000.0,
    rms_norm_eps: f32 = 1e-12,
    num_dense_blocks: u32 = 1,
    dense_inter: u32 = 32768,
    shared_inter: u32 = 4096,
    moe_inter: u32 = 4096,
    experts: u32 = 256,
    topk: u32 = 8,
    routed_scaling: f32 = 2.8284271247461903,

    pub fn isLocalLayer(c: Config, layer: u32) bool {
        return ((layer + 1) % c.global_every_n) != 0;
    }

    pub fn isMoeLayer(c: Config, layer: u32) bool {
        return layer >= c.num_dense_blocks;
    }

    pub fn validate(c: Config) !void {
        if (c.hidden == 0 or c.hidden % 128 != 0) return error.BadErgoHidden;
        if (c.layers == 0 or c.vocab == 0 or c.max_pos == 0) return error.BadErgoGeometry;
        if (c.heads == 0 or c.kv_heads == 0 or c.heads % c.kv_heads != 0) return error.BadErgoHeads;
        if (c.head_dim == 0 or c.head_dim % 32 != 0) return error.BadErgoHeadDim;
        if (c.local_window == 0 or c.global_every_n == 0) return error.BadErgoWindow;
        if (c.experts == 0 or !std.math.isPowerOfTwo(c.experts)) return error.BadErgoExperts;
        if (c.topk == 0 or c.topk > c.experts) return error.BadErgoTopk;
        if (c.moe_inter == 0 or c.moe_inter % 64 != 0) return error.BadErgoIntermediate;
        if (c.dense_inter == 0 or c.dense_inter % 64 != 0) return error.BadErgoIntermediate;
        if (c.shared_inter == 0 or c.shared_inter % 64 != 0) return error.BadErgoIntermediate;
        if (c.num_dense_blocks > c.layers) return error.BadErgoDenseBlocks;
        if (!(c.rms_norm_eps > 0) or !(c.rope_theta > 0) or !(c.routed_scaling > 0)) return error.BadErgoHyperparams;
    }

    /// Parse and validate an ErgoForCausalLM config.json.
    pub fn parseJson(a: std.mem.Allocator, text: []const u8) !Config {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadErgoConfig;
        const obj = parsed.value.object;
        const mtype = obj.get("model_type") orelse return error.UnsupportedModelType;
        if (mtype != .string or !std.mem.eql(u8, mtype.string, "ergo")) return error.UnsupportedModelType;
        var c: Config = .{};
        c.hidden = try cf.optInt(u32, obj, "hidden_size", .refused, u32_range, c.hidden);
        c.layers = try cf.optInt(u32, obj, "num_hidden_layers", .refused, u32_range, c.layers);
        c.vocab = try cf.optInt(u32, obj, "vocab_size", .refused, u32_range, c.vocab);
        c.max_pos = try cf.optInt(u32, obj, "max_position_embeddings", .refused, u32_range, c.max_pos);
        c.heads = try cf.optInt(u32, obj, "num_attention_heads", .refused, u32_range, c.heads);
        c.kv_heads = try cf.optInt(u32, obj, "num_key_value_heads", .refused, u32_range, c.kv_heads);
        c.head_dim = try cf.optInt(u32, obj, "head_dim", .refused, u32_range, c.head_dim);
        c.local_window = try cf.optInt(u32, obj, "local_attention_window", .refused, u32_range, c.local_window);
        c.global_every_n = try cf.optInt(u32, obj, "global_attention_every_n_layers", .refused, u32_range, c.global_every_n);
        c.dense_inter = try cf.optInt(u32, obj, "first_dense_intermediate_size", .refused, u32_range, c.dense_inter);
        c.shared_inter = try cf.optInt(u32, obj, "intermediate_size", .refused, u32_range, c.shared_inter);
        c.moe_inter = try cf.optInt(u32, obj, "moe_intermediate_size", .refused, u32_range, c.moe_inter);
        c.experts = try cf.optInt(u32, obj, "num_experts", .refused, u32_range, c.experts);
        c.topk = try cf.optInt(u32, obj, "num_experts_per_tok", .refused, u32_range, c.topk);
        c.num_dense_blocks = try cf.optInt(u32, obj, "num_dense_blocks", .refused, u32_range, c.num_dense_blocks);
        c.rope_theta = try cf.optFloat(obj, "rope_theta", .refused, c.rope_theta);
        c.rms_norm_eps = @floatCast(try cf.optFloat(obj, "rms_norm_eps", .refused, c.rms_norm_eps));
        c.routed_scaling = @floatCast(try cf.optFloat(obj, "routed_scaling_factor", .refused, c.routed_scaling));
        try c.validate();
        return c;
    }

    /// Estimated checkpoint weight footprint in bytes (MXFP4 experts + BF16 attention/shared/embed).
    pub fn estimatedWeightBytes(c: Config) u64 {
        const moe_layers: u64 = c.layers - c.num_dense_blocks;
        // Each MXFP4 expert has up [moe_inter, hidden] + down [hidden, moe_inter]: 0.5 + 1/32 = 17/32 B/elem.
        const expert_elems: u64 = 2 * @as(u64, c.moe_inter) * c.hidden;
        const mxfp4_bytes: u64 = moe_layers * c.experts * (expert_elems / 2 + expert_elems / 32);
        const attn_elems: u64 = @as(u64, c.layers) * (2 * @as(u64, c.heads) * c.head_dim * c.hidden + 2 * @as(u64, c.kv_heads) * c.head_dim * c.hidden);
        const shared_elems: u64 = moe_layers * 2 * @as(u64, c.shared_inter) * c.hidden + @as(u64, c.num_dense_blocks) * 2 * @as(u64, c.dense_inter) * c.hidden;
        const embed_elems: u64 = 2 * @as(u64, c.vocab) * c.hidden;
        return mxfp4_bytes + (attn_elems + shared_elems + embed_elems) * 2;
    }
};

/// Synthetic-only sample config: written here, not read from a published checkpoint. `Config{}` repeats its geometry.
pub const synthetic_sample =
    \\{"model_type":"ergo","hidden_size":8192,"num_hidden_layers":64,"vocab_size":262144,
    \\"max_position_embeddings":1048576,"num_attention_heads":64,"num_key_value_heads":8,
    \\"head_dim":128,"local_attention_window":512,"global_attention_every_n_layers":4,
    \\"first_dense_intermediate_size":32768,"intermediate_size":4096,"moe_intermediate_size":4096,
    \\"num_experts":256,"num_experts_per_tok":8,"num_dense_blocks":1}
;

test "ergo config (synthetic-only): parses the sample 1.1T geometry and rejects invalid shapes" {
    const c = try Config.parseJson(std.testing.allocator, synthetic_sample);
    try std.testing.expect(c.isLocalLayer(0) and c.isLocalLayer(1) and c.isLocalLayer(2) and !c.isLocalLayer(3));
    try std.testing.expect(!c.isMoeLayer(0) and c.isMoeLayer(1));
    // Synthetic-only estimate: the sample exceeds a single 512 GiB Mac (~580 GiB) and fits a 512 + 256 GiB pair.
    const gib: u64 = 1 << 30;
    try std.testing.expect(c.estimatedWeightBytes() > 540 * gib and c.estimatedWeightBytes() < 640 * gib);

    try std.testing.expectError(error.UnsupportedModelType, Config.parseJson(std.testing.allocator, "{\"model_type\":\"llama\"}"));
    try std.testing.expectError(error.BadErgoExperts, Config.parseJson(std.testing.allocator, "{\"model_type\":\"ergo\",\"num_experts\":200}"));
    try std.testing.expectError(error.BadErgoHeads, Config.parseJson(std.testing.allocator, "{\"model_type\":\"ergo\",\"num_attention_heads\":64,\"num_key_value_heads\":6}"));
}

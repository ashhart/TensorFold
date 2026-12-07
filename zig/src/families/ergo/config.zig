//! Native Ergo (1.1T MXFP4) architecture config and synthetic-only validation (#5951).
const std = @import("std");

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
        if (obj.get("hidden_size")) |v| c.hidden = try asU32(v);
        if (obj.get("num_hidden_layers")) |v| c.layers = try asU32(v);
        if (obj.get("vocab_size")) |v| c.vocab = try asU32(v);
        if (obj.get("max_position_embeddings")) |v| c.max_pos = try asU32(v);
        if (obj.get("num_attention_heads")) |v| c.heads = try asU32(v);
        if (obj.get("num_key_value_heads")) |v| c.kv_heads = try asU32(v);
        if (obj.get("head_dim")) |v| c.head_dim = try asU32(v);
        if (obj.get("local_attention_window")) |v| c.local_window = try asU32(v);
        if (obj.get("global_attention_every_n_layers")) |v| c.global_every_n = try asU32(v);
        if (obj.get("first_dense_intermediate_size")) |v| c.dense_inter = try asU32(v);
        if (obj.get("intermediate_size")) |v| c.shared_inter = try asU32(v);
        if (obj.get("moe_intermediate_size")) |v| c.moe_inter = try asU32(v);
        if (obj.get("num_experts")) |v| c.experts = try asU32(v);
        if (obj.get("num_experts_per_tok")) |v| c.topk = try asU32(v);
        if (obj.get("num_dense_blocks")) |v| c.num_dense_blocks = try asU32(v);
        if (obj.get("rope_theta")) |v| c.rope_theta = try asF64(v);
        if (obj.get("rms_norm_eps")) |v| c.rms_norm_eps = @floatCast(try asF64(v));
        if (obj.get("routed_scaling_factor")) |v| c.routed_scaling = @floatCast(try asF64(v));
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

fn asU32(v: std.json.Value) !u32 {
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.BadErgoConfig;
    return @intCast(v.integer);
}

fn asF64(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.BadErgoConfig,
    };
}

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

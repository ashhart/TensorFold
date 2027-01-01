//! Kimi K3's text model shape from config.json's text_config, and which layers are KDA or MLA.
const std = @import("std");
const cf = @import("config_fields");
pub const dsa_config = @import("dsa_config.zig");

pub const Kind = enum { kda, mla };
pub const thinking_efforts = [_][]const u8{ "low", "medium", "high", "max" };
pub const max_layers: u32 = 128;
/// Matches zig/kernels/metal/kimi/norms.metal MAXE = 10 (k3_res_norm indexes 0..=nb).
pub const max_attn_res_blocks: u32 = 9;

pub const Config = struct {
    dsa: ?dsa_config.Indexer = null,
    hidden: u32 = 7168,
    layers: u32 = 93,
    vocab: u32 = 163840,
    eps: f32 = 1e-5,
    dense_layers: u32 = 1,
    dense_inter: u32 = 33792,
    experts: u32 = 896,
    topk: u32 = 16,
    shared_inter: u32 = 6144,
    moe_inter: u32 = 3072,
    latent: u32 = 3584,
    kda_heads: u32 = 96,
    kda_dim: u32 = 128,
    conv: u32 = 4,
    lower_bound: f32 = -5.0,
    mla_heads: u32 = 96,
    q_lora: u32 = 1536,
    kv_lora: u32 = 512,
    nope: u32 = 128,
    rope: u32 = 64,
    v_dim: u32 = 128,
    block: u32 = 12,
    situ_beta: f32 = 4.0,
    situ_linear: f32 = 25.0,
    routed_scale: f32 = 1.0,
    /// 0-based layer i is MLA when i + 1 is in config's 1-based full_attn_layers.
    full_attn: std.StaticBitSet(128) = defaultFull(),

    pub fn checkEnd(c: *const Config, pos: u32, rows: u32) !void {
        if (c.dsa != null) try dsa_config.checkEnd(pos, rows);
    }

    pub fn kind(c: *const Config, i: u32) Kind {
        return if (c.full_attn.isSet(i)) .mla else .kda;
    }

    pub fn isMoe(c: *const Config, i: u32) bool {
        return i >= c.dense_layers;
    }

    pub fn kdaWidth(c: *const Config) u32 {
        return c.kda_heads * c.kda_dim;
    }

    pub fn qHead(c: *const Config) u32 {
        return c.nope + c.rope;
    }

    /// Attention-residual block entries a row carries into layer i's first residual.
    pub fn blocksBefore(c: *const Config, i: u32) u32 {
        std.debug.assert(c.block > 0);
        return if (i == 0) 0 else (i - 1) / c.block + 1;
    }

    /// Total completed AttnRes blocks across all layers; rejects out-of-range geometry.
    pub fn attnResBlocks(c: *const Config) error{AttnResBlockOutOfRange}!u32 {
        if (c.layers == 0 or c.layers > max_layers or c.block == 0 or c.block > max_layers)
            return error.AttnResBlockOutOfRange;
        const blocks = (c.layers - 1) / c.block + 1;
        if (blocks > max_attn_res_blocks) return error.AttnResBlockOutOfRange;
        return blocks;
    }

    pub fn validateAttnRes(c: *const Config) error{AttnResBlockOutOfRange}!void {
        _ = try c.attnResBlocks();
    }

    /// Checked AttnRes block count for layer_idx (pre-attention or post-attention).
    pub fn attnResBlockIndex(c: *const Config, layer_idx: u32, pre: bool) error{AttnResBlockOutOfRange}!u32 {
        try c.validateAttnRes();
        if (layer_idx >= c.layers) return error.AttnResBlockOutOfRange;
        const blocks = if (pre) c.blocksBefore(layer_idx) else layer_idx / c.block + 1;
        if (blocks > max_attn_res_blocks) return error.AttnResBlockOutOfRange;
        if (pre and layer_idx % c.block == 0 and blocks >= max_attn_res_blocks)
            return error.AttnResBlockOutOfRange;
        return blocks;
    }

    /// Checked AttnRes block count for the output head after `layers` decoder layers.
    pub fn headAttnResBlocks(c: *const Config, layers: u32) error{AttnResBlockOutOfRange}!u32 {
        try c.validateAttnRes();
        if (layers == 0 or layers > c.layers) return error.AttnResBlockOutOfRange;
        const blocks = (layers - 1) / c.block + 1;
        if (blocks > max_attn_res_blocks) return error.AttnResBlockOutOfRange;
        return blocks;
    }

    pub fn countKind(c: *const Config, k: Kind) u32 {
        var n: u32 = 0;
        for (0..c.layers) |i| n += @intFromBool(c.kind(@intCast(i)) == k);
        return n;
    }

    /// Dense index of layer i among the layers of its kind (state arenas are per kind).
    pub fn kindIndex(c: *const Config, i: u32) u32 {
        var n: u32 = 0;
        for (0..i) |j| n += @intFromBool(c.kind(@intCast(j)) == c.kind(i));
        return n;
    }
};

fn defaultFull() std.StaticBitSet(128) {
    var s = std.StaticBitSet(128).empty;
    var l: u32 = 4;
    while (l <= 92) : (l += 4) s.set(l - 1);
    s.set(92);
    return s;
}

/// The text_config of a Kimi K3 config.json; unknown or vision fields are ignored.
pub fn parse(gpa: std.mem.Allocator, json: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadConfig;
    const root = parsed.value.object;
    const text = root.get("text_config") orelse parsed.value;
    if (text != .object) return error.BadConfig;
    const t = text.object;
    var c = Config{};
    c.dsa = try dsa_config.parse(root, t);
    var problem: cf.Problem = .{};
    const r: cf.Reader = .{ .object = t, .source = "config.json text_config", .problem = &problem };
    const u32_range: cf.Ints = .{ .min = 0, .max = std.math.maxInt(u32) };
    const pos_u32: cf.Ints = .{ .min = 1, .max = std.math.maxInt(u32) };
    const ints = .{
        .{ "hidden_size", "hidden", u32_range },               .{ "num_hidden_layers", "layers", u32_range },
        .{ "vocab_size", "vocab", u32_range },                 .{ "first_k_dense_replace", "dense_layers", u32_range },
        .{ "intermediate_size", "dense_inter", u32_range },    .{ "num_experts", "experts", u32_range },
        .{ "num_experts_per_token", "topk", u32_range },       .{ "moe_intermediate_size", "moe_inter", u32_range },
        .{ "routed_expert_hidden_size", "latent", u32_range }, .{ "num_attention_heads", "mla_heads", u32_range },
        .{ "q_lora_rank", "q_lora", u32_range },               .{ "kv_lora_rank", "kv_lora", u32_range },
        .{ "qk_nope_head_dim", "nope", u32_range },            .{ "qk_rope_head_dim", "rope", u32_range },
        .{ "v_head_dim", "v_dim", u32_range },                 .{ "attn_res_block_size", "block", pos_u32 },
    };
    inline for (ints) |p| {
        if (r.optionalInt(u32, p[0], .refused, p[2]) catch return error.BadConfig) |v| @field(c, p[1]) = v;
    }
    const floats = .{
        .{ "rms_norm_eps", "eps" },                        .{ "activation_situ_beta", "situ_beta" },
        .{ "activation_situ_linear_beta", "situ_linear" }, .{ "routed_scaling_factor", "routed_scale" },
    };
    inline for (floats) |p| {
        if (r.optionalFloat(p[0], .refused) catch return error.BadConfig) |f| {
            const val: f32 = @floatCast(f);
            if (!std.math.isFinite(val)) return error.BadConfig;
            @field(c, p[1]) = val;
        }
    }
    const shared_experts = (r.optionalInt(u32, "num_shared_experts", .refused, u32_range) catch return error.BadConfig) orelse 0;
    c.shared_inter = std.math.mul(u32, c.moe_inter, shared_experts) catch return error.BadConfig;
    if (c.layers > max_layers) return error.TooManyLayers;
    if (c.layers == 0) return error.BadConfig;
    c.validateAttnRes() catch return error.BadConfig;
    if (t.get("linear_attn_config")) |la| {
        if (la != .object) return error.BadConfig;
        const lr: cf.Reader = .{ .object = la.object, .source = "config.json linear_attn_config", .problem = &problem };
        c.kda_heads = lr.requiredInt(u32, "num_heads", u32_range) catch return error.BadConfig;
        c.kda_dim = lr.requiredInt(u32, "head_dim", u32_range) catch return error.BadConfig;
        c.conv = lr.requiredInt(u32, "short_conv_kernel_size", u32_range) catch return error.BadConfig;
        if (lr.optionalFloat("gate_lower_bound", .refused) catch return error.BadConfig) |f| {
            const val: f32 = @floatCast(f);
            if (!std.math.isFinite(val)) return error.BadConfig;
            c.lower_bound = val;
        }
        const layers_v = la.object.get("full_attn_layers") orelse return error.BadConfig;
        if (layers_v != .array) return error.BadConfig;
        c.full_attn = std.StaticBitSet(128).empty;
        for (layers_v.array.items) |v| {
            if (v != .integer or v.integer < 1 or v.integer > c.layers) return error.BadConfig;
            c.full_attn.set(@intCast(v.integer - 1));
        }
    }
    _ = std.math.mul(u32, c.kda_heads, c.kda_dim) catch return error.BadConfig;
    _ = std.math.add(u32, c.nope, c.rope) catch return error.BadConfig;
    return c;
}

test "K3's defaults: 69 KDA and 24 MLA layers, layer 0 KDA, layers 3 and 92 MLA" {
    const c = Config{};
    try std.testing.expectEqual(@as(u32, 69), c.countKind(.kda));
    try std.testing.expectEqual(@as(u32, 24), c.countKind(.mla));
    try std.testing.expectEqual(Kind.kda, c.kind(0));
    try std.testing.expectEqual(Kind.mla, c.kind(3));
    try std.testing.expectEqual(Kind.mla, c.kind(92));
    try std.testing.expectEqual(Kind.mla, c.kind(91));
    try std.testing.expectEqual(@as(u32, 23), c.kindIndex(92));
    try std.testing.expectEqual(@as(u32, 8), c.blocksBefore(85));
}

test {
    _ = @import("config_test.zig");
}

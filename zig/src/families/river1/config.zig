//! River-1 `config.json`: host admission for `riverai-org/River-1-Base`; it does not advertise an engine.
const std = @import("std");
const fields = @import("config_fields");
const cf = fields.Family(error.BadRiver1Config);

pub const Attention = struct {
    heads: usize,
    kv_heads: usize,
    local_kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    short_conv_kernel: usize,
    rotary_dim: usize,
    rope_theta: f64,
    qk_mult: f64,
    qk_norm_eps: f64,
    exclusive_self_attention_eps: f64,
    global_every: usize,
    final_layer_global: bool,
    global_kv_heads: usize,
    global_mla_latent_dim: usize,
    global_mla_kv_heads: usize,
    global_mla_head_dim: usize,
};

pub const Mhc = struct {
    streams: usize,
    sinkhorn_iters: usize,
    eps: f64,
    post_softcap: f64,
};

pub const Moe = struct {
    dense_layers: usize,
    latent_dim: usize,
    num_experts: usize,
    num_experts_per_token: usize,
    expert_intermediate: usize,
    num_shared_experts: usize,
    shared_intermediate: usize,
    router_combine_sum: f64,
    router_combine_eps: f64,
    router_fp32_first_layers: usize,
};

pub const Engram = struct {
    dim: usize,
    heads: usize,
    max_ngram: usize,
    layers: [2]usize,
    table_rows: [2]u64,
};

pub const Tokens = struct {
    bos: u32,
    eos: u32,
    pad: u32,
};

pub const Config = struct {
    layers: usize,
    hidden: usize,
    vocab: usize,
    context: usize,
    layer_norm_eps: f64,
    gated_norm_rank: usize,
    attn: Attention,
    mhc: Mhc,
    moe: Moe,
    engram: Engram,
    tokens: Tokens,

    /// Global projected-MLA layer rule: every `global_every`-th layer (1-indexed) plus the final layer if enabled.
    pub fn isGlobalLayer(self: Config, layer: usize) bool {
        if (layer >= self.layers) return false;
        return (self.attn.global_every != 0 and (layer + 1) % self.attn.global_every == 0) or
            (self.attn.final_layer_global and layer + 1 == self.layers);
    }

    pub fn globalLayerCount(self: Config) usize {
        var n: usize = 0;
        for (0..self.layers) |i| if (self.isGlobalLayer(i)) {
            n += 1;
        };
        return n;
    }

    pub fn localLayerCount(self: Config) usize {
        return self.layers - self.globalLayerCount();
    }

    /// Returns the Engram table slot (`0..1`) if `layer` owns an Engram table, else null.
    pub fn engramSlot(self: Config, layer: usize) ?usize {
        for (self.engram.layers, 0..) |lid, idx| if (lid == layer) return idx;
        return null;
    }
};

/// Pinned `riverai-org/River-1-Base` (`89ec1a28776df17cd27a4289a83b4ff00e93e298`) geometry.
pub const river1_base: Config = .{
    .layers = 62,
    .hidden = 8192,
    .vocab = 128256,
    .context = 1048576,
    .layer_norm_eps = 1e-5,
    .gated_norm_rank = 128,
    .attn = .{
        .heads = 64,
        .kv_heads = 16,
        .local_kv_heads = 16,
        .head_dim = 128,
        .sliding_window = 2048,
        .short_conv_kernel = 4,
        .rotary_dim = 64,
        .rope_theta = 10000.0,
        .qk_mult = 1.3,
        .qk_norm_eps = 1e-6,
        .exclusive_self_attention_eps = 1e-6,
        .global_every = 4,
        .final_layer_global = true,
        .global_kv_heads = 8,
        .global_mla_latent_dim = 512,
        .global_mla_kv_heads = 32,
        .global_mla_head_dim = 128,
    },
    .mhc = .{
        .streams = 4,
        .sinkhorn_iters = 20,
        .eps = 1e-6,
        .post_softcap = 3.0,
    },
    .moe = .{
        .dense_layers = 0,
        .latent_dim = 4096,
        .num_experts = 1536,
        .num_experts_per_token = 16,
        .expert_intermediate = 2048,
        .num_shared_experts = 2,
        .shared_intermediate = 4096,
        .router_combine_sum = 2.5,
        .router_combine_eps = 1e-9,
        .router_fp32_first_layers = 1,
    },
    .engram = .{
        .dim = 160,
        .heads = 8,
        .max_ngram = 4,
        .layers = .{ 1, 30 },
        .table_rows = .{ 733337300, 733351712 },
    },
    .tokens = .{
        .bos = 128000,
        .eos = 128001,
        .pad = 128001,
    },
};

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Config {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.BadRiver1Config;
    defer parsed.deinit();
    const root = try object(parsed.value);
    try only(root, &top_keys);

    try string(root, "model_type", "river_1");
    try string(root, "dtype", "bfloat16");
    try string(root, "torch_dtype", "bfloat16");
    try string(root, "rotary_pairs", "adjacent");
    try string(root, "engram_file", "engram.json");
    try string(root, "tanh_bf16_file", "tanh_bf16.npz");
    try boolean(root, "tie_word_embeddings", false);
    try boolean(root, "use_cache", true);
    try boolean(root, "rope_on_global_layers", false);
    try boolean(root, "global_mla_projected", true);
    try boolean(root, "global_ssmax", true);
    try boolean(root, "global_ssmax_clipped", true);
    try boolean(root, "mhc_pre_simplex", true);
    if ((try field(root, "mhc_pre_softcap")) != .null) return error.UnsupportedRiver1Config;

    const arch = try field(root, "architectures");
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "River1ForCausalLM"))
        return error.UnsupportedRiver1Config;

    try checkGatedNormSites(try field(root, "gated_norm_sites"));
    try checkNumericalContract(try object(try field(root, "numerical_contract")));
    if (root.get("auto_map")) |v| _ = try object(v);
    if (root.get("transformers_version")) |v| if (v != .string) return error.BadRiver1Config;

    const cfg: Config = .{
        .layers = try integer(root, "num_hidden_layers"),
        .hidden = try integer(root, "hidden_size"),
        .vocab = try integer(root, "vocab_size"),
        .context = try integer(root, "max_position_embeddings"),
        .layer_norm_eps = try number(root, "layer_norm_eps"),
        .gated_norm_rank = try integer(root, "gated_norm_rank"),
        .attn = .{
            .heads = try integer(root, "num_attention_heads"),
            .kv_heads = try integer(root, "num_key_value_heads"),
            .local_kv_heads = try integer(root, "local_kv_heads"),
            .head_dim = try integer(root, "head_dim"),
            .sliding_window = try integer(root, "sliding_window"),
            .short_conv_kernel = try integer(root, "short_conv_kernel"),
            .rotary_dim = try integer(root, "rotary_dim"),
            .rope_theta = try number(root, "rope_theta"),
            .qk_mult = try number(root, "qk_mult"),
            .qk_norm_eps = try number(root, "qk_norm_eps"),
            .exclusive_self_attention_eps = try number(root, "exclusive_self_attention_eps"),
            .global_every = try integer(root, "global_every"),
            .final_layer_global = try readBool(root, "final_layer_global"),
            .global_kv_heads = try integer(root, "global_kv_heads"),
            .global_mla_latent_dim = try integer(root, "global_mla_latent_dim"),
            .global_mla_kv_heads = try integer(root, "global_mla_kv_heads"),
            .global_mla_head_dim = try integer(root, "global_mla_head_dim"),
        },
        .mhc = .{
            .streams = try integer(root, "mhc_streams"),
            .sinkhorn_iters = try integer(root, "mhc_sinkhorn_iters"),
            .eps = try number(root, "mhc_eps"),
            .post_softcap = try number(root, "mhc_post_softcap"),
        },
        .moe = .{
            .dense_layers = try nonneg(root, "dense_layers"),
            .latent_dim = try integer(root, "latent_dim"),
            .num_experts = try integer(root, "num_experts"),
            .num_experts_per_token = try integer(root, "num_experts_per_token"),
            .expert_intermediate = try integer(root, "expert_intermediate_size"),
            .num_shared_experts = try integer(root, "num_shared_experts"),
            .shared_intermediate = try integer(root, "shared_expert_intermediate_size"),
            .router_combine_sum = try number(root, "router_combine_sum"),
            .router_combine_eps = try number(root, "router_combine_eps"),
            .router_fp32_first_layers = try nonneg(root, "router_fp32_first_layers"),
        },
        .engram = try parseEngram(try object(try field(root, "engram_config"))),
        .tokens = .{
            .bos = try id(root, "bos_token_id"),
            .eos = try id(root, "eos_token_id"),
            .pad = try id(root, "pad_token_id"),
        },
    };
    try consistent(cfg);
    if (!std.meta.eql(cfg, river1_base)) return error.UnsupportedRiver1Geometry;
    return cfg;
}

pub fn parseFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Config {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    return parse(gpa, bytes);
}

/// Structural and overflow invariants required before deriving any tensor shape or byte size.
pub fn consistent(c: Config) !void {
    const a = c.attn;
    if (a.heads == 0 or a.head_dim == 0 or a.local_kv_heads == 0 or a.global_mla_kv_heads == 0 or a.global_every == 0) {
        return error.BadRiver1Attention;
    }
    const q_width = std.math.mul(usize, a.heads, a.head_dim) catch return error.BadRiver1Attention;
    if (q_width != c.hidden) return error.BadRiver1Attention;
    if (a.kv_heads != a.local_kv_heads) return error.BadRiver1Attention;
    if (a.heads % a.local_kv_heads != 0 or a.heads % a.global_mla_kv_heads != 0) return error.BadRiver1Attention;
    _ = std.math.mul(usize, a.local_kv_heads, a.head_dim) catch return error.BadRiver1Attention;
    _ = std.math.mul(usize, a.global_mla_kv_heads, a.global_mla_head_dim) catch return error.BadRiver1Attention;
    if (a.rotary_dim > a.head_dim or a.rotary_dim % 2 != 0) return error.BadRiver1Attention;
    if (a.sliding_window > c.context) return error.BadRiver1Attention;

    const m = c.mhc;
    const mhc_in = std.math.mul(usize, m.streams, c.hidden) catch return error.BadRiver1Mhc;
    const mhc_s2 = std.math.add(usize, m.streams, 2) catch return error.BadRiver1Mhc;
    _ = std.math.mul(usize, m.streams, mhc_s2) catch return error.BadRiver1Mhc;
    if (mhc_in == 0) return error.BadRiver1Mhc;

    const moe = c.moe;
    if (moe.dense_layers > c.layers or moe.router_fp32_first_layers > c.layers) return error.BadRiver1Moe;
    if (moe.num_experts_per_token > moe.num_experts) return error.BadRiver1Moe;

    const e = c.engram;
    if (e.max_ngram < 2) return error.BadRiver1Engram;
    const ngrams = e.max_ngram - 1;
    const slots = std.math.mul(usize, ngrams, e.heads) catch return error.BadRiver1Engram;
    _ = std.math.mul(usize, slots, e.dim) catch return error.BadRiver1Engram;
    const stream_plus = std.math.add(usize, m.streams, 1) catch return error.BadRiver1Engram;
    _ = std.math.mul(usize, stream_plus, c.hidden) catch return error.BadRiver1Engram;
    if (e.layers[0] >= c.layers or e.layers[1] >= c.layers or e.layers[0] >= e.layers[1]) return error.BadRiver1Engram;
    if (e.table_rows[0] == 0 or e.table_rows[1] == 0) return error.BadRiver1Engram;

    if (c.tokens.bos >= c.vocab or c.tokens.eos >= c.vocab or c.tokens.pad >= c.vocab) return error.BadRiver1Tokens;
}

fn checkGatedNormSites(v: std.json.Value) !void {
    const want = [_][]const u8{ "embedding", "attention", "mlp", "readout" };
    if (v != .array or v.array.items.len != want.len) return error.UnsupportedRiver1Config;
    for (want, v.array.items) |expected, item| {
        if (item != .string or !std.mem.eql(u8, item.string, expected)) return error.UnsupportedRiver1Config;
    }
}

fn checkNumericalContract(o: Object) !void {
    try only(o, &numerical_keys);
    try boolean(o, "dense_nvfp4_projections", true);
    try boolean(o, "engram_gate_smooth", true);
    try boolean(o, "expert_down_nvfp4", false);
    try boolean(o, "expert_megakernel_bf16_act", true);
    try boolean(o, "expert_nvfp4_native", true);
    try string(o, "fp8_gemms", "dense_experts");
    try boolean(o, "mla_latent_bf16", true);
    try boolean(o, "nvfp4_last_sixth", false);
    try boolean(o, "per_row_dense_nvfp4", true);
}

fn parseEngram(o: Object) !Engram {
    try only(o, &engram_keys);
    const layers_v = try field(o, "layers");
    if (layers_v != .array or layers_v.array.items.len != 2) return error.UnsupportedRiver1Geometry;
    var layers: [2]usize = undefined;
    for (&layers, layers_v.array.items) |*dst, item| {
        if (item != .integer or item.integer < 0) return error.BadRiver1Config;
        dst.* = std.math.cast(usize, item.integer) orelse return error.BadRiver1Config;
    }
    const rows_obj = try object(try field(o, "table_rows"));
    if (rows_obj.count() != 2) return error.UnsupportedRiver1Geometry;
    var table_rows: [2]u64 = undefined;
    for (layers, 0..) |lid, idx| {
        var key_buf: [24]u8 = undefined;
        const key = std.fmt.bufPrint(&key_buf, "{d}", .{lid}) catch unreachable;
        const rv = rows_obj.get(key) orelse return error.BadRiver1Engram;
        if (rv != .integer or rv.integer < 1) return error.BadRiver1Engram;
        table_rows[idx] = std.math.cast(u64, rv.integer) orelse return error.BadRiver1Engram;
    }
    return .{
        .dim = try integer(o, "dim"),
        .heads = try integer(o, "heads"),
        .max_ngram = try integer(o, "max_ngram"),
        .layers = layers,
        .table_rows = table_rows,
    };
}

const Object = std.json.ObjectMap;
const object = cf.object;

fn field(o: Object, key: []const u8) !std.json.Value {
    return o.get(key) orelse error.BadRiver1Config;
}

fn only(o: Object, keys: []const []const u8) !void {
    var it = o.iterator();
    next: while (it.next()) |e| {
        for (keys) |k| if (std.mem.eql(u8, e.key_ptr.*, k)) continue :next;
        return error.UnsupportedRiver1Config;
    }
}

fn integer(o: Object, key: []const u8) !usize {
    return cf.int(usize, o, key, .{ .min = 1 });
}

fn nonneg(o: Object, key: []const u8) !usize {
    return cf.int(usize, o, key, .{ .min = 0 });
}

fn id(o: Object, key: []const u8) !u32 {
    return cf.int(u32, o, key, .{});
}

fn readBool(o: Object, key: []const u8) !bool {
    const v = try field(o, key);
    if (v != .bool) return error.BadRiver1Config;
    return v.bool;
}

fn string(o: Object, key: []const u8, expected: []const u8) !void {
    const v = try field(o, key);
    if (v != .string or !std.mem.eql(u8, v.string, expected)) return error.UnsupportedRiver1Config;
}

fn boolean(o: Object, key: []const u8, expected: bool) !void {
    const v = try field(o, key);
    if (v != .bool or v.bool != expected) return error.UnsupportedRiver1Config;
}

fn number(o: Object, key: []const u8) !f64 {
    const n = try cf.floatField(o, key);
    return if (std.math.isFinite(n) and n > 0) n else error.BadRiver1Config;
}

const top_keys = [_][]const u8{
    "architectures",                "auto_map",                 "bos_token_id",             "dense_layers",
    "dtype",                        "engram_config",            "engram_file",              "eos_token_id",
    "exclusive_self_attention_eps", "expert_intermediate_size", "final_layer_global",       "gated_norm_rank",
    "gated_norm_sites",             "global_every",             "global_kv_heads",          "global_mla_head_dim",
    "global_mla_kv_heads",          "global_mla_latent_dim",    "global_mla_projected",     "global_ssmax",
    "global_ssmax_clipped",         "head_dim",                 "hidden_size",              "latent_dim",
    "layer_norm_eps",               "local_kv_heads",           "max_position_embeddings",  "mhc_eps",
    "mhc_post_softcap",             "mhc_pre_simplex",          "mhc_pre_softcap",          "mhc_sinkhorn_iters",
    "mhc_streams",                  "model_type",               "num_attention_heads",      "num_experts",
    "num_experts_per_token",        "num_hidden_layers",        "num_key_value_heads",      "num_shared_experts",
    "numerical_contract",           "pad_token_id",             "qk_mult",                  "qk_norm_eps",
    "rope_on_global_layers",        "rope_theta",               "rotary_dim",               "rotary_pairs",
    "router_combine_eps",           "router_combine_sum",       "router_fp32_first_layers", "shared_expert_intermediate_size",
    "short_conv_kernel",            "sliding_window",           "tanh_bf16_file",           "tie_word_embeddings",
    "torch_dtype",                  "transformers_version",     "use_cache",                "vocab_size",
};

const engram_keys = [_][]const u8{ "dim", "heads", "layers", "max_ngram", "table_rows" };

const numerical_keys = [_][]const u8{
    "dense_nvfp4_projections", "engram_gate_smooth", "expert_down_nvfp4", "expert_megakernel_bf16_act",
    "expert_nvfp4_native",     "fp8_gemms",          "mla_latent_bf16",   "nvfp4_last_sixth",
    "per_row_dense_nvfp4",
};

test "River-1 geometry rejects dimensions whose products overflow" {
    var bad = river1_base;
    bad.attn.heads = std.math.maxInt(usize);
    try std.testing.expectError(error.BadRiver1Attention, consistent(bad));

    bad = river1_base;
    bad.mhc.streams = std.math.maxInt(usize);
    try std.testing.expectError(error.BadRiver1Mhc, consistent(bad));

    bad = river1_base;
    bad.engram.heads = std.math.maxInt(usize);
    try std.testing.expectError(error.BadRiver1Engram, consistent(bad));
}

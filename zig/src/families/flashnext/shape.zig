//! Explicit Flash Next checkpoint geometries shared by admission, memory planning and backends.
const std = @import("std");

pub const Id = enum {
    flashnext_125b,
    qwen4_35b,
    agnes_198b,
};

pub const Shape = struct {
    id: Id,
    name: []const u8,
    hidden: usize,
    hc_count: usize,
    hc_lowrank: usize,
    vocab: usize,
    layers: usize,
    full_interval: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    mrope_section: [3]usize,
    index_heads: usize,
    index_kv_heads: usize,
    index_dim: usize,
    index_budget: usize,
    index_ratio: usize,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    conv: usize,
    experts: usize,
    topk: usize,
    expert_width: usize,
    shared_width: usize,
    ple_layer: usize,
    ple_conv: usize,
    ngram: usize,
    ngram_heads: usize,
    ngram_shards: usize,
    trained: usize,
    default_capacity: usize,
    yarn_factor: usize,
    yarn_always: bool = false, // trained with YaRN on, so short windows use it too
    max_pos: usize, // config.json's max_position_embeddings
    eps: f32,

    pub fn wide(s: Shape) usize {
        return s.hidden * s.hc_count;
    }

    pub fn fullLayers(s: Shape) usize {
        return s.layers / s.full_interval;
    }

    pub fn linearLayers(s: Shape) usize {
        return s.layers - s.fullLayers();
    }

    pub fn isLinearLayer(s: Shape, layer: usize) bool {
        return (layer + 1) % s.full_interval != 0;
    }

    pub fn attnWidth(s: Shape) usize {
        return s.heads * s.head_dim;
    }

    pub fn kvWidth(s: Shape) usize {
        return s.kv_heads * s.head_dim;
    }

    pub fn keyWidth(s: Shape) usize {
        return s.key_heads * s.key_dim;
    }

    pub fn valueWidth(s: Shape) usize {
        return s.value_heads * s.value_dim;
    }

    pub fn convWidth(s: Shape) usize {
        return 2 * s.keyWidth() + s.valueWidth();
    }

    pub fn gdnProjWidth(s: Shape) usize {
        return s.convWidth() + s.valueWidth() + 2 * s.value_heads;
    }

    pub fn attnProjWidth(s: Shape) usize {
        return 2 * s.attnWidth() + 2 * s.kvWidth() + (s.index_heads + s.index_kv_heads) * s.index_dim;
    }

    pub fn hcDownWidth(s: Shape) usize {
        return s.hc_lowrank + s.hc_count;
    }

    pub fn sspTiles(s: Shape) usize {
        return s.hidden / 256;
    }

    pub fn routerRows(s: Shape) usize {
        return s.experts + 1;
    }

    pub fn expertSlots(s: Shape) usize {
        return s.topk + 1;
    }

    pub fn ngramTotalHeads(s: Shape) usize {
        return (s.ngram - 1) * s.ngram_heads;
    }

    pub fn ngramRowDim(s: Shape) usize {
        return s.hidden / s.ngramTotalHeads();
    }

    pub fn pleKvpWidth(s: Shape) usize {
        return s.wide() + s.hidden;
    }

    pub fn csRowBytes(s: Shape) usize {
        return (s.conv - 1) * s.convWidth() * 2;
    }

    pub fn soRowBytes(s: Shape) usize {
        return s.value_heads * s.value_dim * s.key_dim * 4;
    }

    pub fn kvLayerBytesPerToken(s: Shape) usize {
        return s.kv_heads * s.head_dim * 2 * 2 + s.index_kv_heads * s.index_dim * 2;
    }

    pub fn pooledBytesPerBlock(s: Shape) usize {
        return s.index_kv_heads * s.index_dim * 2;
    }

    pub fn attentionLayerCount(s: Shape, has_mtp: bool) usize {
        return s.fullLayers() + @intFromBool(has_mtp);
    }

    pub fn totalExpertLayers(s: Shape, has_mtp: bool) usize {
        return s.layers + @intFromBool(has_mtp);
    }

    pub fn defaultCapacity(s: Shape) usize {
        return s.default_capacity;
    }

    pub fn maxContext(s: Shape) usize {
        return s.maxWindow() + 64;
    }

    /// The longest `--context`: YaRN's reach, or the config's own limit where the model always runs YaRN.
    pub fn maxWindow(s: Shape) usize {
        return if (s.yarn_always) s.max_pos else s.trained * s.yarn_factor;
    }

    /// The rotary factor of a `window`-token load; 0 is plain RoPE.
    pub fn rotaryFactor(s: Shape, window: usize) f64 {
        return if (s.yarn_always or window > s.trained) @floatFromInt(s.yarn_factor) else 0;
    }

    /// Whether a layer is Flash Next 125B's, so its recorded kernels apply unedited; only the layer count may differ.
    pub fn recorded(s: Shape) bool {
        return s.id != .qwen4_35b;
    }

    pub fn allowsYarn(s: Shape) bool {
        return s.yarn_factor > 1;
    }
};

pub const flashnext_125b: Shape = .{
    .id = .flashnext_125b,
    .name = "flashnext-125b",
    .hidden = 2560,
    .hc_count = 4,
    .hc_lowrank = 320,
    .vocab = 248320,
    .layers = 48,
    .full_interval = 4,
    .heads = 24,
    .kv_heads = 2,
    .head_dim = 256,
    .rotary_dim = 64,
    .rope_theta = 10_000_000,
    .mrope_section = .{ 11, 11, 10 },
    .index_heads = 4,
    .index_kv_heads = 1,
    .index_dim = 128,
    .index_budget = 2048,
    .index_ratio = 4,
    .key_heads = 16,
    .value_heads = 48,
    .key_dim = 128,
    .value_dim = 128,
    .conv = 4,
    .experts = 512,
    .topk = 10,
    .expert_width = 640,
    .shared_width = 640,
    .ple_layer = 1,
    .ple_conv = 4,
    .ngram = 3,
    .ngram_heads = 8,
    .ngram_shards = 128,
    .trained = 262_144,
    .max_pos = 262_144,
    .default_capacity = 262_144,
    .yarn_factor = 4,
    .eps = 1e-6,
};

pub const qwen4_35b: Shape = .{
    .id = .qwen4_35b,
    .name = "qwen4-35b-a3b",
    .hidden = 2048,
    .hc_count = 4,
    .hc_lowrank = 256,
    .vocab = 248320,
    .layers = 40,
    .full_interval = 4,
    .heads = 16,
    .kv_heads = 2,
    .head_dim = 256,
    .rotary_dim = 64,
    .rope_theta = 10_000_000,
    .mrope_section = .{ 11, 11, 10 },
    .index_heads = 4,
    .index_kv_heads = 1,
    .index_dim = 128,
    .index_budget = 2048,
    .index_ratio = 4,
    .key_heads = 16,
    .value_heads = 32,
    .key_dim = 128,
    .value_dim = 128,
    .conv = 4,
    .experts = 256,
    .topk = 8,
    .expert_width = 512,
    .shared_width = 512,
    .ple_layer = 1,
    .ple_conv = 4,
    .ngram = 3,
    .ngram_heads = 8,
    .ngram_shards = 128,
    .trained = 1_048_576,
    .max_pos = 1_048_576,
    .default_capacity = 262_144,
    .yarn_factor = 1,
    .eps = 1e-6,
};

/// Agnes 3.1 Pro: Flash Next 125B's layers, 56 of them, with YaRN x4 at every length.
pub const agnes_198b: Shape = agnes: {
    var s = flashnext_125b;
    s.id = .agnes_198b;
    s.name = "agnes-3.1-pro";
    s.layers = 56;
    s.yarn_always = true;
    s.max_pos = 1_000_000;
    break :agnes s;
};

pub const all = [_]Shape{ flashnext_125b, qwen4_35b, agnes_198b };

/// The most layers any shape has: the size of per-layer arrays.
pub const max_layers = most: {
    var n: usize = 0;
    for (all) |s| n = @max(n, s.layers);
    break :most n;
};

pub fn of(id: Id) Shape {
    return switch (id) {
        .flashnext_125b => flashnext_125b,
        .qwen4_35b => qwen4_35b,
        .agnes_198b => agnes_198b,
    };
}

/// First field where parsed config `c` diverges from shape `s`, or null when every dimension and semantic matches.
pub fn firstMismatch(c: anytype, s: Shape) ?[]const u8 {
    if (c.hidden != s.hidden) return "hidden_size";
    if (c.hc_count != s.hc_count) return "hc_count";
    if (c.hc_lowrank != s.hc_lowrank) return "hc_lowrank";
    if (c.vocab != s.vocab) return "vocab_size";
    if (c.layers != s.layers) return "num_hidden_layers";
    if (c.heads != s.heads) return "num_attention_heads";
    if (c.kv_heads != s.kv_heads) return "num_key_value_heads";
    if (c.head_dim != s.head_dim) return "head_dim";
    if (c.rotary_dim != s.rotary_dim) return "partial_rotary_factor";
    if (c.rope_theta != s.rope_theta) return "rope_theta";
    if (!c.mrope_interleaved) return "mrope_interleaved";
    if (!std.mem.eql(usize, &c.mrope_section, &s.mrope_section)) return "mrope_section";
    if (c.eps != s.eps) return "rms_norm_eps";
    if (c.gate != .sigmoid) return "output_gate_type";
    if (c.key_heads != s.key_heads) return "linear_num_key_heads";
    if (c.value_heads != s.value_heads) return "linear_num_value_heads";
    if (c.key_dim != s.key_dim) return "linear_key_head_dim";
    if (c.value_dim != s.value_dim) return "linear_value_head_dim";
    if (c.conv != s.conv) return "linear_conv_kernel_dim";
    if (c.experts != s.experts) return "num_experts";
    if (c.topk != s.topk) return "num_experts_per_tok";
    if (c.expert_width != s.expert_width) return "moe_intermediate_size";
    if (c.shared_width != s.shared_width) return "shared_expert_intermediate_size";
    if (c.index_heads != s.index_heads) return "indexer_n_heads";
    if (c.index_kv_heads != s.index_kv_heads) return "indexer_kv_heads";
    if (c.index_dim != s.index_dim) return "indexer_head_dim";
    if (c.index_budget != s.index_budget) return "indexer_budget";
    if (c.index_ratio != s.index_ratio) return "indexer_compress_ratio";
    if (c.ple_count != 1 or !c.ple[s.ple_layer]) return "ple_layer_ids";
    if (c.ple_dim != s.hidden) return "ple_embed_dim";
    if (c.ple_conv != s.ple_conv) return "ple_conv_kernel_size";
    if (c.ngram != s.ngram) return "ngram_size";
    if (c.ngram_heads != s.ngram_heads) return "heads_per_ngram";
    if (c.ngram_shards != s.ngram_shards) return "split_ngram_parts";
    if (c.max_pos != s.max_pos) return "max_position_embeddings";
    if (c.yarn != (if (s.yarn_always) s.yarn_factor else 0)) return "rope_parameters";
    for (0..s.layers) |i| {
        const want = @as(@TypeOf(c.kinds[i]), if (s.isLinearLayer(i)) .linear_attention else .sparse_attention);
        if (c.kinds[i] != want) return "layer_types";
    }
    if (c.mtp.layers > 1) return "mtp_num_hidden_layers";
    if (c.mtp.layers == 1) {
        if (c.mtp.kinds[0] != .sparse_attention) return "mtp.layer_types";
        if (c.mtp.dedicated_embeddings) return "mtp_use_dedicated_embeddings";
        if (c.mtp.source_layer != null) return "mtp.mtp_use_hidden_state_from_layer";
        if (c.mtp.rope_theta != s.rope_theta) return "mtp.rope_theta";
    }
    return null;
}

/// Select one of the supported Flash Next shapes, refusing any mixed or unsupported geometry.
pub fn matchConfig(c: anytype) error{UnsupportedFlashShape}!Shape {
    for (all) |s| if (firstMismatch(c, s) == null) return s;
    return error.UnsupportedFlashShape;
}

/// Closest explicit shape by hidden_size/layers for diagnostic mismatch reporting.
pub fn nearest(c: anytype) Shape {
    if (c.hidden == qwen4_35b.hidden or c.layers == qwen4_35b.layers) return qwen4_35b;
    if (c.layers == agnes_198b.layers) return agnes_198b;
    return flashnext_125b;
}

fn jsonUsize(o: std.json.ObjectMap, key: []const u8) ?usize {
    const v = o.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return null;
    return std.math.cast(usize, v.integer);
}

/// Pure JSON shape matcher for metadata-only planners (`load_weights`, `cli/info`) without importing `config.zig`.
pub fn fromTextJson(text: std.json.ObjectMap) error{UnsupportedFlashShape}!Shape {
    const hidden = jsonUsize(text, "hidden_size") orelse return error.UnsupportedFlashShape;
    const layers = jsonUsize(text, "num_hidden_layers") orelse return error.UnsupportedFlashShape;
    const heads = jsonUsize(text, "num_attention_heads") orelse return error.UnsupportedFlashShape;
    const kv_heads = jsonUsize(text, "num_key_value_heads") orelse return error.UnsupportedFlashShape;
    const value_heads = jsonUsize(text, "linear_num_value_heads") orelse return error.UnsupportedFlashShape;
    const experts = jsonUsize(text, "num_experts") orelse return error.UnsupportedFlashShape;
    const topk = jsonUsize(text, "num_experts_per_tok") orelse return error.UnsupportedFlashShape;
    const expert_width = jsonUsize(text, "moe_intermediate_size") orelse return error.UnsupportedFlashShape;
    const shared_width = jsonUsize(text, "shared_expert_intermediate_size") orelse return error.UnsupportedFlashShape;
    const hc_lowrank = jsonUsize(text, "hc_lowrank") orelse flashnext_125b.hc_lowrank;
    for (all) |s| {
        if (hidden == s.hidden and layers == s.layers and heads == s.heads and kv_heads == s.kv_heads and
            value_heads == s.value_heads and experts == s.experts and topk == s.topk and
            expert_width == s.expert_width and shared_width == s.shared_width and hc_lowrank == s.hc_lowrank)
        {
            return s;
        }
    }
    return error.UnsupportedFlashShape;
}

test "shape: 125B and 35B derived widths match recorded kernel and state geometry" {
    try std.testing.expectEqual(@as(usize, 10240), flashnext_125b.wide());
    try std.testing.expectEqual(@as(usize, 36), flashnext_125b.linearLayers());
    try std.testing.expectEqual(@as(usize, 12), flashnext_125b.fullLayers());
    try std.testing.expectEqual(@as(usize, 16480), flashnext_125b.gdnProjWidth());
    try std.testing.expectEqual(@as(usize, 13952), flashnext_125b.attnProjWidth());
    try std.testing.expectEqual(@as(usize, 160), flashnext_125b.ngramRowDim());
    try std.testing.expectEqual(@as(usize, 61440), flashnext_125b.csRowBytes());
    try std.testing.expectEqual(@as(usize, 3_145_728), flashnext_125b.soRowBytes());
    try std.testing.expectEqual(@as(usize, 1_048_640), flashnext_125b.maxContext());

    try std.testing.expectEqual(@as(usize, 8192), qwen4_35b.wide());
    try std.testing.expectEqual(@as(usize, 30), qwen4_35b.linearLayers());
    try std.testing.expectEqual(@as(usize, 10), qwen4_35b.fullLayers());
    try std.testing.expectEqual(@as(usize, 12352), qwen4_35b.gdnProjWidth());
    try std.testing.expectEqual(@as(usize, 9856), qwen4_35b.attnProjWidth());
    try std.testing.expectEqual(@as(usize, 128), qwen4_35b.ngramRowDim());
    try std.testing.expectEqual(@as(usize, 49152), qwen4_35b.csRowBytes());
    try std.testing.expectEqual(@as(usize, 2_097_152), qwen4_35b.soRowBytes());
    try std.testing.expectEqual(@as(usize, 1_048_640), qwen4_35b.maxContext());
    try std.testing.expect(!qwen4_35b.allowsYarn());
    try std.testing.expect(flashnext_125b.allowsYarn());
}

test "shape: fromTextJson admits 125B and 35B and refuses mixed dimensions" {
    const a = std.testing.allocator;
    const good35 =
        \\{"hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,
        \\"linear_num_value_heads":32,"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,
        \\"shared_expert_intermediate_size":512,"hc_lowrank":256}
    ;
    const p35 = try std.json.parseFromSlice(std.json.Value, a, good35, .{});
    defer p35.deinit();
    try std.testing.expectEqual(Id.qwen4_35b, (try fromTextJson(p35.value.object)).id);

    const mixed = try std.mem.replaceOwned(u8, a, good35, "\"num_experts\":256", "\"num_experts\":512");
    defer a.free(mixed);
    const pm = try std.json.parseFromSlice(std.json.Value, a, mixed, .{});
    defer pm.deinit();
    try std.testing.expectError(error.UnsupportedFlashShape, fromTextJson(pm.value.object));
}

const FakeKind = enum { linear_attention, sparse_attention };
const FakeGate = enum { sigmoid, silu };

const FakeConfig = struct {
    hidden: usize,
    hc_count: usize,
    hc_lowrank: usize,
    vocab: usize,
    max_pos: usize,
    layers: usize,
    kinds: [64]FakeKind = @splat(.sparse_attention),
    eps: f32,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    yarn: usize = 0,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    conv: usize,
    gate: FakeGate = .sigmoid,
    experts: usize,
    topk: usize,
    expert_width: usize,
    shared_width: usize,
    index_heads: usize,
    index_kv_heads: usize,
    index_dim: usize,
    index_budget: usize,
    index_ratio: usize,
    ple: [64]bool = @splat(false),
    ple_count: usize = 1,
    ple_dim: usize,
    ple_conv: usize,
    ngram: usize,
    ngram_heads: usize,
    ngram_shards: usize,
    mrope_interleaved: bool = true,
    mrope_section: [3]usize,
    mtp: struct {
        layers: usize = 0,
        kinds: [16]FakeKind = @splat(.sparse_attention),
        dedicated_embeddings: bool = false,
        source_layer: ?usize = null,
        rope_theta: f64 = 10_000_000,
    } = .{},
};

fn fakeFor(s: Shape) FakeConfig {
    var c = FakeConfig{
        .hidden = s.hidden,
        .hc_count = s.hc_count,
        .hc_lowrank = s.hc_lowrank,
        .vocab = s.vocab,
        .max_pos = s.max_pos,
        .yarn = if (s.yarn_always) s.yarn_factor else 0,
        .layers = s.layers,
        .eps = s.eps,
        .heads = s.heads,
        .kv_heads = s.kv_heads,
        .head_dim = s.head_dim,
        .rotary_dim = s.rotary_dim,
        .rope_theta = s.rope_theta,
        .key_heads = s.key_heads,
        .value_heads = s.value_heads,
        .key_dim = s.key_dim,
        .value_dim = s.value_dim,
        .conv = s.conv,
        .experts = s.experts,
        .topk = s.topk,
        .expert_width = s.expert_width,
        .shared_width = s.shared_width,
        .index_heads = s.index_heads,
        .index_kv_heads = s.index_kv_heads,
        .index_dim = s.index_dim,
        .index_budget = s.index_budget,
        .index_ratio = s.index_ratio,
        .ple_dim = s.hidden,
        .ple_conv = s.ple_conv,
        .ngram = s.ngram,
        .ngram_heads = s.ngram_heads,
        .ngram_shards = s.ngram_shards,
        .mrope_section = s.mrope_section,
    };
    c.ple[s.ple_layer] = true;
    for (0..s.layers) |i| c.kinds[i] = if (s.isLinearLayer(i)) .linear_attention else .sparse_attention;
    return c;
}

test "shape: matchConfig selects each shape and refuses mixed geometry" {
    for (all) |s| {
        const c = fakeFor(s);
        try std.testing.expect(firstMismatch(&c, s) == null);
        try std.testing.expectEqual(s.id, (try matchConfig(&c)).id);
    }
    const flash = flashnext_125b;
    const small = qwen4_35b;

    var mixed = fakeFor(small);
    mixed.hidden = flash.hidden;
    try std.testing.expectError(error.UnsupportedFlashShape, matchConfig(&mixed));
    try std.testing.expectEqualStrings("hidden_size", firstMismatch(&mixed, small).?);

    mixed = fakeFor(flash);
    mixed.experts = small.experts;
    try std.testing.expectError(error.UnsupportedFlashShape, matchConfig(&mixed));
    try std.testing.expectEqualStrings("num_experts", firstMismatch(&mixed, flash).?);

    mixed = fakeFor(small);
    mixed.ple = @splat(false);
    mixed.ple[3] = true;
    try std.testing.expectEqualStrings("ple_layer_ids", firstMismatch(&mixed, small).?);

    mixed = fakeFor(small);
    mixed.kinds[3] = .linear_attention;
    try std.testing.expectEqualStrings("layer_types", firstMismatch(&mixed, small).?);
    try std.testing.expectError(error.UnsupportedFlashShape, matchConfig(&mixed));

    mixed = fakeFor(small);
    mixed.max_pos = flash.trained + 1;
    try std.testing.expectEqualStrings("max_position_embeddings", firstMismatch(&mixed, small).?);

    mixed = fakeFor(flash);
    mixed.mtp.layers = 1;
    try std.testing.expect(firstMismatch(&mixed, flash) == null);
    mixed.mtp.dedicated_embeddings = true;
    try std.testing.expectEqualStrings("mtp_use_dedicated_embeddings", firstMismatch(&mixed, flash).?);
}

test "shape: nearest names the shape a near-miss config diverges from" {
    var c = fakeFor(qwen4_35b);
    c.heads = flashnext_125b.heads;
    try std.testing.expectEqual(Id.qwen4_35b, nearest(&c).id);
    try std.testing.expectEqualStrings("num_attention_heads", firstMismatch(&c, nearest(&c)).?);
    c = fakeFor(flashnext_125b);
    c.experts = 1;
    try std.testing.expectEqual(Id.flashnext_125b, nearest(&c).id);
}

//! Molmo3 `config.json`: the text, vision and adapter fields a host admission reads; it does not advertise an engine.
const std = @import("std");

pub const Text = struct {
    layers: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    vocab: usize,
    context: usize,
    eps: f64,
    theta: f64,
    eos: u32,
    pad: u32,
};

pub const Vision = struct {
    layers: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    channels: usize,
    patch: usize,
    /// The square input side in pixels (`image_size`).
    image: usize,
    positions: usize,
    eps: f64,
};

pub const Adapter = struct {
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    text_hidden: usize,
    pooling_positions: usize,
    /// The tower layers whose outputs the adapter reads, in the config's order.
    feature_layers: [2]usize,
};

/// The image and video marker ids, as the config names them.
pub const Tokens = struct {
    image_start: u32,
    image_end: u32,
    image_patch: u32,
    image_col: u32,
    low_res_image_start: u32,
    image_low_res: u32,
    frame_start: u32,
    frame_end: u32,
};

/// The pointing and segmentation fields: admitted only at the pinned values, since no slice reads those heads yet.
pub const Pointing = struct {
    point_query_dims: [3]usize,
    subpatch_hidden: usize,
    subpatch_location: usize,
    subpatch_kernel: usize,
    patch_position_embedding: usize,
};

pub const Config = struct {
    text: Text,
    vision: Vision,
    adapter: Adapter,
    tokens: Tokens,
    pointing: Pointing,
};

/// `allenai/Molmo3-4B` at Hub revision 59552be9728184f8ed4a852100119619032ee864, the only geometry admitted.
pub const molmo3_4b: Config = .{
    .text = .{
        .layers = 36,
        .hidden = 2560,
        .heads = 32,
        .kv_heads = 8,
        .head_dim = 128,
        .intermediate = 9728,
        .vocab = 152064,
        .context = 16384,
        .eps = 1e-6,
        .theta = 5e6,
        .eos = 151645,
        .pad = 151643,
    },
    .vision = .{
        .layers = 25,
        .hidden = 1152,
        .heads = 16,
        .kv_heads = 16,
        .head_dim = 72,
        .intermediate = 4304,
        .channels = 3,
        .patch = 14,
        .image = 378,
        .positions = 729,
        .eps = 1e-6,
    },
    .adapter = .{
        .hidden = 1152,
        .heads = 16,
        .kv_heads = 16,
        .head_dim = 72,
        .intermediate = 9728,
        .text_hidden = 2560,
        .pooling_positions = 9,
        .feature_layers = .{ 24, 18 },
    },
    .tokens = .{
        .image_start = 151936,
        .image_end = 151937,
        .image_patch = 151938,
        .image_col = 151939,
        .low_res_image_start = 151940,
        .image_low_res = 151942,
        .frame_start = 151943,
        .frame_end = 151944,
    },
    .pointing = .{
        .point_query_dims = .{ 512, 512, 32 },
        .subpatch_hidden = 512,
        .subpatch_location = 4,
        .subpatch_kernel = 3,
        .patch_position_embedding = 512,
    },
};

/// Reads `bytes` as a Molmo3 config, checks it is self-consistent, and admits only the pinned 4B geometry.
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Config {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const root = try object(try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), bytes, .{}));
    try only(root, &top_keys);
    try string(root, "model_type", "molmo3");
    try string(root, "dtype", "float32");
    try boolean(root, "tie_word_embeddings", false);
    const arch = try field(root, "architectures");
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "Molmo3ForConditionalGeneration")) return error.UnsupportedMolmo3Config;
    const cfg: Config = .{
        .text = try text(try object(try field(root, "text_config"))),
        .vision = try vision(try object(try field(root, "vision_config"))),
        .adapter = try adapter(try object(try field(root, "adapter_config"))),
        .tokens = try tokens(root),
        .pointing = try pointing(root),
    };
    try consistent(cfg);
    if (!std.meta.eql(cfg, molmo3_4b)) return error.UnsupportedMolmo3Geometry;
    return cfg;
}

/// Reads `dir`/config.json and parses it.
pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    return parse(gpa, bytes);
}

/// Relations between sections that any Molmo3 layout needs before a tensor shape can be derived.
fn consistent(c: Config) !void {
    const t = c.text;
    const v = c.vision;
    const ad = c.adapter;
    if (t.heads % t.kv_heads != 0 or t.head_dim % 2 != 0) return error.BadMolmo3Text;
    const vision_width = std.math.mul(usize, v.heads, v.head_dim) catch return error.BadMolmo3Vision;
    if (vision_width != v.hidden or v.heads % v.kv_heads != 0) return error.BadMolmo3Vision;
    if (v.image % v.patch != 0) return error.BadMolmo3Vision;
    const side = v.image / v.patch;
    const vision_positions = std.math.mul(usize, side, side) catch return error.BadMolmo3Vision;
    if (vision_positions != v.positions) return error.BadMolmo3Vision;
    const adapter_width = std.math.mul(usize, ad.heads, ad.head_dim) catch return error.BadMolmo3Adapter;
    if (adapter_width != ad.hidden or ad.heads % ad.kv_heads != 0) return error.BadMolmo3Adapter;
    if (ad.text_hidden != t.hidden or ad.hidden != v.hidden) return error.BadMolmo3Adapter;
    for (ad.feature_layers) |layer| if (layer >= v.layers) return error.BadMolmo3Adapter;
    if (ad.feature_layers[0] == ad.feature_layers[1]) return error.BadMolmo3Adapter;
    if (t.pad >= t.vocab or t.eos >= t.vocab) return error.BadMolmo3Text;
    const k = c.tokens;
    const ids = [_]u32{ k.image_start, k.image_end, k.image_patch, k.image_col, k.low_res_image_start, k.image_low_res, k.frame_start, k.frame_end };
    for (ids) |i| if (i >= t.vocab) return error.BadMolmo3Tokens;
}

test "Molmo3 geometry rejects dimensions whose products overflow" {
    var bad = molmo3_4b;
    bad.vision.heads = std.math.maxInt(usize);
    try std.testing.expectError(error.BadMolmo3Vision, consistent(bad));

    bad = molmo3_4b;
    bad.vision.image = std.math.maxInt(usize) - std.math.maxInt(usize) % bad.vision.patch;
    try std.testing.expectError(error.BadMolmo3Vision, consistent(bad));

    bad = molmo3_4b;
    bad.adapter.heads = std.math.maxInt(usize);
    try std.testing.expectError(error.BadMolmo3Adapter, consistent(bad));
}

const top_keys = [_][]const u8{
    "adapter_config",         "architectures",                 "auto_map",                     "center_patch_id",
    "corresponding_patch_id", "dtype",                         "frame_end_token_id",           "frame_start_token_id",
    "image_col_id",           "image_end_token_id",            "image_low_res_id",             "image_patch_id",
    "image_start_token_id",   "initializer_range",             "low_res_image_start_token_id", "mask_diffusion_steps",
    "model_type",             "patch_position_embedding_size", "point_loc_id",                 "point_patch_id",
    "point_query_dims",       "point_subpatch_id",             "pointer_rope_theta",           "seg_mask_id",
    "subpatch_conv_kernel",   "subpatch_hidden_size",          "subpatch_location_size",       "text_config",
    "tie_word_embeddings",    "transformers_version",          "vision_config",
};

const text_keys = [_][]const u8{
    "attention_bias",      "attention_dropout", "eos_token_id",        "head_dim",                "hidden_act",
    "hidden_size",         "initializer_range", "intermediate_size",   "max_position_embeddings", "model_type",
    "num_attention_heads", "num_hidden_layers", "num_key_value_heads", "pad_token_id",            "qk_norm_type",
    "rms_norm_eps",        "rope_parameters",   "tie_word_embeddings", "use_cache",               "vocab_size",
};

const vision_keys = [_][]const u8{
    "attention_bias",      "attention_dropout", "head_dim",          "hidden_act",          "hidden_size",
    "image_size",          "initializer_range", "intermediate_size", "layer_norm_eps",      "model_type",
    "num_attention_heads", "num_channels",      "num_hidden_layers", "num_key_value_heads", "num_position_embeddings",
    "patch_size",
};

const adapter_keys = [_][]const u8{
    "attention_bias",      "attention_dropout",     "head_dim",         "hidden_act",           "hidden_size",
    "initializer_range",   "intermediate_size",     "mlp_bias",         "model_type",           "num_attention_heads",
    "num_key_value_heads", "num_pooling_positions", "text_hidden_size", "vision_feature_layer",
};

fn text(o: Object) !Text {
    try only(o, &text_keys);
    try string(o, "model_type", "molmo3_text");
    try string(o, "hidden_act", "silu");
    try string(o, "qk_norm_type", "qwen3");
    try boolean(o, "attention_bias", false);
    try boolean(o, "tie_word_embeddings", false);
    const rope = try object(try field(o, "rope_parameters"));
    try only(rope, &.{ "rope_theta", "rope_type" });
    try string(rope, "rope_type", "default");
    return .{
        .layers = try integer(o, "num_hidden_layers"),
        .hidden = try integer(o, "hidden_size"),
        .heads = try integer(o, "num_attention_heads"),
        .kv_heads = try integer(o, "num_key_value_heads"),
        .head_dim = try integer(o, "head_dim"),
        .intermediate = try integer(o, "intermediate_size"),
        .vocab = try integer(o, "vocab_size"),
        .context = try integer(o, "max_position_embeddings"),
        .eps = try number(o, "rms_norm_eps"),
        .theta = try number(rope, "rope_theta"),
        .eos = try id(o, "eos_token_id"),
        .pad = try id(o, "pad_token_id"),
    };
}

fn vision(o: Object) !Vision {
    try only(o, &vision_keys);
    try string(o, "model_type", "molmo3_vision");
    try string(o, "hidden_act", "gelu_pytorch_tanh");
    try boolean(o, "attention_bias", true);
    const size = try pair(o, "image_size");
    if (size[0] != size[1]) return error.UnsupportedMolmo3Geometry;
    return .{
        .layers = try integer(o, "num_hidden_layers"),
        .hidden = try integer(o, "hidden_size"),
        .heads = try integer(o, "num_attention_heads"),
        .kv_heads = try integer(o, "num_key_value_heads"),
        .head_dim = try integer(o, "head_dim"),
        .intermediate = try integer(o, "intermediate_size"),
        .channels = try integer(o, "num_channels"),
        .patch = try integer(o, "patch_size"),
        .image = size[0],
        .positions = try integer(o, "num_position_embeddings"),
        .eps = try number(o, "layer_norm_eps"),
    };
}

fn adapter(o: Object) !Adapter {
    try only(o, &adapter_keys);
    try string(o, "model_type", "molmo3_adapter");
    try string(o, "hidden_act", "silu");
    try boolean(o, "attention_bias", true);
    try boolean(o, "mlp_bias", false);
    return .{
        .hidden = try integer(o, "hidden_size"),
        .heads = try integer(o, "num_attention_heads"),
        .kv_heads = try integer(o, "num_key_value_heads"),
        .head_dim = try integer(o, "head_dim"),
        .intermediate = try integer(o, "intermediate_size"),
        .text_hidden = try integer(o, "text_hidden_size"),
        .pooling_positions = try integer(o, "num_pooling_positions"),
        .feature_layers = try pairFrom(o, "vision_feature_layer", 0),
    };
}

fn tokens(o: Object) !Tokens {
    return .{
        .image_start = try id(o, "image_start_token_id"),
        .image_end = try id(o, "image_end_token_id"),
        .image_patch = try id(o, "image_patch_id"),
        .image_col = try id(o, "image_col_id"),
        .low_res_image_start = try id(o, "low_res_image_start_token_id"),
        .image_low_res = try id(o, "image_low_res_id"),
        .frame_start = try id(o, "frame_start_token_id"),
        .frame_end = try id(o, "frame_end_token_id"),
    };
}

fn pointing(o: Object) !Pointing {
    const dims = try field(o, "point_query_dims");
    if (dims != .array or dims.array.items.len != 3) return error.BadMolmo3Config;
    var q: [3]usize = undefined;
    for (&q, dims.array.items) |*d, v| d.* = try positive(v);
    return .{
        .point_query_dims = q,
        .subpatch_hidden = try integer(o, "subpatch_hidden_size"),
        .subpatch_location = try integer(o, "subpatch_location_size"),
        .subpatch_kernel = try integer(o, "subpatch_conv_kernel"),
        .patch_position_embedding = try integer(o, "patch_position_embedding_size"),
    };
}

const Object = std.json.ObjectMap;

fn object(v: std.json.Value) !Object {
    return if (v == .object) v.object else error.BadMolmo3Config;
}

fn field(o: Object, key: []const u8) !std.json.Value {
    return o.get(key) orelse error.BadMolmo3Config;
}

/// Refuses a key outside `keys`: an unknown field may change the model, so it is not skipped.
fn only(o: Object, keys: []const []const u8) !void {
    var it = o.iterator();
    next: while (it.next()) |e| {
        for (keys) |k| if (std.mem.eql(u8, e.key_ptr.*, k)) continue :next;
        return error.UnsupportedMolmo3Config;
    }
}

fn positive(v: std.json.Value) !usize {
    if (v != .integer or v.integer < 1) return error.BadMolmo3Config;
    return std.math.cast(usize, v.integer) orelse error.BadMolmo3Config;
}

fn integer(o: Object, key: []const u8) !usize {
    return positive(try field(o, key));
}

fn id(o: Object, key: []const u8) !u32 {
    const v = try field(o, key);
    if (v != .integer) return error.BadMolmo3Config;
    return std.math.cast(u32, v.integer) orelse error.BadMolmo3Config;
}

/// A two-item integer array; items may be 0 when `floor` is 0 (layer indices).
fn pairFrom(o: Object, key: []const u8, floor: i64) ![2]usize {
    const v = try field(o, key);
    if (v != .array or v.array.items.len != 2) return error.UnsupportedMolmo3Geometry;
    var out: [2]usize = undefined;
    for (&out, v.array.items) |*d, item| {
        if (item != .integer or item.integer < floor) return error.BadMolmo3Config;
        d.* = std.math.cast(usize, item.integer) orelse return error.BadMolmo3Config;
    }
    return out;
}

fn pair(o: Object, key: []const u8) ![2]usize {
    return pairFrom(o, key, 1);
}

fn string(o: Object, key: []const u8, expected: []const u8) !void {
    const v = try field(o, key);
    if (v != .string or !std.mem.eql(u8, v.string, expected)) return error.UnsupportedMolmo3Config;
}

fn boolean(o: Object, key: []const u8, expected: bool) !void {
    const v = try field(o, key);
    if (v != .bool or v.bool != expected) return error.UnsupportedMolmo3Config;
}

fn number(o: Object, key: []const u8) !f64 {
    return switch (try field(o, key)) {
        .integer => |i| if (i > 0) @floatFromInt(i) else error.BadMolmo3Config,
        .float => |f| if (std.math.isFinite(f) and f > 0) f else error.BadMolmo3Config,
        else => error.BadMolmo3Config,
    };
}

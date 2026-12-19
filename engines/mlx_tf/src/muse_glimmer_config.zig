const std = @import("std");

pub const Error = error{
    InvalidJson,
    UnsupportedModelType,
    MissingField,
    InvalidFieldType,
    InvalidFieldValue,
    UnsupportedQuantization,
    UnsupportedActivation,
    UnsupportedRopeConfig,
    InvalidLayerSchedule,
    TokenIdOutOfBounds,
};

pub const LayerKind = enum(u8) {
    sliding_attention = 0,
    full_attention = 1,
};

pub const Activation = enum(u8) {
    silu = 0,
    gelu_tanh = 1,
};

pub const MuseGlimmerConfig = struct {
    is_multimodal: bool,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    max_position_embeddings: u32,
    sliding_window: u32,
    rms_norm_eps: f64,
    post_norm_eps: f64,
    qk_scale_factor: f64,
    output_multiplier: f64,
    final_logit_softcapping: f64,
    default_rope_theta: f64,
    activation: Activation,
    tie_word_embeddings: bool,
    bos_token_id: ?u32,
    pad_token_id: ?u32,
    eos_token_id: ?u32,
    layer_types: []LayerKind,
    layer_rope_theta: []f64,

    pub fn deinit(self: *MuseGlimmerConfig, gpa: std.mem.Allocator) void {
        gpa.free(self.layer_types);
        gpa.free(self.layer_rope_theta);
        self.* = undefined;
    }

    pub fn tensorPrefix(self: *const MuseGlimmerConfig) []const u8 {
        return if (self.is_multimodal) "model.language_model." else "model.";
    }

    // Base attention scale 1 / sqrt(head_dim); qk_scale_factor is applied to Q after weightless qk_norm.
    pub fn smScale(self: *const MuseGlimmerConfig) f64 {
        return 1.0 / @sqrt(@as(f64, @floatFromInt(self.head_dim)));
    }

    pub fn gqaGroup(self: *const MuseGlimmerConfig) u32 {
        return self.num_attention_heads / self.num_key_value_heads;
    }

    pub fn isFullLayer(self: *const MuseGlimmerConfig, layer_idx: usize) bool {
        return self.layer_types[layer_idx] == .full_attention;
    }
};

fn getObj(v: std.json.Value) Error!std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
        else => error.InvalidFieldType,
    };
}

fn getStr(obj: std.json.ObjectMap, key: []const u8) Error!?[]const u8 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .null => null,
        .string => |s| s,
        else => error.InvalidFieldType,
    };
}

fn getBool(obj: std.json.ObjectMap, key: []const u8, default_val: bool) Error!bool {
    const val = obj.get(key) orelse return default_val;
    return switch (val) {
        .null => default_val,
        .bool => |b| b,
        else => error.InvalidFieldType,
    };
}

fn parsePositiveU32(obj: std.json.ObjectMap, key: []const u8, max_allowed: u32) Error!u32 {
    const val = obj.get(key) orelse return error.MissingField;
    const raw: i64 = switch (val) {
        .integer => |n| n,
        else => return error.InvalidFieldType,
    };
    if (raw <= 0 or raw > max_allowed) return error.InvalidFieldValue;
    return @intCast(raw);
}

fn parseFloat(obj: std.json.ObjectMap, key: []const u8, default_val: ?f64) Error!f64 {
    const val = obj.get(key) orelse return default_val orelse error.MissingField;
    return switch (val) {
        .null => default_val orelse error.MissingField,
        .float => |f| if (std.math.isFinite(f)) f else error.InvalidFieldValue,
        .integer => |n| @floatFromInt(n),
        else => error.InvalidFieldType,
    };
}

fn parseTokenId(obj: std.json.ObjectMap, key: []const u8, vocab_size: u32) Error!?u32 {
    const val = obj.get(key) orelse return null;
    switch (val) {
        .null => return null,
        .integer => |n| {
            if (n < 0 or n >= vocab_size) return error.TokenIdOutOfBounds;
            return @intCast(n);
        },
        .array => |arr| {
            if (arr.items.len == 0) return error.InvalidFieldValue;
            var first: ?u32 = null;
            for (arr.items) |item| {
                const n: i64 = switch (item) {
                    .integer => |iv| iv,
                    else => return error.InvalidFieldType,
                };
                if (n < 0 or n >= vocab_size) return error.TokenIdOutOfBounds;
                if (first == null) first = @intCast(n);
            }
            return first;
        },
        else => return error.InvalidFieldType,
    }
}

fn parseActivation(obj: std.json.ObjectMap) Error!Activation {
    const act_a = try getStr(obj, "hidden_activation");
    const act_b = try getStr(obj, "hidden_act");
    if (act_a != null and act_b != null and !std.mem.eql(u8, act_a.?, act_b.?)) {
        return error.UnsupportedActivation;
    }
    const raw = act_a orelse act_b orelse "silu";
    if (std.mem.eql(u8, raw, "silu")) return .silu;
    if (std.mem.eql(u8, raw, "gelu_pytorch_tanh")) return .gelu_tanh;
    return error.UnsupportedActivation;
}

fn parseRopeTheta(obj: std.json.ObjectMap) Error!f64 {
    if (obj.get("rope_parameters")) |rp| {
        switch (rp) {
            .null => {},
            .object => |ro| {
                if (try getStr(ro, "rope_type")) |rt| {
                    if (!std.mem.eql(u8, rt, "default")) return error.UnsupportedRopeConfig;
                }
                const t = try parseFloat(ro, "rope_theta", 500000.0);
                if (t <= 0.0) return error.UnsupportedRopeConfig;
                return t;
            },
            else => return error.InvalidFieldType,
        }
    }
    const fallback = try parseFloat(obj, "rope_theta", 500000.0);
    if (fallback <= 0.0) return error.UnsupportedRopeConfig;
    return fallback;
}

// Fail-closed config.json parser for multimodal (muse_glimmer) and standalone (muse_glimmer_text).
pub fn parseConfig(gpa: std.mem.Allocator, json_bytes: []const u8) !MuseGlimmerConfig {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    defer parsed.deinit();

    const top = try getObj(parsed.value);
    const top_type = (try getStr(top, "model_type")) orelse return error.MissingField;
    const is_mm = std.mem.eql(u8, top_type, "muse_glimmer");
    if (!is_mm and !std.mem.eql(u8, top_type, "muse_glimmer_text")) {
        return error.UnsupportedModelType;
    }

    if (top.get("quantization_config")) |qv| {
        if (qv != .null) return error.UnsupportedQuantization;
    }
    if (top.get("vision_config")) |vv| {
        if (vv != .null and vv != .object) return error.InvalidFieldType;
    }

    const text_obj = if (is_mm) blk: {
        const tv = top.get("text_config") orelse return error.MissingField;
        const to = try getObj(tv);
        if (try getStr(to, "model_type")) |inner_type| {
            if (!std.mem.eql(u8, inner_type, "muse_glimmer_text")) {
                return error.UnsupportedModelType;
            }
        }
        break :blk to;
    } else top;

    if (text_obj.get("quantization_config")) |qv| {
        if (qv != .null) return error.UnsupportedQuantization;
    }
    if (try getBool(text_obj, "attention_bias", false)) return error.InvalidFieldValue;

    const hidden = try parsePositiveU32(text_obj, "hidden_size", 65536);
    const inter = try parsePositiveU32(text_obj, "intermediate_size", 262144);
    const layers = try parsePositiveU32(text_obj, "num_hidden_layers", 512);
    const heads = try parsePositiveU32(text_obj, "num_attention_heads", 512);
    const kv_heads = try parsePositiveU32(text_obj, "num_key_value_heads", 512);
    if (heads % kv_heads != 0) return error.InvalidFieldValue;
    const head_dim = try parsePositiveU32(text_obj, "head_dim", 1024);
    if ((head_dim & 1) != 0) return error.InvalidFieldValue;
    const vocab = try parsePositiveU32(text_obj, "vocab_size", 10_000_000);
    const max_pos = try parsePositiveU32(text_obj, "max_position_embeddings", 4_194_304);
    const swa = try parsePositiveU32(text_obj, "sliding_window", max_pos);

    const rms_eps = try parseFloat(text_obj, "rms_norm_eps", 1e-5);
    const post_eps = try parseFloat(text_obj, "post_norm_eps", 1e-8);
    const qk_scale = try parseFloat(text_obj, "qk_scale_factor", 1.0);
    const out_mult = try parseFloat(text_obj, "output_multiplier", 1.0);
    const softcap = try parseFloat(text_obj, "final_logit_softcapping", 0.0);
    if (rms_eps <= 0.0 or post_eps <= 0.0 or qk_scale <= 0.0 or out_mult <= 0.0 or softcap < 0.0) {
        return error.InvalidFieldValue;
    }

    const default_theta = try parseRopeTheta(text_obj);
    const act = try parseActivation(text_obj);
    const top_tie = if (is_mm) try getBool(top, "tie_word_embeddings", false) else false;
    const tie = try getBool(text_obj, "tie_word_embeddings", top_tie);
    const bos = try parseTokenId(text_obj, "bos_token_id", vocab);
    const pad = try parseTokenId(text_obj, "pad_token_id", vocab);
    const eos = try parseTokenId(text_obj, "eos_token_id", vocab);

    const layer_types = try gpa.alloc(LayerKind, layers);
    errdefer gpa.free(layer_types);
    const layer_theta = try gpa.alloc(f64, layers);
    errdefer gpa.free(layer_theta);

    if (text_obj.get("layer_types")) |lt_val| {
        const arr = switch (lt_val) {
            .array => |a| a,
            else => return error.InvalidFieldType,
        };
        if (arr.items.len != layers) return error.InvalidLayerSchedule;
        for (arr.items, 0..) |item, i| {
            const s = switch (item) {
                .string => |str| str,
                else => return error.InvalidFieldType,
            };
            if (std.mem.eql(u8, s, "sliding_attention")) {
                layer_types[i] = .sliding_attention;
            } else if (std.mem.eql(u8, s, "full_attention")) {
                layer_types[i] = .full_attention;
            } else {
                return error.InvalidLayerSchedule;
            }
        }
    } else {
        for (0..layers) |i| {
            layer_types[i] = if ((i % 4) == 3) .full_attention else .sliding_attention;
        }
    }

    if (text_obj.get("layer_rope_theta")) |th_val| {
        const arr = switch (th_val) {
            .array => |a| a,
            else => return error.InvalidFieldType,
        };
        if (arr.items.len != layers) return error.InvalidLayerSchedule;
        for (arr.items, 0..) |item, i| {
            const tv: f64 = switch (item) {
                .float => |f| if (std.math.isFinite(f)) f else return error.InvalidLayerSchedule,
                .integer => |n| @floatFromInt(n),
                else => return error.InvalidFieldType,
            };
            if (layer_types[i] == .sliding_attention and tv <= 0.0) return error.InvalidLayerSchedule;
            if (layer_types[i] == .full_attention and tv != 0.0) return error.InvalidLayerSchedule;
            layer_theta[i] = tv;
        }
    } else {
        for (0..layers) |i| {
            layer_theta[i] = if (layer_types[i] == .full_attention) 0.0 else default_theta;
        }
    }

    return .{
        .is_multimodal = is_mm,
        .hidden_size = hidden,
        .intermediate_size = inter,
        .num_hidden_layers = layers,
        .num_attention_heads = heads,
        .num_key_value_heads = kv_heads,
        .head_dim = head_dim,
        .vocab_size = vocab,
        .max_position_embeddings = max_pos,
        .sliding_window = swa,
        .rms_norm_eps = rms_eps,
        .post_norm_eps = post_eps,
        .qk_scale_factor = qk_scale,
        .output_multiplier = out_mult,
        .final_logit_softcapping = softcap,
        .default_rope_theta = default_theta,
        .activation = act,
        .tie_word_embeddings = tie,
        .bos_token_id = bos,
        .pad_token_id = pad,
        .eos_token_id = eos,
        .layer_types = layer_types,
        .layer_rope_theta = layer_theta,
    };
}

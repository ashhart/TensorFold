//! Muse Glimmer 1.5 checkpoint configuration parser and validator.
const std = @import("std");

pub const max_layers = 128;

pub const Quant = enum {
    bf16,
    exl3,
};

pub const Config = struct {
    quant: Quant = .bf16,
    layers: u32 = 52,
    hidden: u32 = 6656,
    intermediate: u32 = 19968,
    n_heads: u32 = 32,
    n_kv: u32 = 2,
    head_dim: u32 = 128,
    vocab: u32 = 202048,
    max_pos: u32 = 1048576,
    sliding_window: u32 = 2048,
    rms_norm_eps: f32 = 1e-5,
    post_norm_eps: f32 = 1e-8,
    qk_scale_factor: f32 = 3.87,
    output_multiplier: f32 = 0.19611613513818404,
    final_logit_softcapping: f32 = 20.0,
    is_full: [max_layers]bool = @splat(false),
    rope_theta: [max_layers]f32 = @splat(0.0),
    full_count: u32 = 0,
    sliding_count: u32 = 0,
    layer_kv_idx: [max_layers]u32 = @splat(0),
    eos: [4]u32 = @splat(0),
    eos_len: u32 = 0,

    pub fn qDim(c: Config) u32 {
        return c.n_heads * c.head_dim;
    }

    pub fn kvDim(c: Config) u32 {
        return c.n_kv * c.head_dim;
    }

    pub fn smScale(c: Config) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    }

    pub fn parse(a: std.mem.Allocator, config_json: []const u8, gen_json: ?[]const u8) !Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, config_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadConfig;
        const top = parsed.value.object;
        const mt = str(top, "model_type") orelse return error.NotMuseGlimmer;
        if (!std.mem.eql(u8, mt, "muse_glimmer") and !std.mem.eql(u8, mt, "muse_glimmer_text")) {
            return error.NotMuseGlimmer;
        }
        const top_q = try parseQuant(top);

        const has_text_obj = top.get("text_config") != null;
        const text_obj = if (top.get("text_config")) |tc| switch (tc) {
            .object => |obj| obj,
            else => return error.BadConfig,
        } else top;
        const text_q = if (has_text_obj) try parseQuant(text_obj) else null;
        if (top_q != null and text_q != null and top_q.? != text_q.?) return error.UnsupportedQuantization;
        const quant: Quant = top_q orelse text_q orelse .bf16;

        if (boolean(text_obj, "attention_bias") or boolean(text_obj, "tie_word_embeddings")) {
            return error.UnsupportedConfig;
        }
        const act = str(text_obj, "hidden_activation") orelse str(text_obj, "hidden_act") orelse "silu";
        if (!std.mem.eql(u8, act, "silu")) return error.UnsupportedActivation;

        var c = Config{
            .quant = quant,
            .layers = try needU32(text_obj, "num_hidden_layers"),
            .hidden = try needU32(text_obj, "hidden_size"),
            .intermediate = try needU32(text_obj, "intermediate_size"),
            .n_heads = try needU32(text_obj, "num_attention_heads"),
            .n_kv = try needU32(text_obj, "num_key_value_heads"),
            .head_dim = try needU32(text_obj, "head_dim"),
            .vocab = try needU32(text_obj, "vocab_size"),
            .max_pos = try needU32(text_obj, "max_position_embeddings"),
            .sliding_window = optU32(text_obj, "sliding_window") orelse 2048,
            .rms_norm_eps = optF32(text_obj, "rms_norm_eps") orelse 1e-5,
            .post_norm_eps = optF32(text_obj, "post_norm_eps") orelse (optF32(text_obj, "rms_norm_eps") orelse 1e-5),
            .qk_scale_factor = optF32(text_obj, "qk_scale_factor") orelse 1.0,
            .output_multiplier = optF32(text_obj, "output_multiplier") orelse 1.0,
            .final_logit_softcapping = optF32(text_obj, "final_logit_softcapping") orelse 0.0,
        };

        if (c.layers == 0 or c.layers > max_layers) return error.TooManyLayers;
        if (c.head_dim != 128) return error.UnsupportedHeadDim;
        if (c.hidden == 0 or c.intermediate == 0 or c.vocab == 0) return error.BadGeometry;
        if (c.hidden % 8 != 0 or c.intermediate % 8 != 0 or c.n_heads == 0 or c.n_kv == 0) return error.BadGeometry;
        if (c.n_heads % 4 != 0 or c.n_heads % c.n_kv != 0) return error.BadGeometry;
        _ = std.math.mul(u32, c.n_heads, c.head_dim) catch return error.BadGeometry;
        _ = std.math.mul(u32, c.n_kv, c.head_dim) catch return error.BadGeometry;
        if (c.quant == .exl3) {
            if (c.hidden % 128 != 0 or c.intermediate % 128 != 0 or c.qDim() % 128 != 0 or c.kvDim() % 128 != 0) {
                return error.BadGeometry;
            }
        }

        const lt_arr = (text_obj.get("layer_types") orelse return error.MissingLayerTypes);
        if (lt_arr != .array or lt_arr.array.items.len != c.layers) return error.BadLayerTypes;
        var full_i: u32 = 0;
        var slide_i: u32 = 0;
        for (lt_arr.array.items, 0..) |item, i| {
            if (item != .string) return error.BadLayerTypes;
            if (std.mem.eql(u8, item.string, "full_attention")) {
                c.is_full[i] = true;
                c.layer_kv_idx[i] = full_i;
                full_i += 1;
            } else if (std.mem.eql(u8, item.string, "sliding_attention")) {
                c.is_full[i] = false;
                c.layer_kv_idx[i] = slide_i;
                slide_i += 1;
            } else {
                return error.UnsupportedLayerType;
            }
        }
        c.full_count = full_i;
        c.sliding_count = slide_i;

        const default_theta: f32 = blk: {
            if (text_obj.get("rope_parameters")) |rp| if (rp == .object) {
                break :blk optF32(rp.object, "rope_theta") orelse 500000.0;
            };
            break :blk optF32(text_obj, "rope_theta") orelse 500000.0;
        };
        if (text_obj.get("layer_rope_theta")) |lrt| {
            if (lrt != .array or lrt.array.items.len != c.layers) return error.BadRopeTheta;
            for (lrt.array.items, 0..) |item, i| {
                c.rope_theta[i] = try numF32(item);
            }
        } else {
            for (0..c.layers) |i| {
                c.rope_theta[i] = if (c.is_full[i]) 0.0 else default_theta;
            }
        }

        if (text_obj.get("eos_token_id")) |v| addEos(&c, v);
        if (gen_json) |gj| {
            if (std.json.parseFromSlice(std.json.Value, a, gj, .{})) |gp| {
                defer gp.deinit();
                if (gp.value == .object) {
                    if (gp.value.object.get("eos_token_id")) |v| addEos(&c, v);
                }
            } else |_| {}
        }

        return c;
    }

    pub fn loadFromDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(cfg_path);
        const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20));
        defer a.free(cfg_text);

        const gen_path = try std.fs.path.join(a, &.{ dir, "generation_config.json" });
        defer a.free(gen_path);
        const gen_text: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, gen_path, a, .limited(1 << 20)) catch null;
        defer if (gen_text) |gt| a.free(gt);

        return parse(a, cfg_text, gen_text);
    }
};

fn parseQuant(obj: std.json.ObjectMap) !?Quant {
    const qv = obj.get("quantization_config") orelse return null;
    if (qv == .null) return null;
    if (qv != .object) return error.UnsupportedQuantization;
    const method = str(qv.object, "quant_method") orelse return error.UnsupportedQuantization;
    if (std.mem.eql(u8, method, "exl3")) return .exl3;
    return error.UnsupportedQuantization;
}

fn addEos(c: *Config, v: std.json.Value) void {
    switch (v) {
        .integer => |n| {
            if (std.math.cast(u32, n)) |id| pushEos(c, id);
        },
        .array => |arr| {
            for (arr.items) |it| {
                if (it == .integer) if (std.math.cast(u32, it.integer)) |id| pushEos(c, id);
            }
        },
        else => {},
    }
}

fn pushEos(c: *Config, id: u32) void {
    for (c.eos[0..c.eos_len]) |existing| if (existing == id) return;
    if (c.eos_len < c.eos.len) {
        c.eos[c.eos_len] = id;
        c.eos_len += 1;
    }
}

fn str(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn boolean(obj: std.json.ObjectMap, key: []const u8) bool {
    const v = obj.get(key) orelse return false;
    return if (v == .bool) v.bool else false;
}

fn optU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| std.math.cast(u32, n),
        else => null,
    };
}

fn needU32(obj: std.json.ObjectMap, key: []const u8) !u32 {
    return optU32(obj, key) orelse error.MissingField;
}

fn numF32(v: std.json.Value) !f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => error.BadNumber,
    };
}

fn optF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return numF32(v) catch null;
}

test "Config.parse reads Muse Glimmer 1.5 30B config" {
    const sample =
        \\{"model_type": "muse_glimmer", "text_config": {
        \\  "attention_bias": false, "tie_word_embeddings": false, "hidden_activation": "silu",
        \\  "num_hidden_layers": 4, "hidden_size": 6656, "intermediate_size": 19968,
        \\  "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
        \\  "vocab_size": 202048, "max_position_embeddings": 1048576, "sliding_window": 2048,
        \\  "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
        \\  "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
        \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        \\  "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
        \\  "eos_token_id": 200001
        \\}}
    ;
    const c = try Config.parse(std.testing.allocator, sample, "{\"eos_token_id\": [200001, 200008]}");
    try std.testing.expectEqual(@as(u32, 4), c.layers);
    try std.testing.expectEqual(@as(u32, 1), c.full_count);
    try std.testing.expectEqual(@as(u32, 3), c.sliding_count);
    try std.testing.expect(!c.is_full[0] and c.is_full[3]);
    try std.testing.expectEqual(@as(f32, 500000.0), c.rope_theta[0]);
    try std.testing.expectEqual(@as(f32, 0.0), c.rope_theta[3]);
    try std.testing.expectEqualSlices(u32, &.{ 200001, 200008 }, c.eos[0..c.eos_len]);
    // ids outside u32 are skipped like negative ones, never cast
    const odd = try Config.parse(std.testing.allocator, sample, "{\"eos_token_id\": [-1, 4294967296, 200008]}");
    try std.testing.expectEqualSlices(u32, &.{ 200001, 200008 }, odd.eos[0..odd.eos_len]);
}

test "Config.parse refuses overflowing head counts and zero dimensions without panicking" {
    const exl3_over =
        \\{"model_type": "muse_glimmer", "quantization_config": {"quant_method": "exl3"}, "text_config": {
        \\  "attention_bias": false, "tie_word_embeddings": false, "hidden_activation": "silu",
        \\  "num_hidden_layers": 1, "hidden_size": 128, "intermediate_size": 128,
        \\  "num_attention_heads": 4294967292, "num_key_value_heads": 4, "head_dim": 128,
        \\  "vocab_size": 1024, "max_position_embeddings": 1024,
        \\  "layer_types": ["full_attention"]
        \\}}
    ;
    try std.testing.expectError(error.BadGeometry, Config.parse(std.testing.allocator, exl3_over, null));
    const kv_over =
        \\{"model_type": "muse_glimmer", "text_config": {
        \\  "num_hidden_layers": 1, "hidden_size": 128, "intermediate_size": 128,
        \\  "num_attention_heads": 4294967292, "num_key_value_heads": 4294967292, "head_dim": 128,
        \\  "vocab_size": 1024, "max_position_embeddings": 1024,
        \\  "layer_types": ["full_attention"]
        \\}}
    ;
    try std.testing.expectError(error.BadGeometry, Config.parse(std.testing.allocator, kv_over, null));
    const zero_hidden =
        \\{"model_type": "muse_glimmer", "text_config": {
        \\  "num_hidden_layers": 1, "hidden_size": 0, "intermediate_size": 128,
        \\  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128,
        \\  "vocab_size": 1024, "max_position_embeddings": 1024,
        \\  "layer_types": ["full_attention"]
        \\}}
    ;
    try std.testing.expectError(error.BadGeometry, Config.parse(std.testing.allocator, zero_hidden, null));
}

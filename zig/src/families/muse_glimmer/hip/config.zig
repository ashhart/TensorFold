//! Muse Glimmer 1.5 admission: strict config.json validation, BF16/NVFP4 schemes, 52-layer schedule.
const std = @import("std");

pub const vocab: usize = 202048;
pub const hidden: usize = 6656;
pub const intermediate: usize = 19968;
pub const layers: usize = 52;
pub const query_heads: usize = 32;
pub const kv_heads: usize = 2;
pub const head_dim: usize = 128;
pub const q_width: usize = query_heads * head_dim; // 4096
pub const kv_width: usize = kv_heads * head_dim; // 256
pub const sliding_window: usize = 2048;
pub const rope_theta: f64 = 500000.0;
pub const default_rms_eps: f32 = 1e-5;
pub const default_post_eps: f32 = 1e-8;
pub const default_qk_scale: f32 = 3.87;
pub const default_softcap: f32 = 20.0;
pub const default_output_multiplier: f32 = 0.19611613513818404;

pub const Scheme = enum { bf16, nvfp4 };

pub const Error = error{
    BadMuseGlimmerConfig,
    BadMuseGlimmerContext,
    BadMuseGlimmerEos,
    UnsupportedMuseGlimmerGeometry,
    UnsupportedMuseGlimmerSchedule,
    UnsupportedMuseGlimmerRotary,
    UnsupportedMuseGlimmerQuantization,
} || std.json.ParseError(std.json.Scanner);

pub const Config = struct {
    scheme: Scheme,
    context: usize,
    has_vision: bool = false,
    text_prefix: bool = true, // true: model.language_model.*, false: model.*
    rms_norm_eps: f32 = default_rms_eps,
    post_norm_eps: f32 = default_post_eps,
    qk_scale_factor: f32 = default_qk_scale,
    output_multiplier: f32 = default_output_multiplier,
    final_logit_softcapping: f32 = default_softcap,
    rope_theta: f64 = rope_theta,
    eos: [4]u32 = .{ 200001, 200008, 0, 0 },
    eos_count: usize = 2,

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
        defer gpa.free(bytes);
        var cfg = try parse(gpa, bytes);
        // Prefer generation_config.json EOS list when present (adds <|eot|> 200008 alongside <|end_of_text|> 200001).
        const gen_path = try std.fs.path.join(gpa, &.{ dir, "generation_config.json" });
        defer gpa.free(gen_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, gen_path, gpa, .limited(1 << 20))) |gbytes| {
            defer gpa.free(gbytes);
            parseGenEos(gpa, gbytes, &cfg) catch {};
        } else |_| {}
        return cfg;
    }

    pub fn eosSlice(self: *const Config) []const u32 {
        return self.eos[0..self.eos_count];
    }
};

/// Whether layer `index` is a global NoPE full-attention layer: every fourth (3, 7, ..., 51).
pub fn isFull(index: usize) bool {
    return index % 4 == 3;
}

pub fn fullLayers() usize {
    return layers / 4; // 13
}

pub fn slidingLayers() usize {
    return layers - fullLayers(); // 39
}

fn asObject(v: std.json.Value) Error!std.json.ObjectMap {
    return if (v == .object) v.object else error.BadMuseGlimmerConfig;
}

fn reqField(o: std.json.ObjectMap, key: []const u8) Error!std.json.Value {
    return o.get(key) orelse error.BadMuseGlimmerConfig;
}

fn asInt(v: std.json.Value) Error!i64 {
    return if (v == .integer) v.integer else error.BadMuseGlimmerConfig;
}

fn asNum(v: std.json.Value) Error!f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.BadMuseGlimmerConfig,
    };
}

fn isStr(v: ?std.json.Value, expected: []const u8) bool {
    const s = v orelse return false;
    return s == .string and std.mem.eql(u8, s.string, expected);
}

fn parseEosVal(v: std.json.Value, cfg: *Config) Error!void {
    switch (v) {
        .integer => |i| {
            if (i < 0 or i >= vocab) return error.BadMuseGlimmerEos;
            cfg.eos = .{ @intCast(i), 0, 0, 0 };
            cfg.eos_count = 1;
        },
        .array => |arr| {
            if (arr.items.len == 0 or arr.items.len > cfg.eos.len) return error.BadMuseGlimmerEos;
            cfg.eos = .{ 0, 0, 0, 0 };
            for (arr.items, 0..) |item, idx| {
                const id = try asInt(item);
                if (id < 0 or id >= vocab) return error.BadMuseGlimmerEos;
                cfg.eos[idx] = @intCast(id);
            }
            cfg.eos_count = arr.items.len;
        },
        else => return error.BadMuseGlimmerEos,
    }
}

fn parseGenEos(gpa: std.mem.Allocator, bytes: []const u8, cfg: *Config) !void {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const o = try asObject(parsed.value);
    if (o.get("eos_token_id")) |v| try parseEosVal(v, cfg);
}

fn parseScheme(root: std.json.ObjectMap) Error!Scheme {
    const qv = root.get("quantization_config") orelse {
        if (root.get("dtype")) |dt| {
            if (!isStr(dt, "bfloat16")) return error.UnsupportedMuseGlimmerQuantization;
        }
        return .bf16;
    };
    if (qv == .null) return .bf16;
    const qo = try asObject(qv);
    if (!isStr(qo.get("quant_method"), "modelopt")) return error.UnsupportedMuseGlimmerQuantization;
    if (!isStr(qo.get("quant_algo"), "MIXED_PRECISION")) return error.UnsupportedMuseGlimmerQuantization;
    if (qo.get("kv_cache_quant_algo")) |kvq| {
        if (kvq != .null) return error.UnsupportedMuseGlimmerQuantization;
    }
    const qlv = qo.get("quantized_layers") orelse return error.UnsupportedMuseGlimmerQuantization;
    const qlo = try asObject(qlv);
    var text_entries: usize = 0;
    var it = qlo.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        if (std.mem.startsWith(u8, k, "model.vision")) continue;
        const lo = try asObject(entry.value_ptr.*);
        const algo_ok = isStr(lo.get("quant_algo"), "NVFP4") or isStr(lo.get("quant_algo"), "W4A16_NVFP4");
        if (!algo_ok) return error.UnsupportedMuseGlimmerQuantization;
        const gs = try asInt(try reqField(lo, "group_size"));
        if (gs != 16) return error.UnsupportedMuseGlimmerQuantization;
        text_entries += 1;
    }
    if (text_entries == 0) return error.UnsupportedMuseGlimmerQuantization;
    return .nvfp4;
}

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) Error!Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const root = try asObject(parsed.value);
    const mt = root.get("model_type") orelse return error.BadMuseGlimmerConfig;
    const is_mm = isStr(mt, "muse_glimmer");
    const is_text = isStr(mt, "muse_glimmer_text");
    if (!is_mm and !is_text) return error.BadMuseGlimmerConfig;

    const text = if (is_mm) try asObject(try reqField(root, "text_config")) else root;
    const scheme = try parseScheme(root);

    if ((try asInt(try reqField(text, "hidden_size"))) != hidden) return error.UnsupportedMuseGlimmerGeometry;
    if ((try asInt(try reqField(text, "intermediate_size"))) != intermediate) return error.UnsupportedMuseGlimmerGeometry;
    if ((try asInt(try reqField(text, "num_hidden_layers"))) != layers) return error.UnsupportedMuseGlimmerGeometry;
    if ((try asInt(try reqField(text, "num_attention_heads"))) != query_heads) return error.UnsupportedMuseGlimmerGeometry;
    if ((try asInt(try reqField(text, "num_key_value_heads"))) != kv_heads) return error.UnsupportedMuseGlimmerGeometry;
    if ((try asInt(try reqField(text, "head_dim"))) != head_dim) return error.UnsupportedMuseGlimmerGeometry;
    if ((try asInt(try reqField(text, "vocab_size"))) != vocab) return error.UnsupportedMuseGlimmerGeometry;
    if ((try asInt(try reqField(text, "sliding_window"))) != sliding_window) return error.UnsupportedMuseGlimmerGeometry;
    if (text.get("attention_bias")) |b| if (b != .bool or b.bool) return error.UnsupportedMuseGlimmerGeometry;
    if (text.get("tie_word_embeddings")) |b| if (b != .bool or b.bool) return error.UnsupportedMuseGlimmerGeometry;
    if (text.get("hidden_activation")) |a| if (!isStr(a, "silu")) return error.UnsupportedMuseGlimmerGeometry;

    const max_pos = try asInt(try reqField(text, "max_position_embeddings"));
    if (max_pos < 4096 or max_pos > 1 << 24) return error.BadMuseGlimmerContext;

    const lt = try reqField(text, "layer_types");
    if (lt != .array or lt.array.items.len != layers) return error.UnsupportedMuseGlimmerSchedule;
    for (lt.array.items, 0..) |item, i| {
        const want = if (isFull(i)) "full_attention" else "sliding_attention";
        if (!isStr(item, want)) return error.UnsupportedMuseGlimmerSchedule;
    }

    const theta_arr = try reqField(text, "layer_rope_theta");
    if (theta_arr != .array or theta_arr.array.items.len != layers) return error.UnsupportedMuseGlimmerRotary;
    for (theta_arr.array.items, 0..) |item, i| {
        const v = try asNum(item);
        if (isFull(i)) {
            if (v != 0.0) return error.UnsupportedMuseGlimmerRotary;
        } else {
            if (@abs(v - rope_theta) > 1e-3) return error.UnsupportedMuseGlimmerRotary;
        }
    }

    if (text.get("rope_parameters")) |rpv| {
        const rp = try asObject(rpv);
        if (!isStr(rp.get("rope_type"), "default")) return error.UnsupportedMuseGlimmerRotary;
        const rt = try asNum(try reqField(rp, "rope_theta"));
        if (@abs(rt - rope_theta) > 1e-3) return error.UnsupportedMuseGlimmerRotary;
    }

    const rms_eps: f32 = if (text.get("rms_norm_eps")) |v| @floatCast(try asNum(v)) else default_rms_eps;
    const post_eps: f32 = if (text.get("post_norm_eps")) |v| @floatCast(try asNum(v)) else default_post_eps;
    const qk_scale: f32 = if (text.get("qk_scale_factor")) |v| @floatCast(try asNum(v)) else default_qk_scale;
    const out_mult: f32 = if (text.get("output_multiplier")) |v| @floatCast(try asNum(v)) else default_output_multiplier;
    const softcap: f32 = if (text.get("final_logit_softcapping")) |v| @floatCast(try asNum(v)) else default_softcap;
    if (!(rms_eps > 0 and post_eps > 0 and qk_scale > 0 and out_mult > 0 and softcap > 0)) return error.BadMuseGlimmerConfig;

    var cfg: Config = .{
        .scheme = scheme,
        .context = @intCast(max_pos),
        .has_vision = root.get("vision_config") != null,
        .text_prefix = is_mm,
        .rms_norm_eps = rms_eps,
        .post_norm_eps = post_eps,
        .qk_scale_factor = qk_scale,
        .output_multiplier = out_mult,
        .final_logit_softcapping = softcap,
    };
    if (text.get("eos_token_id")) |v| try parseEosVal(v, &cfg);
    return cfg;
}

test "schedule counts 39 sliding and 13 full layers" {
    var f: usize = 0;
    var s: usize = 0;
    for (0..layers) |i| {
        if (isFull(i)) f += 1 else s += 1;
    }
    try std.testing.expectEqual(@as(usize, 13), f);
    try std.testing.expectEqual(@as(usize, 39), s);
    try std.testing.expectEqual(fullLayers(), f);
    try std.testing.expectEqual(slidingLayers(), s);
}

fn makeTestConfig(a: std.mem.Allocator, quant_json: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"model_type\":\"muse_glimmer\",\"dtype\":\"bfloat16\",");
    if (quant_json.len > 0) {
        try out.appendSlice(a, quant_json);
        try out.append(a, ',');
    }
    try out.appendSlice(a, "\"vision_config\":{\"model_type\":\"muse_glimmer_vision\"},\"text_config\":{\"model_type\":\"muse_glimmer_text\",\"hidden_size\":6656,\"intermediate_size\":19968,\"num_hidden_layers\":52,\"num_attention_heads\":32,\"num_key_value_heads\":2,\"head_dim\":128,\"vocab_size\":202048,\"sliding_window\":2048,\"max_position_embeddings\":1048576,\"attention_bias\":false,\"tie_word_embeddings\":false,\"hidden_activation\":\"silu\",\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"qk_scale_factor\":3.87,\"output_multiplier\":0.19611613513818404,\"final_logit_softcapping\":20.0,\"eos_token_id\":200001,\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":500000.0},\"layer_types\":[");
    for (0..layers) |i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, if (isFull(i)) "\"full_attention\"" else "\"sliding_attention\"");
    }
    try out.appendSlice(a, "],\"layer_rope_theta\":[");
    for (0..layers) |i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, if (isFull(i)) "0" else "500000.0");
    }
    try out.appendSlice(a, "]}}");
    return out.toOwnedSlice(a);
}

test "parse admits BF16 and ModelOpt NVFP4 Muse Glimmer 1.5 configs and refuses bad quant" {
    const a = std.testing.allocator;
    const bf16_json = try makeTestConfig(a, "");
    defer a.free(bf16_json);
    const c_bf16 = try parse(a, bf16_json);
    try std.testing.expectEqual(Scheme.bf16, c_bf16.scheme);
    try std.testing.expect(c_bf16.has_vision);
    try std.testing.expectEqual(@as(usize, 1048576), c_bf16.context);

    const nvfp4_json = try makeTestConfig(a, "\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"kv_cache_quant_algo\":null,\"quantized_layers\":{\"model.language_model.layers.0.mlp.gate_proj\":{\"quant_algo\":\"NVFP4\",\"group_size\":16},\"model.language_model.layers.0.self_attn.q_proj\":{\"quant_algo\":\"W4A16_NVFP4\",\"group_size\":16},\"model.vision_tower.layers.0.attn.q_proj\":{\"quant_algo\":\"MXFP8\",\"group_size\":32}}}");
    defer a.free(nvfp4_json);
    const c_fp4 = try parse(a, nvfp4_json);
    try std.testing.expectEqual(Scheme.nvfp4, c_fp4.scheme);

    const bad_q = try makeTestConfig(a, "\"quantization_config\":{\"quant_method\":\"gptq\",\"bits\":4}");
    defer a.free(bad_q);
    try std.testing.expectError(error.UnsupportedMuseGlimmerQuantization, parse(a, bad_q));
}

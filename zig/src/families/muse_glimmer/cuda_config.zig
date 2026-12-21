//! Muse-Glimmer-1.5-30B CUDA text configuration parser and hybrid geometry validator.
const std = @import("std");

pub const model_type = "muse_glimmer";
pub const text_type = "muse_glimmer_text";
pub const text_prefix = "model.language_model.";
pub const bare_prefix = "model.";
pub const max_layers: usize = 64;
pub const max_hidden: usize = 65536;
pub const max_intermediate: usize = 262144;
pub const max_vocab: usize = 2_000_000;
pub const max_heads: usize = 512;
pub const max_position_cap: usize = 16_777_216;
pub const default_softcap_clamp: f32 = 15.0;

pub const Dtype = enum(u8) {
    bf16 = 0,
    fp16 = 1,

    pub fn byteSize(d: Dtype) usize {
        _ = d;
        return 2;
    }

    pub fn isFp16(d: Dtype) i32 {
        return if (d == .fp16) 1 else 0;
    }

    pub fn parse(raw: []const u8) !Dtype {
        if (std.mem.eql(u8, raw, "bfloat16") or std.mem.eql(u8, raw, "BF16") or std.mem.eql(u8, raw, "bf16")) {
            return .bf16;
        }
        if (std.mem.eql(u8, raw, "float16") or std.mem.eql(u8, raw, "F16") or std.mem.eql(u8, raw, "fp16")) {
            return .fp16;
        }
        return error.UnsupportedDtype;
    }
};

pub const Quant = enum(u8) { none, fractional_q4, modelopt_nvfp4, exl3 };
pub const q4_group_size: usize = 256;
/// ModelOpt NVFP4 inputs per e4m3 block scale; the lane packs inputs 64 at a time.
pub const nvfp4_group_size: usize = 16;
pub const nvfp4_lane_inputs: usize = 64;
pub const exl3_block_size: usize = 128;

pub const LayerKind = enum(u8) { sliding, full };

/// This rank's place under --tp: rank `rank` of `world` (1: one GPU).
pub const Tp = struct {
    rank: u32 = 0,
    world: u32 = 1,

    /// The first of the full model's KV heads this rank holds (ranks past the KV head count share one).
    pub fn kvHead0(p: Tp, full_kv_heads: usize) usize {
        return @as(usize, p.rank) * full_kv_heads / p.world;
    }
};

pub const Config = struct {
    layers: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    vocab: usize,
    max_position: usize,
    sliding_window: usize,
    dtype: Dtype = .bf16,
    quant: Quant = .none,
    layer_kind: [max_layers]LayerKind = @splat(.sliding),
    layer_theta: [max_layers]f64 = @splat(0.0),
    rms_norm_eps: f64,
    post_norm_eps: f64,
    qk_scale_factor: f64,
    output_multiplier: f64,
    final_logit_softcapping: f64,
    bos_token_id: u32 = 200000,
    pad_token_id: u32 = 200018,
    eos: [8]u32 = @splat(0),
    eos_len: usize = 0,
    is_multimodal: bool = true,
    has_vision_config: bool = false,
    tp: Tp = .{},

    /// Rank `tp.rank`'s share at --tp 2 or 4 (NVFP4 only): its query heads, KV heads (repeated past two) and MLP rows.
    pub fn local(c: *const Config, tp: Tp) !Config {
        if (tp.world == 1) return c.*;
        if ((tp.world != 2 and tp.world != 4) or tp.rank >= tp.world) return error.UnsupportedTp;
        if (c.quant != .modelopt_nvfp4) return error.TpNeedsNvfp4;
        const w: usize = tp.world;
        if (c.heads % w != 0 or (c.kv_heads % w != 0 and w % c.kv_heads != 0)) return error.UnsupportedTp;
        if (c.intermediate % (w * nvfp4_lane_inputs) != 0 or (c.heads / w * c.head_dim) % nvfp4_lane_inputs != 0) return error.UnsupportedTp;
        // the ranks' sums meet in tf_mg_post_norm_residual_fused, whose split-partial path holds a row in registers
        if (c.hidden % 4 != 0 or c.hidden / 4 > 2048) return error.UnsupportedTp;
        var l = c.*;
        l.heads = c.heads / w;
        l.kv_heads = @max(1, c.kv_heads / w);
        l.intermediate = c.intermediate / w;
        l.tp = tp;
        return l;
    }

    pub fn tensorPrefix(c: *const Config) []const u8 {
        return if (c.is_multimodal) text_prefix else bare_prefix;
    }

    pub fn isFull(c: *const Config, layer: usize) bool {
        return c.layer_kind[layer] == .full;
    }

    pub fn usesRope(c: *const Config, layer: usize) bool {
        return c.layer_theta[layer] > 0.0;
    }

    pub fn slidingCount(c: *const Config) usize {
        var n: usize = 0;
        for (c.layer_kind[0..c.layers]) |k| n += @intFromBool(k == .sliding);
        return n;
    }

    pub fn fullCount(c: *const Config) usize {
        var n: usize = 0;
        for (c.layer_kind[0..c.layers]) |k| n += @intFromBool(k == .full);
        return n;
    }

    pub fn gqaRatio(c: *const Config) usize {
        return c.heads / c.kv_heads;
    }

    /// Attention softmax scale (1 / sqrt(head_dim)); qk_scale_factor is applied to Q in QK-norm.
    pub fn smScale(c: *const Config) f64 {
        return 1.0 / @sqrt(@as(f64, @floatFromInt(c.head_dim)));
    }

    pub fn smScaleF32(c: *const Config) f32 {
        return @floatCast(c.smScale());
    }

    pub fn isEos(c: *const Config, token: u32) bool {
        return std.mem.indexOfScalar(u32, c.eos[0..c.eos_len], token) != null;
    }

    /// Inclusive start position attended by a query at `pos` on `layer`.
    pub fn windowStart(c: *const Config, layer: usize, pos: u64) u64 {
        if (c.isFull(layer)) return 0;
        const win: u64 = @intCast(c.sliding_window);
        return if (pos >= win) pos - win + 1 else 0;
    }

    /// Number of KV token slots allocated for `layer` at `context` tokens.
    pub fn kvSlotCount(c: *const Config, layer: usize, context: usize) u64 {
        if (c.isFull(layer)) return @intCast(context);
        return @intCast(@min(context, c.sliding_window));
    }

    /// Physical KV cache slot index for token position `pos` on `layer`.
    pub fn kvSlotIndex(c: *const Config, layer: usize, pos: u64) u64 {
        if (c.isFull(layer)) return pos;
        return pos % @as(u64, @intCast(c.sliding_window));
    }

    /// Parse multimodal `muse_glimmer` (unwrapping `text_config`) or standalone `muse_glimmer_text`.
    pub fn parse(gpa: std.mem.Allocator, config_json: []const u8, generation_json: ?[]const u8) !Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, config_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadConfig;
        const top = parsed.value.object;
        const top_mt = jsonStr(top, "model_type") orelse return error.MissingField;
        const is_multimodal = std.mem.eql(u8, top_mt, model_type);
        const is_text_only = std.mem.eql(u8, top_mt, text_type);
        if (!is_multimodal and !is_text_only) return error.UnsupportedModelType;
        const top_quant = try parseQuant(top);
        const text = blk: {
            if (is_multimodal) {
                const tc = top.get("text_config") orelse return error.MissingField;
                if (tc != .object) return error.BadConfig;
                if (tc.object.get("model_type")) |mt_val| {
                    if (mt_val != .string) return error.BadConfig;
                    if (!std.mem.eql(u8, mt_val.string, text_type)) return error.UnsupportedModelType;
                }
                break :blk tc.object;
            }
            break :blk top;
        };
        const text_quant = try parseQuant(text);
        if (top_quant != .none and text_quant != .none and top_quant != text_quant) return error.UnsupportedDtype;
        const quant = if (top_quant != .none) top_quant else text_quant;
        if (top.get("vision_config")) |vc| if (vc != .null and vc != .object) return error.BadConfig;
        const dtype_raw = jsonStr(top, "dtype") orelse jsonStr(top, "torch_dtype") orelse
            jsonStr(text, "dtype") orelse jsonStr(text, "torch_dtype") orelse "bfloat16";
        const dtype = try Dtype.parse(dtype_raw);
        if (jsonBool(text, "attention_bias")) return error.Unsupported;
        if (jsonBool(text, "tie_word_embeddings")) return error.Unsupported;
        const act = jsonStr(text, "hidden_activation") orelse jsonStr(text, "hidden_act") orelse "silu";
        if (!std.mem.eql(u8, act, "silu")) return error.UnsupportedActivation;
        var default_theta: f64 = 500000.0;
        if (text.get("rope_parameters")) |rp| {
            if (rp != .null) {
                if (rp != .object) return error.UnsupportedRope;
                const rtype = jsonStr(rp.object, "rope_type") orelse "default";
                if (!std.mem.eql(u8, rtype, "default")) return error.UnsupportedRope;
                if (rp.object.get("rope_theta")) |rt| default_theta = try jsonNum(rt);
            }
        }
        var cfg: Config = .{
            .layers = try needUsize(text, "num_hidden_layers"),
            .hidden = try needUsize(text, "hidden_size"),
            .heads = try needUsize(text, "num_attention_heads"),
            .kv_heads = try needUsize(text, "num_key_value_heads"),
            .head_dim = try needUsize(text, "head_dim"),
            .intermediate = try needUsize(text, "intermediate_size"),
            .vocab = try needUsize(text, "vocab_size"),
            .max_position = try needUsize(text, "max_position_embeddings"),
            .sliding_window = try needUsize(text, "sliding_window"),
            .dtype = dtype,
            .quant = quant,
            .rms_norm_eps = try needNum(text, "rms_norm_eps"),
            .post_norm_eps = if (text.get("post_norm_eps")) |v| try jsonNum(v) else try needNum(text, "rms_norm_eps"),
            .qk_scale_factor = if (text.get("qk_scale_factor")) |v| try jsonNum(v) else 1.0,
            .output_multiplier = if (text.get("output_multiplier")) |v| try jsonNum(v) else 1.0,
            .final_logit_softcapping = if (text.get("final_logit_softcapping")) |v| try jsonNum(v) else 0.0,
            .bos_token_id = try optU32(text, "bos_token_id", 200000),
            .pad_token_id = try optU32(text, "pad_token_id", 200018),
            .is_multimodal = is_multimodal,
            .has_vision_config = hasNonNull(top, "vision_config"),
        };
        try validateGeometry(&cfg);
        try parseLayerPattern(&cfg, text, default_theta);
        if (text.get("eos_token_id")) |v| try cfg.addEos(v);
        if (generation_json) |gjson| {
            const gp = try std.json.parseFromSlice(std.json.Value, gpa, gjson, .{});
            defer gp.deinit();
            if (gp.value != .object) return error.BadConfig;
            if (gp.value.object.get("eos_token_id")) |v| try cfg.addEos(v);
        }
        return cfg;
    }

    /// Read and validate `config.json` (and optional `generation_config.json`) from a checkpoint directory.
    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(64 << 20));
        defer gpa.free(cfg_text);
        const gen_path = try std.fs.path.join(gpa, &.{ dir, "generation_config.json" });
        defer gpa.free(gen_path);
        const gen_text: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, gen_path, gpa, .limited(1 << 20)) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
        defer if (gen_text) |g| gpa.free(g);
        return parse(gpa, cfg_text, gen_text);
    }

    fn addEos(c: *Config, v: std.json.Value) !void {
        switch (v) {
            .null => {},
            .integer => |i| c.pushEos(try checkedU32(i)),
            .array => |arr| for (arr.items) |item| {
                if (item != .integer) return error.InvalidConfig;
                c.pushEos(try checkedU32(item.integer));
            },
            else => return error.InvalidConfig,
        }
    }

    fn pushEos(c: *Config, tok: u32) void {
        if (c.isEos(tok) or c.eos_len >= c.eos.len) return;
        c.eos[c.eos_len] = tok;
        c.eos_len += 1;
    }
};

fn validateGeometry(c: *const Config) !void {
    if (c.layers == 0 or c.layers > max_layers) return error.TooManyLayers;
    if (c.hidden == 0 or c.hidden > max_hidden) return error.InvalidConfig;
    if (c.intermediate == 0 or c.intermediate > max_intermediate) return error.InvalidConfig;
    if (c.vocab == 0 or c.vocab > max_vocab) return error.InvalidConfig;
    if (c.max_position == 0 or c.max_position > max_position_cap) return error.InvalidConfig;
    if (c.sliding_window == 0 or c.sliding_window > c.max_position) return error.InvalidConfig;
    if (c.head_dim != 128) return error.HeadDim;
    if (c.heads == 0 or c.heads > max_heads or c.kv_heads == 0 or c.kv_heads > max_heads) return error.GroupSize;
    if (c.heads % c.kv_heads != 0 or c.heads / c.kv_heads > 32) return error.GroupSize;
    if (c.quant == .fractional_q4) {
        if (c.dtype != .bf16) return error.UnsupportedDtype;
        if (c.hidden % q4_group_size != 0 or c.intermediate % q4_group_size != 0) return error.InvalidConfig;
        if ((c.heads * c.head_dim) % q4_group_size != 0 or (c.kv_heads * c.head_dim) % q4_group_size != 0) return error.InvalidConfig;
    } else if (c.quant == .exl3) {
        if (c.dtype != .bf16) return error.UnsupportedDtype;
        if (c.hidden % exl3_block_size != 0 or c.intermediate % exl3_block_size != 0) return error.InvalidConfig;
        if ((c.heads * c.head_dim) % exl3_block_size != 0 or (c.kv_heads * c.head_dim) % exl3_block_size != 0) return error.InvalidConfig;
    }
    if (c.quant == .modelopt_nvfp4) {
        if (c.dtype != .bf16) return error.UnsupportedDtype;
        if (c.hidden % nvfp4_lane_inputs != 0 or c.intermediate % nvfp4_lane_inputs != 0) return error.InvalidConfig;
        if ((c.heads * c.head_dim) % nvfp4_lane_inputs != 0) return error.InvalidConfig;
    }
    if (!(c.rms_norm_eps > 0.0 and std.math.isFinite(c.rms_norm_eps))) return error.InvalidConfig;
    if (!(c.post_norm_eps > 0.0 and std.math.isFinite(c.post_norm_eps))) return error.InvalidConfig;
    if (!(c.qk_scale_factor > 0.0 and std.math.isFinite(c.qk_scale_factor))) return error.InvalidConfig;
    if (!(c.output_multiplier > 0.0 and std.math.isFinite(c.output_multiplier))) return error.InvalidConfig;
    if (!(c.final_logit_softcapping >= 0.0 and std.math.isFinite(c.final_logit_softcapping))) return error.InvalidConfig;
}

fn parseLayerPattern(c: *Config, text: std.json.ObjectMap, default_theta: f64) !void {
    const types_val = text.get("layer_types") orelse return error.MissingField;
    if (types_val != .array or types_val.array.items.len != c.layers) return error.LayerPattern;
    const thetas_opt: ?[]const std.json.Value = blk: {
        const tv = text.get("layer_rope_theta") orelse break :blk null;
        if (tv != .array or tv.array.items.len != c.layers) return error.LayerPattern;
        break :blk tv.array.items;
    };
    for (types_val.array.items, 0..) |item, i| {
        if (item != .string) return error.LayerPattern;
        if (std.mem.eql(u8, item.string, "sliding_attention")) {
            c.layer_kind[i] = .sliding;
            const th = if (thetas_opt) |ts| try jsonNum(ts[i]) else default_theta;
            if (!(th > 0.0 and std.math.isFinite(th))) return error.UnsupportedRope;
            c.layer_theta[i] = th;
        } else if (std.mem.eql(u8, item.string, "full_attention")) {
            c.layer_kind[i] = .full;
            const th = if (thetas_opt) |ts| try jsonNum(ts[i]) else 0.0;
            if (th != 0.0) return error.UnsupportedRope;
            c.layer_theta[i] = 0.0;
        } else return error.LayerPattern;
    }
    if (c.slidingCount() == 0 or c.fullCount() == 0) return error.LayerPattern;
}

fn hasNonNull(o: std.json.ObjectMap, k: []const u8) bool {
    const v = o.get(k) orelse return false;
    return v != .null;
}

fn checkedU32(i: i64) !u32 {
    if (i < 0 or i > std.math.maxInt(u32)) return error.InvalidConfig;
    return @intCast(i);
}

fn optU32(o: std.json.ObjectMap, k: []const u8, default: u32) !u32 {
    const v = o.get(k) orelse return default;
    return switch (v) {
        .null => default,
        .integer => |i| checkedU32(i),
        else => error.InvalidConfig,
    };
}

fn jsonStr(o: std.json.ObjectMap, k: []const u8) ?[]const u8 {
    const v = o.get(k) orelse return null;
    return if (v == .string) v.string else null;
}

fn jsonBool(o: std.json.ObjectMap, k: []const u8) bool {
    const v = o.get(k) orelse return false;
    return v == .bool and v.bool;
}

fn jsonUsize(o: std.json.ObjectMap, k: []const u8) ?usize {
    const v = o.get(k) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}

fn needUsize(o: std.json.ObjectMap, k: []const u8) !usize {
    return jsonUsize(o, k) orelse error.MissingField;
}

fn jsonNum(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return error.BadConfig,
        else => error.BadConfig,
    };
}

fn needNum(o: std.json.ObjectMap, k: []const u8) !f64 {
    return jsonNum(o.get(k) orelse return error.MissingField);
}

fn parseQuant(o: std.json.ObjectMap) !Quant {
    if (hasNonNull(o, "quantization")) return error.UnsupportedDtype;
    const qv = o.get("quantization_config") orelse return .none;
    if (qv == .null) return .none;
    if (qv != .object) return error.UnsupportedDtype;
    const qo = qv.object;
    const method = jsonStr(qo, "quant_method") orelse return error.UnsupportedDtype;
    if (std.mem.eql(u8, method, "modelopt")) return parseModelOpt(qo);
    if (std.mem.eql(u8, method, "exl3")) {
        if (jsonStr(qo, "codebook")) |cb| {
            if (!std.mem.eql(u8, cb, "mcg") and !std.mem.eql(u8, cb, "mul1") and !std.mem.eql(u8, cb, "inst3")) {
                return error.UnsupportedDtype;
            }
        }
        return .exl3;
    }
    if (!std.mem.eql(u8, method, "fractional_q4")) return error.UnsupportedDtype;
    const bits = jsonUsize(qo, "bits") orelse return error.UnsupportedDtype;
    const gs = jsonUsize(qo, "group_size") orelse return error.UnsupportedDtype;
    const fmt = jsonStr(qo, "format") orelse "packed";
    if (bits != 4 or gs != q4_group_size or !std.mem.eql(u8, fmt, "packed")) return error.UnsupportedDtype;
    return .fractional_q4;
}

/// ModelOpt NVFP4 weights (one recipe, or MIXED_PRECISION checked module by module at load) and no KV quantization.
fn parseModelOpt(qo: std.json.ObjectMap) !Quant {
    if (hasNonNull(qo, "kv_cache_quant_algo")) return error.UnsupportedDtype;
    const algo = jsonStr(qo, "quant_algo") orelse return error.UnsupportedDtype;
    if (std.mem.eql(u8, algo, "MIXED_PRECISION")) return .modelopt_nvfp4;
    if (!std.mem.eql(u8, algo, "NVFP4") and !std.mem.eql(u8, algo, "W4A16_NVFP4")) return error.UnsupportedDtype;
    if (qo.get("group_size") != null and jsonUsize(qo, "group_size") != nvfp4_group_size) return error.UnsupportedDtype;
    return .modelopt_nvfp4;
}

test "Config.parse refuses overflowing head counts before quantized dim checks" {
    const hostile =
        \\{"model_type": "muse_glimmer", "quantization_config": {"quant_method": "exl3"}, "text_config": {
        \\  "torch_dtype": "bfloat16", "hidden_activation": "silu",
        \\  "num_hidden_layers": 2, "hidden_size": 128, "intermediate_size": 128,
        \\  "num_attention_heads": 200000000000000000, "num_key_value_heads": 2, "head_dim": 128,
        \\  "vocab_size": 1024, "max_position_embeddings": 2048, "sliding_window": 1024,
        \\  "rms_norm_eps": 1e-5, "layer_types": ["sliding_attention", "full_attention"]
        \\}}
    ;
    try std.testing.expectError(error.GroupSize, Config.parse(std.testing.allocator, hostile, null));
}

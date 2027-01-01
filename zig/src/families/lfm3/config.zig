//! Admission for LFM3-1.7B and LFM3-VL-2B MLX checkpoints; this parser does not advertise an engine.
const std = @import("std");
const cf = @import("config_fields").Family(error.BadLfm3Config);
const rope_freq = @import("rope_freq");

pub const hidden = 2048;
pub const vocab = 128000;
pub const layers = 24;
pub const intermediate = 7680;
pub const conv_taps = 7;
pub const query_heads = 16;
pub const kv_heads = 4;
pub const head_dim = 128;
pub const sliding_window = 256;
pub const eps: f32 = 1e-5;
pub const Kind = enum { text, vision_language };
pub const LayerType = enum {
    conv,
    full_attention,
    sliding_attention,

    /// Keys before a row its attention reads: the sliding window, or 0 for every one (a conv layer reads none).
    pub fn window(t: LayerType) usize {
        return if (t == .sliding_attention) sliding_window else 0;
    }
};

pub const Rotary = struct {
    theta: f32,
    partial: f32,

    /// RoPE's inverse frequencies as torch's float32 rows: 1 / theta^(2i / 128) rotated, zero past them (cos 1, sin 0).
    pub fn inverseFrequencies(rot: Rotary) [head_dim / 2]f32 {
        var out: [head_dim / 2]f32 = undefined;
        const half: f32 = @floatFromInt(head_dim / 2);
        const scaled = rot.partial * half;
        const angles: usize = if (!std.math.isFinite(scaled) or scaled <= 0)
            0
        else if (scaled >= half)
            head_dim / 2
        else
            @intFromFloat(scaled);
        rope_freq.proportional(@as(f64, rot.theta), head_dim, angles, &out);
        return out;
    }
};

pub const schedule: [layers]LayerType = .{
    .conv,              .conv, .full_attention,    .conv, .sliding_attention, .conv,
    .full_attention,    .conv, .sliding_attention, .conv, .full_attention,    .conv,
    .sliding_attention, .conv, .full_attention,    .conv, .sliding_attention, .conv,
    .full_attention,    .conv, .sliding_attention, .conv, .full_attention,    .conv,
};

/// Layers of `kind` in the admitted schedule.
pub fn count(kind: LayerType) usize {
    var n: usize = 0;
    for (schedule) |t| n += @intFromBool(t == kind);
    return n;
}

/// Keys a sliding layer's ring holds when `rows` rows are written before the first of them reads its window back.
pub fn ring(rows: usize) usize {
    return sliding_window + rows;
}

pub const Width = struct { bits: u8, group: u16 };
/// The projections' storage: MLX affine at `quant`'s widths, ModelOpt NVFP4 (FFN) or block FP8 (FFN, q/k/v/o).
pub const Scheme = enum { mlx_affine, modelopt_nvfp4, fp8_block };
/// The width `quant` reports for a ModelOpt NVFP4 export (its FFN): 4 bits in groups of 16.
pub const nvfp4_width: Width = .{ .bits = 4, .group = 16 };
/// The width `quant` reports for a block FP8 export: 8 bits, one scale a 128 x 128 block.
pub const fp8_width: Width = .{ .bits = 8, .group = 128 };
/// The rows and inputs a block FP8 scale covers.
pub const fp8_block = 128;
pub const Quant = struct {
    global: Width,
    modules: std.StringHashMapUnmanaged(Width) = .empty,

    pub fn width(self: *const Quant, key: []const u8) Width {
        return self.modules.get(canonical(key)) orelse self.global;
    }
};

fn canonical(key: []const u8) []const u8 {
    var k = key;
    if (std.mem.endsWith(u8, k, ".weight")) k = k[0 .. k.len - 7];
    for ([_][]const u8{ "model.language_model.", "language_model.", "text_model.", "model." }) |prefix| {
        if (std.mem.startsWith(u8, k, prefix)) k = k[prefix.len..];
    }
    return k;
}

fn projection(key: []const u8) bool {
    const k = canonical(key);
    if (std.mem.eql(u8, k, "embed_tokens")) return true;
    if (!std.mem.startsWith(u8, k, "layers.")) return false;
    const tail = k[7..];
    const dot = std.mem.indexOfScalar(u8, tail, '.') orelse return false;
    if (dot == 0 or (dot > 1 and tail[0] == '0')) return false;
    for (tail[0..dot]) |digit| if (digit < '0' or digit > '9') return false;
    const index = std.fmt.parseInt(usize, tail[0..dot], 10) catch return false;
    if (index >= layers) return false;
    const name = tail[dot + 1 ..];
    const mixer = schedule[index];
    const names: []const []const u8 = if (mixer == .conv)
        &.{ "conv.in_proj", "conv.out_proj", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3" }
    else
        &.{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.gate_proj", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3" };
    for (names) |name_| if (std.mem.eql(u8, name, name_)) return true;
    return false;
}

fn quantWidth(o: std.json.ObjectMap) !Width {
    const bits = try integer(o, "bits");
    const group = try integer(o, "group_size");
    if (o.get("mode")) |mode| {
        if (mode != .string or !std.mem.eql(u8, mode.string, "affine")) return error.UnsupportedLfm3Quantization;
    }
    const w: Width = .{
        .bits = std.math.cast(u8, bits) orelse return error.UnsupportedLfm3Quantization,
        .group = std.math.cast(u16, group) orelse return error.UnsupportedLfm3Quantization,
    };
    try width(w);
    return w;
}

pub const Config = struct {
    arena: std.heap.ArenaAllocator,
    kind: Kind,
    context: usize,
    layer_types: [layers]LayerType = schedule,
    full_rotary: Rotary = .{ .theta = 1e6, .partial = 0.5 },
    sliding_rotary: Rotary = .{ .theta = 1e4, .partial = 1 },
    scheme: Scheme = .mlx_affine,
    quant: Quant,

    pub fn deinit(self: *Config) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn width(self: *const Config, key: []const u8) !Width {
        return self.quant.width(key);
    }

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
        defer gpa.free(bytes);
        return parse(gpa, bytes);
    }
};

const Object = std.json.ObjectMap;

const object = cf.object;

fn field(o: Object, key: []const u8) !std.json.Value {
    return o.get(key) orelse error.BadLfm3Config;
}

fn integer(o: Object, key: []const u8) !usize {
    return cf.int(usize, o, key, .{ .min = 1 });
}

fn string(o: Object, key: []const u8, expected: []const u8) !void {
    const v = try field(o, key);
    if (v != .string or !std.mem.eql(u8, v.string, expected)) return error.UnsupportedLfm3Config;
}

fn boolean(o: Object, key: []const u8, expected: bool) !void {
    const v = try field(o, key);
    if (v != .bool or v.bool != expected) return error.UnsupportedLfm3Config;
}

fn number(o: Object, key: []const u8, expected: f64) !void {
    if (try cf.floatField(o, key) != expected) return error.UnsupportedLfm3Config;
}

fn geometry(o: Object, dims: anytype) !void {
    inline for (dims) |d| if (try integer(o, d[0]) != d[1]) return error.UnsupportedLfm3Geometry;
}

fn layerTypes(o: Object, expected: []const LayerType) !void {
    const v = try field(o, "layer_types");
    if (v != .array or v.array.items.len != expected.len) return error.UnsupportedLfm3LayerSchedule;
    for (v.array.items, expected) |actual, wanted| {
        if (actual != .string or !std.mem.eql(u8, actual.string, @tagName(wanted)))
            return error.UnsupportedLfm3LayerSchedule;
    }
}

fn text(o: Object, kind: Kind) !usize {
    try string(o, "model_type", "lfm3");
    try geometry(o, .{
        .{ "hidden_size", hidden },             .{ "vocab_size", vocab },       .{ "num_hidden_layers", layers },
        .{ "intermediate_size", intermediate }, .{ "conv_L_cache", conv_taps }, .{ "num_attention_heads", query_heads },
        .{ "num_key_value_heads", kv_heads },   .{ "head_dim", head_dim },      .{ "sliding_window", sliding_window },
    });
    try boolean(o, "conv_bias", false);
    try boolean(o, "tie_word_embeddings", true);
    try boolean(o, "use_sandwich_norm", true);
    try string(o, "dtype", "bfloat16");
    try number(o, "norm_eps", 1e-5);
    try layerTypes(o, &schedule);
    const rope = try object(try field(o, "rope_parameters"));
    if (rope.count() != 2) return error.UnsupportedLfm3Rotary;
    const full = try object(try field(rope, "full_attention"));
    const sliding = try object(try field(rope, "sliding_attention"));
    try rotary(full, 1e6, 0.5);
    try rotary(sliding, 1e4, 1);
    const context = try integer(o, "max_position_embeddings");
    if (context != @as(usize, if (kind == .text) 262144 else 128000)) return error.UnsupportedLfm3Context;
    return context;
}

fn rotary(o: Object, theta: f64, partial: f64) !void {
    try string(o, "rope_type", "default");
    try number(o, "rope_theta", theta);
    if (o.contains("partial_rotary_factor")) try number(o, "partial_rotary_factor", partial) else if (partial != 1)
        return error.UnsupportedLfm3Rotary;
    var it = o.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        if (!std.mem.eql(u8, k, "rope_type") and !std.mem.eql(u8, k, "rope_theta") and
            !std.mem.eql(u8, k, "partial_rotary_factor")) return error.UnsupportedLfm3Rotary;
    }
}

fn vision(root: Object) !void {
    try boolean(root, "tie_word_embeddings", true);
    try boolean(root, "projector_bias", true);
    try string(root, "projector_hidden_act", "gelu");
    try number(root, "projector_layer_norm_eps", 1e-6);
    try geometry(root, .{
        .{ "downsample_factor", 2 },   .{ "projector_hidden_size", 4096 },   .{ "image_token_id", 125030 },
        .{ "video_token_id", 125029 }, .{ "vision_start_token_id", 125009 }, .{ "vision_end_token_id", 125010 },
    });
    const o = try object(try field(root, "vision_config"));
    try string(o, "model_type", "lfm3_vl_vision");
    try string(o, "dtype", "bfloat16");
    try number(o, "norm_eps", 1e-5);
    try geometry(o, .{
        .{ "hidden_size", 1024 },       .{ "intermediate_size", 2560 }, .{ "num_hidden_layers", 14 },
        .{ "num_attention_heads", 16 }, .{ "num_key_value_heads", 8 },  .{ "in_channels", 3 },
        .{ "conv_kernel_size", 3 },     .{ "patch_size", 16 },          .{ "spatial_merge_size", 2 },
        .{ "temporal_patch_size", 2 },
    });
    try layerTypes(o, &.{ .conv, .conv, .full_attention, .conv, .full_attention, .conv, .full_attention, .conv, .full_attention, .conv, .full_attention, .conv, .full_attention, .conv });
    const rope = try object(try field(o, "rope_parameters"));
    try string(rope, "rope_type", "axial");
    try number(rope, "rope_theta", 1e6);
    if (rope.count() != 2) return error.UnsupportedLfm3Rotary;
}

fn quantization(a: std.mem.Allocator, value: std.json.Value) !Quant {
    const o = try object(value);
    var it = o.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        if (std.mem.eql(u8, key, "bits") or std.mem.eql(u8, key, "group_size") or std.mem.eql(u8, key, "mode")) continue;
        if (e.value_ptr.* != .object) return error.UnsupportedLfm3Quantization;
        const entry = e.value_ptr.object;
        if (entry.count() < 2 or entry.count() > 3) return error.UnsupportedLfm3Quantization;
        var fields = entry.iterator();
        while (fields.next()) |f| {
            const k = f.key_ptr.*;
            if (!std.mem.eql(u8, k, "bits") and !std.mem.eql(u8, k, "group_size") and !std.mem.eql(u8, k, "mode"))
                return error.UnsupportedLfm3Quantization;
        }
        if (!projection(key)) return error.UnsupportedLfm3Quantization;
    }
    var q: Quant = .{ .global = try quantWidth(o) };
    it = o.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .object) continue;
        const w = try quantWidth(e.value_ptr.object);
        const slot = try q.modules.getOrPut(a, canonical(e.key_ptr.*));
        if (slot.found_existing and !std.meta.eql(slot.value_ptr.*, w)) return error.UnsupportedLfm3Quantization;
        slot.value_ptr.* = w;
    }
    return q;
}

/// ModelOpt's NVFP4 text export: true; another quant_method: false; any other recipe or ignore list is refused.
fn modelopt(value: std.json.Value, kind: Kind) !bool {
    const o = try object(value);
    const method = o.get("quant_method") orelse return false;
    if (method != .string or !std.mem.eql(u8, method.string, "modelopt")) return false;
    if (kind != .text or !named(o, "quant_algo", "NVFP4")) return error.UnsupportedLfm3Quantization;
    const groups = try object(try field(o, "config_groups"));
    if (groups.count() != 1) return error.UnsupportedLfm3Quantization;
    const group = try object(groups.values()[0]);
    try fp4(try object(try field(group, "weights")));
    try fp4(try object(try field(group, "input_activations")));
    const targets = try field(group, "targets");
    if (targets != .array or targets.array.items.len != 1 or targets.array.items[0] != .string or
        !std.mem.eql(u8, targets.array.items[0].string, "Linear")) return error.UnsupportedLfm3Quantization;
    try excluded(try field(o, "ignore"));
    return true;
}

/// The compressed-tensors block FP8 text export: true; another quant_method: false; any other recipe is refused.
fn compressed(value: std.json.Value, kind: Kind) !bool {
    const o = try object(value);
    const method = o.get("quant_method") orelse return false;
    if (method != .string or !std.mem.eql(u8, method.string, "compressed-tensors")) return false;
    if (kind != .text or !named(o, "format", "float-quantized")) return error.UnsupportedLfm3Quantization;
    if (o.get("kv_cache_scheme")) |v| if (v != .null) return error.UnsupportedLfm3Quantization;
    const groups = try object(try field(o, "config_groups"));
    if (groups.count() != 1) return error.UnsupportedLfm3Quantization;
    const group = try object(groups.values()[0]);
    const weights = try object(try field(group, "weights"));
    const inputs = try object(try field(group, "input_activations"));
    try fp8(weights, false, "block");
    try fp8(inputs, true, "group");
    const blocks = try field(weights, "block_structure");
    if (blocks != .array or blocks.array.items.len != 2) return error.UnsupportedLfm3Quantization;
    for (blocks.array.items) |b| if (b != .integer or b.integer != fp8_block) return error.UnsupportedLfm3Quantization;
    const in_group = try field(inputs, "group_size");
    if (in_group != .integer or in_group.integer != fp8_block) return error.UnsupportedLfm3Quantization;
    if (group.get("output_activations")) |v| if (v != .null) return error.UnsupportedLfm3Quantization;
    const targets = try field(group, "targets");
    if (targets != .array or targets.array.items.len != 1 or targets.array.items[0] != .string or
        !std.mem.eql(u8, targets.array.items[0].string, "Linear")) return error.UnsupportedLfm3Quantization;
    const ignore = try field(o, "ignore");
    if (ignore != .array or ignore.array.items.len != fp8_ignore.len) return error.UnsupportedLfm3Quantization;
    for (ignore.array.items, fp8_ignore) |item, want| {
        if (item != .string or !std.mem.eql(u8, item.string, want)) return error.UnsupportedLfm3Quantization;
    }
    return true;
}

/// The FP8 export's ignore list as published: the head, the embedding, the convs and the attention gates stay bf16.
const fp8_ignore = [_][]const u8{ "lm_head", "model.embed_tokens", "re:.*\\.gate$", "re:.*\\.(?:conv|short_conv)\\..*", "re:.*\\.self_attn\\.gate_proj$" };

/// A weights or input_activations entry: symmetric e4m3 under `strategy`, dynamic for the inputs only.
fn fp8(o: Object, dynamic: bool, strategy: []const u8) !void {
    const d = o.get("dynamic") orelse return error.UnsupportedLfm3Quantization;
    const bits = o.get("num_bits") orelse return error.UnsupportedLfm3Quantization;
    const sym = o.get("symmetric") orelse return error.UnsupportedLfm3Quantization;
    if (d != .bool or d.bool != dynamic or bits != .integer or bits.integer != 8 or sym != .bool or !sym.bool or
        !named(o, "type", "float") or !named(o, "strategy", strategy)) return error.UnsupportedLfm3Quantization;
}

fn named(o: Object, key: []const u8, expected: []const u8) bool {
    const v = o.get(key) orelse return false;
    return v == .string and std.mem.eql(u8, v.string, expected);
}

/// A weights or input_activations entry: static FP4 (e2m1) in groups of 16.
fn fp4(o: Object) !void {
    const dynamic = o.get("dynamic") orelse return error.UnsupportedLfm3Quantization;
    const bits = o.get("num_bits") orelse return error.UnsupportedLfm3Quantization;
    const group = o.get("group_size") orelse return error.UnsupportedLfm3Quantization;
    if (dynamic != .bool or dynamic.bool or bits != .integer or bits.integer != 4 or group != .integer or
        group.integer != 16 or !named(o, "type", "float")) return error.UnsupportedLfm3Quantization;
}

/// The ignore list as the export writes it: the head, the embedding and every layer's mixer (conv* or self_attn*).
fn excluded(value: std.json.Value) !void {
    if (value != .array or value.array.items.len != layers + 2) return error.UnsupportedLfm3Quantization;
    var seen: [layers + 2]bool = @splat(false);
    for (value.array.items) |item| {
        if (item != .string) return error.UnsupportedLfm3Quantization;
        const at = ignoredAt(item.string) orelse return error.UnsupportedLfm3Quantization;
        if (seen[at]) return error.UnsupportedLfm3Quantization;
        seen[at] = true;
    }
}

/// Where an ignore entry sits: 0 the head, 1 the embedding, 2 + i layer i's mixer; null for any other name.
fn ignoredAt(name: []const u8) ?usize {
    if (std.mem.eql(u8, name, "lm_head")) return 0;
    if (std.mem.eql(u8, name, "model.embed_tokens")) return 1;
    const prefix = "model.layers.";
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const tail = name[prefix.len..];
    const dot = std.mem.indexOfScalar(u8, tail, '.') orelse return null;
    if (dot == 0 or (dot > 1 and tail[0] == '0')) return null;
    const index = std.fmt.parseInt(usize, tail[0..dot], 10) catch return null;
    if (index >= layers) return null;
    const mixer: []const u8 = if (schedule[index] == .conv) "conv*" else "self_attn*";
    return if (std.mem.eql(u8, tail[dot + 1 ..], mixer)) 2 + index else null;
}

fn width(w: Width) !void {
    if ((w.bits != 4 and w.bits != 6 and w.bits != 8) or (w.group != 32 and w.group != 64))
        return error.UnsupportedLfm3Quantization;
}

fn equalQuant(a: Quant, b: Quant) bool {
    if (!std.meta.eql(a.global, b.global) or a.modules.count() != b.modules.count()) return false;
    var it = a.modules.iterator();
    while (it.next()) |e| {
        const other = b.modules.get(e.key_ptr.*) orelse return false;
        if (!std.meta.eql(e.value_ptr.*, other)) return false;
    }
    return true;
}

/// The backends a decoder of this admission runs on.
pub const Backend = enum { metal, cuda, xpu };

/// Whether `backend` serves this scheme: NVFP4 and block FP8 are CUDA's only, Metal and XPU refuse them by name.
pub fn servedOn(config: *const Config, backend: Backend) !void {
    return switch (config.scheme) {
        .mlx_affine => {},
        .modelopt_nvfp4 => switch (backend) {
            .cuda => {},
            .metal => error.Lfm3ModeloptNvfp4NotOnMetal,
            .xpu => error.Lfm3ModeloptNvfp4NotOnXpu,
        },
        .fp8_block => switch (backend) {
            .cuda => {},
            .metal => error.Lfm3Fp8BlockNotOnMetal,
            .xpu => error.Lfm3Fp8BlockNotOnXpu,
        },
    };
}

/// A refusal of `servedOn` worded for the server's problem line; null for any other error.
pub fn servedProblem(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Lfm3ModeloptNvfp4NotOnMetal => "Lfm3ModeloptNvfp4NotOnMetal: LFM3's ModelOpt NVFP4 export is served on CUDA; " ++
            "Metal serves LFM3's MLX affine exports (4, 6 or 8 bits)",
        error.Lfm3ModeloptNvfp4NotOnXpu => "Lfm3ModeloptNvfp4NotOnXpu: LFM3's ModelOpt NVFP4 export is served on CUDA; " ++
            "the Intel GPU engine reads LFM3 in MLX affine 4-bit, group 64",
        error.Lfm3Fp8BlockNotOnMetal => "Lfm3Fp8BlockNotOnMetal: LFM3's block FP8 export is served on CUDA; " ++
            "Metal serves LFM3's MLX affine exports (4, 6 or 8 bits)",
        error.Lfm3Fp8BlockNotOnXpu => "Lfm3Fp8BlockNotOnXpu: LFM3's block FP8 export is served on CUDA; " ++
            "the Intel GPU engine reads LFM3 in MLX affine 4-bit, group 64",
        else => null,
    };
}

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Config {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const root = try object(try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{ .allocate = .alloc_always }));
    const tag = try field(root, "model_type");
    if (tag != .string) return error.BadLfm3Config;
    const kind: Kind = if (std.mem.eql(u8, tag.string, "lfm3")) .text else if (std.mem.eql(u8, tag.string, "lfm3_vl")) .vision_language else return error.UnsupportedLfm3Config;
    const language = if (kind == .text) root else try object(try field(root, "text_config"));
    const context = try text(language, kind);
    if (kind == .vision_language) try vision(root);
    if (root.get("quantization") == null) if (root.get("quantization_config")) |qc| if (try modelopt(qc, kind))
        return .{ .arena = arena, .kind = kind, .context = context, .scheme = .modelopt_nvfp4, .quant = .{ .global = nvfp4_width } };
    if (root.get("quantization") == null) if (root.get("quantization_config")) |qc| if (try compressed(qc, kind))
        return .{ .arena = arena, .kind = kind, .context = context, .scheme = .fp8_block, .quant = .{ .global = fp8_width } };
    const q = try quantization(a, root.get("quantization") orelse root.get("quantization_config") orelse
        return error.UnsupportedLfm3Quantization);
    if (root.get("quantization_config")) |other| {
        if (!equalQuant(q, try quantization(a, other))) return error.UnsupportedLfm3Quantization;
    }
    return .{ .arena = arena, .kind = kind, .context = context, .quant = q };
}

test "Rotary.inverseFrequencies clamps non-finite and out-of-range partial factors safely" {
    const half = head_dim / 2;
    const neg = (Rotary{ .theta = 1_000_000.0, .partial = -1.0 }).inverseFrequencies();
    const nan = (Rotary{ .theta = 1_000_000.0, .partial = std.math.nan(f32) }).inverseFrequencies();
    const inf = (Rotary{ .theta = 1_000_000.0, .partial = std.math.inf(f32) }).inverseFrequencies();
    const over = (Rotary{ .theta = 1_000_000.0, .partial = 4.0 }).inverseFrequencies();
    const full = (Rotary{ .theta = 1_000_000.0, .partial = 1.0 }).inverseFrequencies();
    try std.testing.expectEqual(@as(f32, 0.0), neg[0]);
    try std.testing.expectEqual(@as(f32, 0.0), nan[half - 1]);
    try std.testing.expectEqual(@as(f32, 0.0), inf[0]);
    try std.testing.expectEqualSlices(f32, &full, &over);
}

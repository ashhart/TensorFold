//! Cohere ASR v2 admission from config.json: Conformer encoder, decoder and alignment heads, refusals by name.
const std = @import("std");
const fields = @import("config_fields");

pub const Problem = fields.Problem;
pub const Error = error{ BadConfig, NotCohereAsrV2, Unsupported, Layout };

pub const model_type = "cohere_asr_v2";
pub const architecture = "CohereAsrV2ForConditionalGeneration";

/// The widest dimension a config may give: every product of three stays inside u64.
pub const max_dim = 1 << 16;
pub const max_layers = 256;
pub const max_vocab = 1 << 20;
/// The word boundary head's residual blocks, one per dilation.
pub const max_blocks = 8;
/// The subsampler's strided convolutions: log2 of the subsampling factor.
pub const max_sub_layers = 6;
/// BatchNorm1d's default epsilon, which the encoder's convolution module keeps.
pub const batch_norm_eps: f64 = 1e-5;
/// GroupNorm's default epsilon, which the word boundary head keeps.
pub const group_norm_eps: f64 = 1e-5;

/// The FastConformer encoder: a 2D-conv subsampler, then Macaron blocks with rotary self-attention.
pub const Encoder = struct {
    hidden: u32,
    layers: u32,
    heads: u32,
    head_dim: u32,
    inter: u32,
    eps: f64,
    rope_theta: f64,
    attention_bias: bool,
    mlp_bias: bool,
    conv_bias: bool,
    conv_kernel: u32,
    sub_factor: u32,
    sub_layers: u32,
    sub_channels: u32,
    sub_kernel: u32,
    sub_stride: u32,
    mels: u32,

    pub fn subPad(e: Encoder) usize {
        return (e.sub_kernel - 1) / 2;
    }

    /// One strided subsampling convolution's output length, as torch's Conv2d (and the reference's lengths) give it.
    pub fn convOut(e: Encoder, n: usize) usize {
        const padded = n + 2 * e.subPad();
        if (padded < e.sub_kernel) return 0;
        return (padded - e.sub_kernel) / e.sub_stride + 1;
    }

    /// Encoder frames for `n` mel frames: every strided convolution applied.
    pub fn frames(e: Encoder, n: usize) usize {
        var x = n;
        for (0..e.sub_layers) |_| x = e.convOut(x);
        return x;
    }

    /// The mel axis after the subsampler; admission holds it equal to mels / stride^layers, the linear's width.
    pub fn subWidth(e: Encoder) usize {
        return e.frames(e.mels);
    }

    pub fn attnWidth(e: Encoder) usize {
        return @as(usize, e.heads) * e.head_dim;
    }
};

/// The Transformer decoder: causal GQA self-attention, cross-attention over the projected encoder, SwiGLU.
pub const Decoder = struct {
    vocab: u32,
    hidden: u32,
    inter: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    max_pos: u32,
    eps: f64,
    rope_theta: f64,
    attention_bias: bool,
    mlp_bias: bool,

    pub fn qWidth(d: Decoder) usize {
        return @as(usize, d.heads) * d.head_dim;
    }

    pub fn kvWidth(d: Decoder) usize {
        return @as(usize, d.kv_heads) * d.head_dim;
    }
};

/// The word timestamp (CTC) head and the word boundary head, which read two encoder blocks before the final norm.
pub const Alignment = struct {
    timestamp_layer: u32,
    boundary_layer: u32,
    vocab: u32,
    hidden: u32,
    kernel: u32,
    blocks: u32,
    dilations: [max_blocks]u32,
};

pub const Tokens = struct { pad: u32, bos: u32, eos: u32, decoder_start: u32 };

pub const Config = struct {
    encoder: Encoder,
    decoder: Decoder,
    alignment: Alignment,
    tokens: Tokens,
    /// proj_out shares model.decoder.embed_tokens.weight.
    tie: bool,
};

fn say(p: *Problem, comptime fmt: []const u8, args: anytype) void {
    var w: std.Io.Writer = .fixed(&p.bytes);
    w.print(fmt, args) catch {}; // full: the text is cut, not refused
    p.len = w.end;
}

fn refuse(p: *Problem, e: Error, comptime fmt: []const u8, args: anytype) Error {
    say(p, fmt, args);
    return e;
}

fn mapped(e: fields.Error) Error {
    return switch (e) {
        error.BadConfigField => error.BadConfig,
    };
}

/// Every key of the object is one admission reads or one that carries no arithmetic; any other is refused by name.
fn onlyKeys(r: fields.Reader, read: []const []const u8, unread: []const []const u8) Error!void {
    var it = r.object.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        if (oneOf(k, read) or oneOf(k, unread)) continue;
        return refuse(r.problem, error.Unsupported, "{s}: key \"{s}\" is not one Cohere ASR v2 implements", .{ r.source, k });
    }
}

fn oneOf(k: []const u8, set: []const []const u8) bool {
    for (set) |s| if (std.mem.eql(u8, s, k)) return true;
    return false;
}

fn dim(r: fields.Reader, key: []const u8) Error!u32 {
    return r.requiredInt(u32, key, .{ .min = 1, .max = max_dim }) catch |e| mapped(e);
}

fn count(r: fields.Reader, key: []const u8, max: i64) Error!u32 {
    return r.requiredInt(u32, key, .{ .min = 1, .max = max }) catch |e| mapped(e);
}

fn id(r: fields.Reader, key: []const u8) Error!u32 {
    return r.requiredInt(u32, key, .{ .max = max_vocab - 1 }) catch |e| mapped(e);
}

fn flag(r: fields.Reader, key: []const u8) Error!bool {
    const v = r.value(key) catch |e| return mapped(e);
    return fields.flag(v, r.at(key), r.problem) catch |e| mapped(e);
}

fn positive(r: fields.Reader, key: []const u8) Error!f64 {
    const x = r.requiredFloat(key) catch |e| return mapped(e);
    if (!(x > 0) or !std.math.isFinite(x)) return refuse(r.problem, error.BadConfig, "{s}: {s} is {d}, not a positive number", .{ r.source, key, x });
    return x;
}

fn text(r: fields.Reader, key: []const u8) Error![]const u8 {
    const v = r.value(key) catch |e| return mapped(e);
    if (v != .string) return refuse(r.problem, error.BadConfig, "{s}: {s} is not a string", .{ r.source, key });
    return v.string;
}

fn object(r: fields.Reader, key: []const u8, source: []const u8) Error!fields.Reader {
    const v = r.value(key) catch |e| return mapped(e);
    if (v != .object) return refuse(r.problem, error.BadConfig, "{s}: {s} is not an object", .{ r.source, key });
    return .{ .object = v.object, .source = source, .problem = r.problem };
}

/// A key the reference reads one way only: absent (the reference default) or exactly `want`.
fn pinnedText(r: fields.Reader, key: []const u8, want: []const u8, why: []const u8) Error!void {
    if (r.object.get(key) == null) return;
    const got = try text(r, key);
    if (!std.mem.eql(u8, got, want))
        return refuse(r.problem, error.Unsupported, "{s}: {s} is \"{s}\", only \"{s}\" is implemented: {s}", .{ r.source, key, got, want, why });
}

fn pinnedFlag(r: fields.Reader, key: []const u8, want: bool, why: []const u8) Error!void {
    if (r.object.get(key) == null) return;
    if (try flag(r, key) != want)
        return refuse(r.problem, error.Unsupported, "{s}: {s} must be {}: {s}", .{ r.source, key, want, why });
}

/// A training-only knob: absent, or a number from 0 (it is dropout and never applies to inference).
fn dropout(r: fields.Reader, key: []const u8) Error!void {
    const v = (r.optionalFloat(key, .absent) catch |e| return mapped(e)) orelse return;
    if (!(v >= 0 and v <= 1)) return refuse(r.problem, error.BadConfig, "{s}: {s} is {d}, outside 0..1", .{ r.source, key, v });
}

/// rope_parameters: {"rope_type": "default", "rope_theta": x}; partial rotary, scaling and any other key refused.
fn ropeTheta(r: fields.Reader, source: []const u8) Error!f64 {
    const y = try object(r, "rope_parameters", source);
    try onlyKeys(y, &.{ "rope_type", "rope_theta", "partial_rotary_factor" }, &.{});
    const kind = try text(y, "rope_type");
    if (!std.mem.eql(u8, kind, "default"))
        return refuse(r.problem, error.Unsupported, "{s}: rope_type is \"{s}\", only \"default\" rotary is implemented", .{ y.source, kind });
    if (y.object.get("partial_rotary_factor") != null) {
        const f = y.requiredFloat("partial_rotary_factor") catch |e| return mapped(e);
        if (f != 1.0) return refuse(r.problem, error.Unsupported, "{s}: partial_rotary_factor is {d}, only full rotary is implemented", .{ y.source, f });
    }
    return positive(y, "rope_theta");
}

fn modelType(r: fields.Reader, want: []const u8) Error!void {
    if (r.object.get("model_type") == null) return;
    const got = try text(r, "model_type");
    if (!std.mem.eql(u8, got, want)) return refuse(r.problem, error.NotCohereAsrV2, "{s}: model_type is \"{s}\", not \"{s}\"", .{ r.source, got, want });
}

const encoder_read = [_][]const u8{
    "hidden_size",             "num_hidden_layers",           "num_attention_heads",       "intermediate_size", "hidden_act",
    "attention_bias",          "mlp_bias",                    "rms_norm_eps",              "rope_parameters",   "convolution_bias",
    "conv_kernel_size",        "subsampling_factor",          "subsampling_conv_channels", "num_mel_bins",      "subsampling_conv_kernel_size",
    "subsampling_conv_stride", "subsampler_hidden_act",       "subsampling_act",           "head_dim",          "num_key_value_heads",
    "attention_output_bias",   "feed_forward_residual_scale", "qk_norm",                   "model_type",        "attention_dropout",
    "max_position_embeddings",
};
const inert = [_][]const u8{ "initializer_range", "transformers_version", "_name_or_path", "use_cache" };

fn encoder(r: fields.Reader) Error!Encoder {
    try onlyKeys(r, &encoder_read, &inert);
    try modelType(r, "cohere_asr_v2_encoder");
    try pinnedText(r, "hidden_act", "silu", "the feed-forward and convolution modules' activation");
    _ = try text(r, "hidden_act");
    try pinnedText(r, "subsampler_hidden_act", "silu", "the reference default the subsampler runs");
    try pinnedText(r, "subsampling_act", "silu", "the subsampler runs subsampler_hidden_act, silu");
    try pinnedFlag(r, "attention_output_bias", true, "the reference's encoder o_proj always has a bias");
    try pinnedFlag(r, "qk_norm", true, "the reference always applies the per-head q/k RMSNorm");
    if (r.object.get("feed_forward_residual_scale") != null) {
        const s = r.requiredFloat("feed_forward_residual_scale") catch |e| return mapped(e);
        if (s != 0.5) return refuse(r.problem, error.Unsupported, "{s}: feed_forward_residual_scale is {d}, the reference adds half of each feed-forward", .{ r.source, s });
    }
    try dropout(r, "attention_dropout");
    // the encoder's rotary table has no length bound in the reference; a given value is typed, never read
    _ = r.optionalInt(u32, "max_position_embeddings", .absent, .{ .min = 1 }) catch |e| return mapped(e);
    var e: Encoder = .{
        .hidden = try dim(r, "hidden_size"),
        .layers = try count(r, "num_hidden_layers", max_layers),
        .heads = try count(r, "num_attention_heads", 256),
        .head_dim = 0,
        .inter = try dim(r, "intermediate_size"),
        .eps = try positive(r, "rms_norm_eps"),
        .rope_theta = try ropeTheta(r, "config.json encoder_config rope_parameters"),
        .attention_bias = try flag(r, "attention_bias"),
        .mlp_bias = try flag(r, "mlp_bias"),
        .conv_bias = try flag(r, "convolution_bias"),
        .conv_kernel = try count(r, "conv_kernel_size", 63),
        .sub_factor = try count(r, "subsampling_factor", 1 << max_sub_layers),
        .sub_layers = 0,
        .sub_channels = try dim(r, "subsampling_conv_channels"),
        .sub_kernel = try count(r, "subsampling_conv_kernel_size", 15),
        .sub_stride = try count(r, "subsampling_conv_stride", 8),
        .mels = try dim(r, "num_mel_bins"),
    };
    e.head_dim = (r.optionalInt(u32, "head_dim", .absent, .{ .min = 1, .max = 512 }) catch |x| return mapped(x)) orelse blk: {
        if (e.hidden % e.heads != 0)
            return refuse(r.problem, error.Layout, "{s}: hidden_size {d} does not split over {d} heads", .{ r.source, e.hidden, e.heads });
        break :blk e.hidden / e.heads;
    };
    if (r.object.get("num_key_value_heads") != null) {
        const kv = try count(r, "num_key_value_heads", 256);
        if (kv != e.heads) return refuse(r.problem, error.Layout, "{s}: num_key_value_heads {d}: the reference sets it to num_attention_heads {d}", .{ r.source, kv, e.heads });
    }
    if (e.head_dim % 2 != 0 or e.head_dim > 512)
        return refuse(r.problem, error.Layout, "{s}: head_dim {d} must be even and at most 512 for rotary halves", .{ r.source, e.head_dim });
    if (e.conv_kernel % 2 == 0)
        return refuse(r.problem, error.Layout, "{s}: conv_kernel_size {d} must be odd to keep the frame count", .{ r.source, e.conv_kernel });
    if (!std.math.isPowerOfTwo(e.sub_factor) or e.sub_factor < 2)
        return refuse(r.problem, error.Layout, "{s}: subsampling_factor {d} must be a power of two from 2", .{ r.source, e.sub_factor });
    e.sub_layers = std.math.log2_int(u32, e.sub_factor);
    if (e.sub_kernel % 2 == 0 or e.sub_stride < 2)
        return refuse(r.problem, error.Layout, "{s}: the subsampler needs an odd kernel and a stride from 2, not {d} and {d}", .{ r.source, e.sub_kernel, e.sub_stride });
    const want = e.mels / std.math.pow(usize, e.sub_stride, e.sub_layers);
    if (want == 0 or e.subWidth() != want)
        return refuse(r.problem, error.Layout, "{s}: {d} mel bins leave {d} columns after the subsampler, its linear reads {d}", .{ r.source, e.mels, e.subWidth(), want });
    return e;
}

const decoder_read = [_][]const u8{
    "vocab_size",              "hidden_size",        "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
    "intermediate_size",       "hidden_act",         "rms_norm_eps",      "rope_parameters",     "attention_bias",      "mlp_bias",
    "max_position_embeddings", "pad_token_id",       "bos_token_id",      "eos_token_id",        "encoder_hidden_size", "model_type",
    "attention_dropout",       "is_encoder_decoder",
};

fn decoder(r: fields.Reader, enc: Encoder) Error!Decoder {
    try onlyKeys(r, &decoder_read, &inert);
    try modelType(r, "cohere_asr_v2_decoder");
    try pinnedText(r, "hidden_act", "silu", "the decoder MLP's activation");
    _ = try text(r, "hidden_act");
    try dropout(r, "attention_dropout");
    try pinnedFlag(r, "is_encoder_decoder", true, "the decoder reads the encoder through cross-attention");
    const d: Decoder = .{
        .vocab = try count(r, "vocab_size", max_vocab),
        .hidden = try dim(r, "hidden_size"),
        .inter = try dim(r, "intermediate_size"),
        .layers = try count(r, "num_hidden_layers", max_layers),
        .heads = try count(r, "num_attention_heads", 256),
        .kv_heads = try count(r, "num_key_value_heads", 256),
        .head_dim = try count(r, "head_dim", 512),
        .max_pos = try count(r, "max_position_embeddings", 1 << 20),
        .eps = try positive(r, "rms_norm_eps"),
        .rope_theta = try ropeTheta(r, "config.json decoder_config rope_parameters"),
        .attention_bias = try flag(r, "attention_bias"),
        .mlp_bias = try flag(r, "mlp_bias"),
    };
    if (d.hidden % d.heads != 0)
        return refuse(r.problem, error.Layout, "{s}: hidden_size {d} is not a multiple of {d} heads", .{ r.source, d.hidden, d.heads });
    if (d.heads % d.kv_heads != 0)
        return refuse(r.problem, error.Layout, "{s}: {d} query heads do not group over {d} key/value heads", .{ r.source, d.heads, d.kv_heads });
    if (d.head_dim % 2 != 0)
        return refuse(r.problem, error.Layout, "{s}: head_dim {d} must be even for rotary halves", .{ r.source, d.head_dim });
    if (r.object.get("encoder_hidden_size") != null) {
        const w = try dim(r, "encoder_hidden_size");
        if (w != enc.hidden) return refuse(r.problem, error.Layout, "{s}: encoder_hidden_size {d} is not the encoder's hidden_size {d}", .{ r.source, w, enc.hidden });
    }
    for ([_][]const u8{ "pad_token_id", "bos_token_id", "eos_token_id" }) |k| if (r.object.get(k) != null) {
        if (try id(r, k) >= d.vocab) return refuse(r.problem, error.Layout, "{s}: {s} is past the {d}-token vocabulary", .{ r.source, k, d.vocab });
    };
    return d;
}

fn alignment(r: fields.Reader, enc: Encoder) Error!Alignment {
    try onlyKeys(r, &.{ "word_timestamp_layer", "vocab_size", "word_boundary_layer", "hidden_size", "kernel_size", "word_boundary_dilations", "hidden_act", "model_type" }, &inert);
    try modelType(r, "cohere_asr_v2_alignment_head");
    try pinnedText(r, "hidden_act", "gelu", "the word boundary blocks run exact (erf) GELU, the reference default");
    var a: Alignment = .{
        .timestamp_layer = r.requiredInt(u32, "word_timestamp_layer", .{}) catch |e| return mapped(e),
        .boundary_layer = r.requiredInt(u32, "word_boundary_layer", .{}) catch |e| return mapped(e),
        .vocab = try count(r, "vocab_size", max_vocab),
        .hidden = try dim(r, "hidden_size"),
        .kernel = try count(r, "kernel_size", 63),
        .blocks = 0,
        .dilations = @splat(0),
    };
    for ([_]struct { []const u8, u32 }{ .{ "word_timestamp_layer", a.timestamp_layer }, .{ "word_boundary_layer", a.boundary_layer } }) |l| {
        if (l[1] >= enc.layers) return refuse(r.problem, error.Layout, "{s}: {s} {d} is not an encoder block, 0 to {d}", .{ r.source, l[0], l[1], enc.layers - 1 });
    }
    if (a.kernel % 2 == 0) return refuse(r.problem, error.Layout, "{s}: kernel_size {d} must be odd to keep the frame count", .{ r.source, a.kernel });
    const v = r.value("word_boundary_dilations") catch |e| return mapped(e);
    if (v != .array or v.array.items.len == 0 or v.array.items.len > max_blocks)
        return refuse(r.problem, error.Layout, "{s}: word_boundary_dilations must list 1 to {d} dilations", .{ r.source, max_blocks });
    for (v.array.items, 0..) |item, i| {
        a.dilations[i] = fields.int(u32, item, .{ .min = 1, .max = 64 }, r.at("word_boundary_dilations"), r.problem) catch |e| return mapped(e);
    }
    a.blocks = @intCast(v.array.items.len);
    return a;
}

const top_read = [_][]const u8{
    "architectures",       "model_type",         "dtype",        "torch_dtype",  "encoder_config", "decoder_config",         "alignment_head_config", "vocab_size",
    "tie_word_embeddings", "is_encoder_decoder", "pad_token_id", "bos_token_id", "eos_token_id",   "decoder_start_token_id",
};

/// The admitted config, or a typed error with `p` naming the first key, value or layout not implemented.
pub fn parse(gpa: std.mem.Allocator, json: []const u8, p: *Problem) Error!Config {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch return refuse(p, error.BadConfig, "config.json is not JSON", .{});
    defer parsed.deinit();
    if (parsed.value != .object) return refuse(p, error.BadConfig, "config.json is not an object", .{});
    const r: fields.Reader = .{ .object = parsed.value.object, .source = "config.json", .problem = p };
    const kind = try text(r, "model_type");
    if (std.mem.eql(u8, kind, "cohere_asr"))
        return refuse(p, error.NotCohereAsrV2, "config.json: model_type cohere_asr is Cohere ASR v1, whose layout this family does not implement", .{});
    if (!std.mem.eql(u8, kind, model_type)) return refuse(p, error.NotCohereAsrV2, "config.json: model_type is \"{s}\", not \"cohere_asr_v2\"", .{kind});
    try onlyKeys(r, &top_read, &inert);
    try architectures(r);
    for ([_][]const u8{ "dtype", "torch_dtype" }) |k| try pinnedText(r, k, "bfloat16", "the released weights and the forward's rounding points are BF16");
    if (r.object.get("dtype") == null and r.object.get("torch_dtype") == null)
        return refuse(p, error.BadConfig, "config.json: dtype is missing; the forward's rounding points need bfloat16", .{});
    try pinnedFlag(r, "is_encoder_decoder", true, "the decoder reads the encoder through cross-attention");
    if (r.object.get("is_encoder_decoder") == null) return refuse(p, error.BadConfig, "config.json: is_encoder_decoder is missing", .{});
    const enc = try encoder(try object(r, "encoder_config", "config.json encoder_config"));
    const dec = try decoder(try object(r, "decoder_config", "config.json decoder_config"), enc);
    const al = try alignment(try object(r, "alignment_head_config", "config.json alignment_head_config"), enc);
    const vocab = try count(r, "vocab_size", max_vocab);
    if (vocab != dec.vocab) return refuse(p, error.Layout, "config.json: vocab_size {d} is not decoder_config's {d}", .{ vocab, dec.vocab });
    const c: Config = .{
        .encoder = enc,
        .decoder = dec,
        .alignment = al,
        .tokens = .{ .pad = try id(r, "pad_token_id"), .bos = try id(r, "bos_token_id"), .eos = try id(r, "eos_token_id"), .decoder_start = try id(r, "decoder_start_token_id") },
        .tie = try flag(r, "tie_word_embeddings"),
    };
    inline for (.{ "pad", "bos", "eos", "decoder_start" }) |k| {
        if (@field(c.tokens, k) >= vocab) return refuse(p, error.Layout, "config.json: {s} token id {d} is past the {d}-token vocabulary", .{ k, @field(c.tokens, k), vocab });
    }
    return c;
}

fn architectures(r: fields.Reader) Error!void {
    const v = r.value("architectures") catch |e| return mapped(e);
    if (v != .array or v.array.items.len != 1 or v.array.items[0] != .string)
        return refuse(r.problem, error.BadConfig, "config.json: architectures must name one class", .{});
    const got = v.array.items[0].string;
    if (std.mem.eql(u8, got, architecture)) return;
    if (std.mem.eql(u8, got, "CohereAsrForConditionalGeneration"))
        return refuse(r.problem, error.NotCohereAsrV2, "config.json: CohereAsrForConditionalGeneration is the v1 class; this family serves {s}", .{architecture});
    return refuse(r.problem, error.NotCohereAsrV2, "config.json: architectures names {s}, not {s}", .{ got, architecture });
}

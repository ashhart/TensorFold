//! Nemotron-Parse v1.2 and 2.0 (transformers #51220): C-RADIOv2-H, a conv projector and a cross-attending mBART.
const std = @import("std");
const fields = @import("config_fields");
const Value = std.json.Value;
const Object = std.json.ObjectMap;
const Reader = fields.Reader;
pub const Problem = fields.Problem;

pub const model_type = @import("encdec_detect.zig").model_type;
pub const architecture = "NemotronParseForConditionalGeneration";
pub const max_summary = 8;
/// The processor's padded page, height by width; box coordinates are relative to it.
pub const page = Size{ .h = 2048, .w = 1664 };
/// The model cards' prompt: </s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>.
pub const markdown_prompt = [_]u32{ 2, 0, 50004, 50008, 50001, 50010 };
/// The highest added-token id in both tokenizer_config.json files; every config's vocabulary must cover it.
pub const last_added_token = 52328;

pub const Size = struct { h: usize, w: usize };
pub const Error = error{ BadEncDecConfig, UnsupportedEncDecConfig, NotEncDecConfig } || std.mem.Allocator.Error;

const detection = @import("encdec_detect.zig");
pub const Graph = detection.Graph;
pub const detect = detection.detect;
pub const detectText = detection.detectText;

/// The tower as transformers builds it: timm's ViT block with CPE positions, cls and register rows ahead.
pub const Vision = struct {
    hidden: usize,
    layers: usize,
    heads: usize,
    ffn: usize,
    patch: usize,
    side: usize, // the position table's side: max_img_size / patch_size
    cls: usize,
    registers: usize,
    summary: [max_summary]usize,
    summary_len: usize,
    eps: f64,

    pub fn prefix(v: *const Vision) usize {
        return v.cls + v.registers;
    }
    pub fn headDim(v: *const Vision) usize {
        return v.hidden / v.heads;
    }
    pub fn summaryRows(v: *const Vision) []const usize {
        return v.summary[0..v.summary_len];
    }
};

/// The mBART decoder without positions; its LayerNorms keep torch's default eps.
pub const Text = struct {
    hidden: usize,
    layers: usize,
    heads: usize,
    ffn: usize,
    vocab: usize,
    pad: u32,
    bos: u32,
    eos: u32,
    eps: f64 = 1e-5,

    pub fn headDim(t: *const Text) usize {
        return t.hidden / t.heads;
    }
};

pub const Config = struct {
    vision: Vision,
    text: Text,
    tied: bool,
    decoder_start: u32,
    max_sequence: ?usize,
    released: bool, // NVIDIA's `encoder`/`decoder` names, else transformers' `vision_config`/`text_config`

    /// Rows the tower sees for an h-by-w page: cls and registers, then the patch grid.
    pub fn encoderRows(c: *const Config, s: Size) error{BadPageGeometry}!usize {
        const g = try c.grid(s);
        return c.vision.prefix() + g.h * g.w;
    }
    /// Keys every decoder layer cross-attends to: the width-merged grid, then the summary row.
    pub fn crossRows(c: *const Config, s: Size) error{BadPageGeometry}!usize {
        const g = try c.grid(s);
        return g.h * (g.w / 4) + 1;
    }
    /// The patch grid; torch's reshape needs whole patches and conv2's (1, 4) kernel needs four columns.
    pub fn grid(c: *const Config, s: Size) error{BadPageGeometry}!Size {
        const p = c.vision.patch;
        if (s.h == 0 or s.w == 0 or s.h % p != 0 or s.w % p != 0 or s.w / p < 4) return error.BadPageGeometry;
        return .{ .h = s.h / p, .w = s.w / p };
    }
};

/// Admit a v1.2/2.0 config.json; `p` names the refused field. A 3.5 or foreign config is NotEncDecConfig.
pub fn parse(a: std.mem.Allocator, bytes: []const u8, p: *Problem) Error!Config {
    const doc = std.json.parseFromSlice(Value, a, bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return say(p, error.BadEncDecConfig, "config.json is not JSON", .{}),
    };
    defer doc.deinit();
    if (doc.value != .object) return say(p, error.BadEncDecConfig, "config.json is not an object", .{});
    const root = doc.value.object;
    switch (detect(root)) {
        .cross_attention => {},
        .conflicting => return say(p, error.UnsupportedEncDecConfig, "config.json names both Parse graphs", .{}),
        else => return error.NotEncDecConfig,
    }
    const top: Reader = .{ .object = root, .source = "config.json", .problem = p };
    if (try opt(top, "quantization_config")) |_| return say(p, error.UnsupportedEncDecConfig, "quantized Parse", .{});
    if (try opt(top, "architectures")) |v| try names(v, p);
    const released = root.get("decoder") != null;
    if (released == (root.get("text_config") != null) or released == (root.get("vision_config") != null) or
        released != (root.get("encoder") != null))
        return say(p, error.UnsupportedEncDecConfig, "config.json mixes encoder/decoder and *_config names", .{});
    const tied = try flagOr(top, "tie_word_embeddings", true);
    const text_obj = try obj(top, if (released) "decoder" else "text_config");
    const text_src: Reader = .{ .object = text_obj, .source = if (released) "config.json decoder" else "config.json text_config", .problem = p };
    const text = try readText(text_src, released, tied);
    const vision_obj = try obj(top, if (released) "encoder" else "vision_config");
    const vision_src: Reader = .{ .object = vision_obj, .source = if (released) "config.json encoder" else "config.json vision_config", .problem = p };
    const vision = try readVision(vision_src, released, text.hidden);
    if (try opt(top, "image_size")) |v| try pageSize(v, p);
    return .{
        .vision = vision,
        .text = text,
        .tied = tied,
        .decoder_start = try token(top, "decoder_start_token_id", 2, text.vocab),
        .max_sequence = if (try opt(top, "max_sequence_length")) |_| try int(top, "max_sequence_length") else null,
        .released = released,
    };
}

/// transformers renames NVIDIA's mBART fields and drops their stale targets (num_hidden_layers 12, hidden_size).
fn readText(r: Reader, released: bool, tied: bool) Error!Text {
    const t: Text = .{
        .hidden = try int(r, if (released) "d_model" else "hidden_size"),
        .layers = try int(r, if (released) "decoder_layers" else "num_hidden_layers"),
        .heads = try int(r, if (released) "decoder_attention_heads" else "num_attention_heads"),
        .ffn = try int(r, if (released) "decoder_ffn_dim" else "intermediate_size"),
        .vocab = try int(r, "vocab_size"),
        .pad = 0,
        .bos = 0,
        .eos = 0,
    };
    var out = t;
    out.pad = try token(r, "pad_token_id", 1, t.vocab);
    out.bos = try token(r, "bos_token_id", 0, t.vocab);
    out.eos = try token(r, "eos_token_id", 2, t.vocab);
    if (t.hidden % t.heads != 0) return say(r.problem, error.UnsupportedEncDecConfig, "{s}: heads do not divide the width", .{r.source});
    if (t.vocab <= last_added_token) return say(r.problem, error.UnsupportedEncDecConfig, "{s}: vocab_size misses added tokens", .{r.source});
    if (!std.mem.eql(u8, try str(r, if (released) "activation_function" else "hidden_act"), "gelu"))
        return say(r.problem, error.UnsupportedEncDecConfig, "{s}: the MLP is not exact GELU", .{r.source});
    // transformers always scales by sqrt(width), adds the final norm and cross-attends; false is a conflict.
    for ([_][]const u8{ "scale_embedding", "add_final_layer_norm", "add_cross_attention" }) |key| {
        if (released and !try flagOr(r, key, true)) return say(r.problem, error.UnsupportedEncDecConfig, "{s}: {s} is false", .{ r.source, key });
    }
    if (try opt(r, "tie_word_embeddings")) |_| if (try flagOr(r, "tie_word_embeddings", tied) != tied)
        return say(r.problem, error.UnsupportedEncDecConfig, "{s}: tie_word_embeddings disagrees with the top level", .{r.source});
    return out;
}

/// transformers' NemotronParseVisionConfig defaults; NVIDIA's encoder names the tower instead, so both must agree.
fn readVision(r: Reader, released: bool, text_hidden: usize) Error!Vision {
    const hidden = try intOr(r, "hidden_size", 1280);
    const heads = try intOr(r, "num_attention_heads", 16);
    const patch = try intOr(r, "patch_size", 16);
    const max_img = try intOr(r, "max_img_size", 2048);
    const ratio = r.optionalFloat("mlp_ratio", .refused) catch return error.BadEncDecConfig;
    const ffn = @trunc(@as(f64, @floatFromInt(hidden)) * (ratio orelse 4.0));
    if (!(ffn >= 1 and ffn < 1 << 32)) return say(r.problem, error.UnsupportedEncDecConfig, "{s}: mlp_ratio", .{r.source});
    var v: Vision = .{
        .hidden = hidden,
        .layers = try intOr(r, "num_hidden_layers", 32),
        .heads = heads,
        .ffn = @intFromFloat(ffn),
        .patch = patch,
        .side = max_img / patch,
        .cls = try countOr(r, "num_cls_tokens", 4),
        .registers = try countOr(r, "num_registers", 4),
        .summary = @splat(0),
        .summary_len = 0,
        .eps = (r.optionalFloat("layer_norm_eps", .refused) catch return error.BadEncDecConfig) orelse 1e-6,
    };
    try summaryRows(r, &v);
    const exact = hidden % heads == 0 and max_img % patch == 0 and v.eps > 0 and
        !try flagOr(r, "use_swiglu_ffn", false) and try flagOr(r, "qkv_bias", true) and
        try intOr(r, "num_channels", 3) == 3 and
        ((r.optionalFloat("layerscale_value", .refused) catch return error.BadEncDecConfig) orelse 1.0) == 1.0 and
        std.mem.eql(u8, (r.optionalString("hidden_act", .refused) catch return error.BadEncDecConfig) orelse "gelu", "gelu");
    if (!exact) return say(r.problem, error.UnsupportedEncDecConfig, "{s}: not the exact RADIO ViT block", .{r.source});
    if (try intOr(r, "decoder_hidden_size", text_hidden) != text_hidden)
        return say(r.problem, error.UnsupportedEncDecConfig, "{s}: decoder_hidden_size differs from the text width", .{r.source});
    if (released) try radioV25H(r, &v, max_img);
    return v;
}

/// NVIDIA's encoder block names C-RADIOv2-H; any other tower would silently get transformers' defaults.
fn radioV25H(r: Reader, v: *const Vision, max_img: usize) Error!void {
    const args: Reader = .{ .object = try obj(r, "args"), .source = "config.json encoder args", .problem = r.problem };
    const huge = std.mem.eql(u8, try str(r, "version"), "radio_v2.5-h") and
        std.mem.eql(u8, try str(args, "model"), "vit_huge_patch16_224") and
        v.hidden == 1280 and v.layers == 32 and v.heads == 16 and v.ffn == 5120 and v.patch == 16;
    if (!huge) return say(r.problem, error.UnsupportedEncDecConfig, "{s}: not C-RADIOv2-H (vit_huge_patch16_224)", .{r.source});
    if (try int(args, "register_multiple") != v.prefix() or try int(args, "cpe_max_size") != max_img or
        try intOr(r, "max_resolution", max_img) != max_img)
        return say(r.problem, error.UnsupportedEncDecConfig, "{s}: prefix rows or position table disagree", .{r.source});
}

fn summaryRows(r: Reader, v: *Vision) Error!void {
    const value = try opt(r, "summary_idxs") orelse {
        v.summary_len = 3;
        v.summary[0..3].* = .{ 0, 1, 2 };
        return;
    };
    if (value != .array or value.array.items.len == 0 or value.array.items.len > max_summary)
        return say(r.problem, error.BadEncDecConfig, "{s}: summary_idxs", .{r.source});
    for (value.array.items, 0..) |item, i| {
        if (item != .integer or item.integer < 0 or item.integer >= v.prefix())
            return say(r.problem, error.UnsupportedEncDecConfig, "{s}: summary_idxs must name prefix rows", .{r.source});
        v.summary[i] = @intCast(item.integer);
    }
    v.summary_len = value.array.items.len;
}

fn names(v: Value, p: *Problem) Error!void {
    if (v != .array) return say(p, error.BadEncDecConfig, "config.json: architectures is not a list", .{});
    for (v.array.items) |item| if (item == .string and std.mem.eql(u8, item.string, architecture)) return;
    return say(p, error.UnsupportedEncDecConfig, "config.json: architectures lacks {s}", .{architecture});
}

fn pageSize(v: Value, p: *Problem) Error!void {
    if (v != .array or v.array.items.len != 2) return say(p, error.BadEncDecConfig, "config.json: image_size", .{});
    const h = v.array.items[0];
    const w = v.array.items[1];
    if (h != .integer or w != .integer or h.integer != page.h or w.integer != page.w)
        return say(p, error.UnsupportedEncDecConfig, "config.json: image_size is not the 2048x1664 page", .{});
}

fn token(r: Reader, key: []const u8, default: u32, vocab: usize) Error!u32 {
    const n = r.optionalInt(u32, key, .refused, .{}) catch return error.BadEncDecConfig;
    const id = n orelse default;
    if (id >= vocab) return say(r.problem, error.UnsupportedEncDecConfig, "{s}: {s} is past the vocabulary", .{ r.source, key });
    return id;
}

fn int(r: Reader, key: []const u8) Error!usize {
    return r.requiredInt(usize, key, fields.positive_u32) catch error.BadEncDecConfig;
}
fn intOr(r: Reader, key: []const u8, default: usize) Error!usize {
    return (r.optionalInt(usize, key, .refused, fields.positive_u32) catch return error.BadEncDecConfig) orelse default;
}
fn countOr(r: Reader, key: []const u8, default: usize) Error!usize {
    return (r.optionalInt(usize, key, .refused, .{ .max = max_summary }) catch return error.BadEncDecConfig) orelse default;
}
fn flagOr(r: Reader, key: []const u8, default: bool) Error!bool {
    return (r.optionalFlag(key, .refused) catch return error.BadEncDecConfig) orelse default;
}
fn str(r: Reader, key: []const u8) Error![]const u8 {
    return r.requiredString(key) catch error.BadEncDecConfig;
}
fn obj(r: Reader, key: []const u8) Error!Object {
    return r.requiredObject(key) catch error.BadEncDecConfig;
}
fn opt(r: Reader, key: []const u8) Error!?Value {
    return r.optional(key, .absent) catch error.BadEncDecConfig;
}

pub fn say(p: *Problem, err: Error, comptime why: []const u8, args: anytype) Error {
    var w: std.Io.Writer = .fixed(&p.bytes);
    w.print(why, args) catch {}; // a full buffer cuts the text, never the refusal
    p.len = w.end;
    return err;
}

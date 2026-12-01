//! Day-0's admission: the config keys, values and tensors it implements, none defaulted; anything else refused by name.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// day0_kernels' attention keeps a head in q_sh[256] and sg_out[4 * 256] at its 128-thread launch.
pub const max_head_dim = 256;
pub const attention_threads = 128;

/// llama3 rope scaling, every field given; null rope_scaling is plain rope.
pub const Llama3 = struct { factor: f32, low_freq: f32, high_freq: f32, orig_max_pos: f32 };

pub const Config = struct {
    hidden: u32,
    intermediate: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    max_pos: u32,
    eps: f32,
    rope_theta: f32,
    llama3: ?Llama3,
    tie_embeddings: bool,
};

/// Keys that carry no arithmetic: names, tokenizer ids and training settings.
const inert = [_][]const u8{ "architectures", "model_type", "transformers_version", "bos_token_id", "eos_token_id", "pad_token_id", "use_cache", "initializer_range", "_name_or_path" };
/// Keys read below, each with the only values Day-0 implements.
const read = [_][]const u8{
    "hidden_size",         "intermediate_size",       "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "vocab_size",          "max_position_embeddings", "rms_norm_eps",      "rope_theta",          "hidden_act",
    "tie_word_embeddings", "head_dim",                "rope_scaling",      "torch_dtype",         "dtype",
    "attention_dropout",   "attention_bias",          "mlp_bias",          "pretraining_tp",      "use_sliding_window",
    "sliding_window",      "max_window_layers",
};

/// The admitted config, or null with `why` naming the first key, value or limit Day-0 does not implement.
pub fn config(a: Allocator, raw: []const u8, why: *[]const u8) !?Config {
    var parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch {
        why.* = "config.json is not valid JSON";
        return null;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        why.* = "config.json is not a JSON object";
        return null;
    }
    const o = parsed.value.object;
    var it = o.iterator();
    while (it.next()) |e| {
        if (oneOf(e.key_ptr.*, &inert) or oneOf(e.key_ptr.*, &read)) continue;
        why.* = try std.fmt.allocPrint(a, "Day-0 does not implement config key \"{s}\"", .{e.key_ptr.*});
        return null;
    }
    const hidden = try need(a, o, "hidden_size", why) orelse return null;
    const heads = try need(a, o, "num_attention_heads", why) orelse return null;
    const kv_heads = try need(a, o, "num_key_value_heads", why) orelse return null;
    var c: Config = .{
        .hidden = hidden,
        .intermediate = try need(a, o, "intermediate_size", why) orelse return null,
        .layers = try need(a, o, "num_hidden_layers", why) orelse return null,
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = 0,
        .vocab = try need(a, o, "vocab_size", why) orelse return null,
        .max_pos = try need(a, o, "max_position_embeddings", why) orelse return null,
        .eps = try needF(a, o, "rms_norm_eps", why) orelse return null,
        .rope_theta = try needF(a, o, "rope_theta", why) orelse return null,
        .llama3 = null,
        .tie_embeddings = false,
    };
    // head_dim alone may be absent: it is then hidden_size / num_attention_heads, as the architecture defines it
    c.head_dim = if (o.get("head_dim")) |_| try need(a, o, "head_dim", why) orelse return null else if (hidden % heads == 0) hidden / heads else {
        why.* = "head_dim is absent and hidden_size is not a multiple of num_attention_heads";
        return null;
    };
    if (c.head_dim > max_head_dim or c.head_dim % 2 != 0 or c.hidden < 64 or heads % kv_heads != 0) {
        why.* = try std.fmt.allocPrint(a, "Day-0 serves an even head_dim up to {d}, hidden_size from 64 and whole query groups (head_dim {d}, {d} heads, {d} key/value heads)", .{ max_head_dim, c.head_dim, heads, kv_heads });
        return null;
    }
    const act = o.get("hidden_act") orelse return missing(Config, a, "hidden_act", why);
    if (act != .string or !std.mem.eql(u8, act.string, "silu")) return refuse(Config, a, "hidden_act", "\"silu\"", why);
    const tie = o.get("tie_word_embeddings") orelse return missing(Config, a, "tie_word_embeddings", why);
    if (tie != .bool) return refuse(Config, a, "tie_word_embeddings", "true or false", why);
    c.tie_embeddings = tie.bool;
    for ([_][]const u8{ "torch_dtype", "dtype" }) |key| if (o.get(key)) |v|
        if (v != .string or !std.mem.eql(u8, v.string, "bfloat16")) return refuse(Config, a, key, "\"bfloat16\"", why);
    for ([_][]const u8{ "attention_bias", "mlp_bias", "use_sliding_window" }) |key| if (o.get(key)) |v|
        if (v != .bool or v.bool) return refuse(Config, a, key, "false", why);
    if (o.get("attention_dropout")) |v| if ((number(v) orelse -1) != 0) return refuse(Config, a, "attention_dropout", "0", why);
    if (o.get("pretraining_tp")) |v| if ((number(v) orelse -1) != 1) return refuse(Config, a, "pretraining_tp", "1", why);
    // a window or its layer count is inert only when the config says no sliding window is used
    const unused_window = if (o.get("use_sliding_window")) |v| v == .bool and !v.bool else false;
    if (o.get("sliding_window")) |v| if (v != .null and !unused_window) return refuse(Config, a, "sliding_window", "null, or any with use_sliding_window false", why);
    if (o.get("max_window_layers") != null and !unused_window) return refuse(Config, a, "max_window_layers", "absent, or any with use_sliding_window false", why);
    if (o.get("rope_scaling")) |rs| if (rs != .null) {
        c.llama3 = try llama3(a, rs, why) orelse return null;
    };
    return c;
}

fn llama3(a: Allocator, rs: std.json.Value, why: *[]const u8) !?Llama3 {
    if (rs != .object) return refuse(Llama3, a, "rope_scaling", "null or a llama3 object", why);
    const keys = [_][]const u8{ "rope_type", "type", "factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings" };
    var it = rs.object.iterator();
    while (it.next()) |e| if (!oneOf(e.key_ptr.*, &keys)) {
        why.* = try std.fmt.allocPrint(a, "Day-0 does not implement rope_scaling key \"{s}\"", .{e.key_ptr.*});
        return null;
    };
    const kind = rs.object.get("rope_type") orelse rs.object.get("type") orelse return missing(Llama3, a, "rope_scaling.rope_type", why);
    if (kind != .string or !std.mem.eql(u8, kind.string, "llama3")) {
        why.* = try std.fmt.allocPrint(a, "Day-0 implements plain and llama3 rope only, not rope_scaling type {s}", .{if (kind == .string) kind.string else "(not a string)"});
        return null;
    }
    return .{
        .factor = try needF(a, rs.object, "factor", why) orelse return null,
        .low_freq = try needF(a, rs.object, "low_freq_factor", why) orelse return null,
        .high_freq = try needF(a, rs.object, "high_freq_factor", why) orelse return null,
        .orig_max_pos = try needF(a, rs.object, "original_max_position_embeddings", why) orelse return null,
    };
}

/// A tensor's dims as safetensors lists them (HF linear weights are [out, in]).
pub const Shape = struct {
    dims: [2]usize,
    rank: u8,
    fn of(d: []const usize) Shape {
        var out: Shape = .{ .dims = .{ 0, 0 }, .rank = @intCast(d.len) };
        for (d, 0..) |x, k| out.dims[k] = x;
        return out;
    }
    pub fn slice(s: *const Shape) []const usize {
        return s.dims[0..s.rank];
    }
};

/// The dtype and shape Day-0 reads `name` with under `c`; null for a tensor it does not implement.
pub fn expected(c: Config, name: []const u8) ?Shape {
    const h: usize = c.hidden;
    const q: usize = @as(usize, c.heads) * c.head_dim;
    const kv: usize = @as(usize, c.kv_heads) * c.head_dim;
    const ff: usize = c.intermediate;
    if (std.mem.eql(u8, name, "model.embed_tokens.weight")) return Shape.of(&.{ c.vocab, h });
    if (std.mem.eql(u8, name, "model.norm.weight")) return Shape.of(&.{h});
    if (std.mem.eql(u8, name, "lm_head.weight")) return if (c.tie_embeddings) null else Shape.of(&.{ c.vocab, h });
    const head = "model.layers.";
    if (!std.mem.startsWith(u8, name, head)) return null;
    const rest = name[head.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    if (dot == 0 or (dot > 1 and rest[0] == '0')) return null;
    const i = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    if (i >= c.layers) return null;
    const table = [_]struct { []const u8, Shape }{
        .{ "input_layernorm.weight", Shape.of(&.{h}) },        .{ "post_attention_layernorm.weight", Shape.of(&.{h}) },
        .{ "self_attn.q_proj.weight", Shape.of(&.{ q, h }) },  .{ "self_attn.k_proj.weight", Shape.of(&.{ kv, h }) },
        .{ "self_attn.v_proj.weight", Shape.of(&.{ kv, h }) }, .{ "self_attn.o_proj.weight", Shape.of(&.{ h, q }) },
        .{ "self_attn.q_proj.bias", Shape.of(&.{q}) },         .{ "self_attn.k_proj.bias", Shape.of(&.{kv}) },
        .{ "self_attn.v_proj.bias", Shape.of(&.{kv}) },        .{ "mlp.gate_proj.weight", Shape.of(&.{ ff, h }) },
        .{ "mlp.up_proj.weight", Shape.of(&.{ ff, h }) },      .{ "mlp.down_proj.weight", Shape.of(&.{ h, ff }) },
    };
    for (table) |t| if (std.mem.eql(u8, rest[dot + 1 ..], t[0])) return t[1];
    return null;
}

/// Null when `name` is a tensor Day-0 reads with its config's dtype and shape; else why it is refused.
pub fn tensor(a: Allocator, c: Config, name: []const u8, bf16: bool, shape: []const usize) !?[]const u8 {
    const want = expected(c, name) orelse return try std.fmt.allocPrint(a, "Day-0 does not implement tensor {s}", .{name});
    if (!bf16) return try std.fmt.allocPrint(a, "Day-0 reads BF16 weights only; {s} is not BF16", .{name});
    if (!std.mem.eql(usize, want.slice(), shape)) return try std.fmt.allocPrint(a, "{s} has shape {any}; this config needs {any}", .{ name, shape, want.slice() });
    return null;
}

/// A layer's q, k and v biases come all together or not at all.
pub fn biases(q: bool, k: bool, v: bool) bool {
    return q == k and k == v;
}

fn oneOf(key: []const u8, names: []const []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, key, n)) return true;
    return false;
}

fn number(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |f| f,
        else => null,
    };
}

fn need(a: Allocator, o: std.json.ObjectMap, key: []const u8, why: *[]const u8) !?u32 {
    const v = o.get(key) orelse return missing(u32, a, key, why);
    if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return refuse(u32, a, key, "a positive integer", why);
    return @intCast(v.integer);
}

fn needF(a: Allocator, o: std.json.ObjectMap, key: []const u8, why: *[]const u8) !?f32 {
    const v = o.get(key) orelse return missing(f32, a, key, why);
    const f = number(v) orelse return refuse(f32, a, key, "a number", why);
    if (!(f > 0) or !std.math.isFinite(f)) return refuse(f32, a, key, "a positive number", why);
    return @floatCast(f);
}

fn missing(comptime T: type, a: Allocator, key: []const u8, why: *[]const u8) !?T {
    why.* = try std.fmt.allocPrint(a, "config.json has no {s}, and Day-0 assumes no default", .{key});
    return null;
}

fn refuse(comptime T: type, a: Allocator, key: []const u8, want: []const u8, why: *[]const u8) !?T {
    why.* = try std.fmt.allocPrint(a, "Day-0 implements {s} {s} only", .{ key, want });
    return null;
}

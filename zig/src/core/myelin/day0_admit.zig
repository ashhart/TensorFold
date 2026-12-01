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
    quant: ?Quant = null,
    moe: ?Moe = null,
};

/// MLX affine quantization, one width and group for every quantized tensor (day0_quant_kernels' qmv and qmm).
pub const Quant = struct { bits: u8, group: u16 };
/// Top-K experts in every layer: softmax over all router logits, the top K, renormalized when norm_topk.
pub const Moe = struct { experts: u32, top_k: u32, width: u32, norm_topk: bool };
/// day0_moe_route keeps every router logit in vals[256] and its picks in 16 slots.
pub const max_experts = 256;
pub const max_top_k = 16;

/// A tensor's dtype as Day-0 reads it: BF16 values, or MLX's packed u32 codes.
pub const Dtype = enum { bf16, u32, other };

pub fn dtypeOf(d: anytype) Dtype {
    return switch (d) {
        .bf16 => .bf16,
        .u32 => .u32,
        else => .other,
    };
}

/// Keys that carry no arithmetic: names, tokenizer ids and training settings.
const inert = [_][]const u8{ "architectures", "model_type", "transformers_version", "bos_token_id", "eos_token_id", "pad_token_id", "use_cache", "initializer_range", "_name_or_path", "router_aux_loss_coef", "output_router_logits", "router_jitter_noise" };
/// Keys read below, each with the only values Day-0 implements.
const read = [_][]const u8{
    "hidden_size",         "intermediate_size",       "num_hidden_layers",     "num_attention_heads", "num_key_value_heads",
    "vocab_size",          "max_position_embeddings", "rms_norm_eps",          "rope_theta",          "hidden_act",
    "tie_word_embeddings", "head_dim",                "rope_scaling",          "torch_dtype",         "dtype",
    "attention_dropout",   "attention_bias",          "mlp_bias",              "pretraining_tp",      "use_sliding_window",
    "sliding_window",      "max_window_layers",       "quantization",          "quantization_config", "num_experts",
    "num_local_experts",   "num_experts_per_tok",     "moe_intermediate_size", "norm_topk_prob",      "decoder_sparse_step",
    "mlp_only_layers",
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
    for ([_][]const u8{ "quantization", "quantization_config" }) |key| if (o.get(key)) |q| {
        const got = try quant(a, key, q, why) orelse return null;
        if (c.quant) |had| if (had.bits != got.bits or had.group != got.group) return refuse(Config, a, key, "equal to quantization", why);
        c.quant = got;
    };
    if (try moe(a, o, c.intermediate, why)) |m| c.moe = m else if (why.*.len > 0) return null;
    return c;
}

/// MLX's affine block: bits 4 or 8, group_size 32, 64 or 128, mode affine; per-module overrides are refused.
fn quant(a: Allocator, key: []const u8, q: std.json.Value, why: *[]const u8) !?Quant {
    if (q != .object) return refuse(Quant, a, key, "an MLX affine object", why);
    var it = q.object.iterator();
    while (it.next()) |e| if (!oneOf(e.key_ptr.*, &.{ "bits", "group_size", "mode" })) {
        why.* = try std.fmt.allocPrint(a, "Day-0 does not implement {s} key \"{s}\" (one width and group for every tensor)", .{ key, e.key_ptr.* });
        return null;
    };
    if (q.object.get("mode")) |m| if (m != .string or !std.mem.eql(u8, m.string, "affine")) return refuse(Quant, a, "quantization mode", "\"affine\"", why);
    const bits = try need(a, q.object, "bits", why) orelse return named(Quant, a, key, why);
    const group = try need(a, q.object, "group_size", why) orelse return named(Quant, a, key, why);
    if (bits != 4 and bits != 8) return refuse(Quant, a, "quantization bits", "4 or 8", why);
    if (group != 32 and group != 64 and group != 128) return refuse(Quant, a, "quantization group_size", "32, 64 or 128", why);
    return .{ .bits = @intCast(bits), .group = @intCast(group) };
}

/// Experts in every layer: Qwen's num_experts with norm_topk_prob given, or Mixtral's num_local_experts (renormalized).
fn moe(a: Allocator, o: std.json.ObjectMap, intermediate: u32, why: *[]const u8) !?Moe {
    why.* = "";
    const qwen = o.get("num_experts") != null;
    const mixtral = o.get("num_local_experts") != null;
    if (!qwen and !mixtral) {
        for ([_][]const u8{ "num_experts_per_tok", "moe_intermediate_size", "norm_topk_prob", "decoder_sparse_step", "mlp_only_layers" }) |key|
            if (o.get(key) != null) return refuse(Moe, a, key, "with num_experts or num_local_experts", why);
        return null;
    }
    if (qwen and mixtral) return refuse(Moe, a, "num_local_experts", "absent with num_experts", why);
    const experts = try need(a, o, if (qwen) "num_experts" else "num_local_experts", why) orelse return null;
    const top_k = try need(a, o, "num_experts_per_tok", why) orelse return null;
    if (experts < 2 or experts > max_experts or top_k > max_top_k or top_k > experts) {
        why.* = try std.fmt.allocPrint(a, "Day-0 routes 2 to {d} experts, the top 1 to {d} (this config: {d} experts, top {d})", .{ max_experts, max_top_k, experts, top_k });
        return null;
    }
    var norm_topk = true; // Mixtral's softmax over the picked logits is the full softmax renormalized
    if (qwen) {
        const v = o.get("norm_topk_prob") orelse return missing(Moe, a, "norm_topk_prob", why);
        if (v != .bool) return refuse(Moe, a, "norm_topk_prob", "true or false", why);
        norm_topk = v.bool;
    } else if (o.get("norm_topk_prob") != null) return refuse(Moe, a, "norm_topk_prob", "absent with num_local_experts", why);
    if (o.get("decoder_sparse_step")) |v| if ((number(v) orelse -1) != 1) return refuse(Moe, a, "decoder_sparse_step", "1 (experts in every layer)", why);
    if (o.get("mlp_only_layers")) |v| if (v != .array or v.array.items.len != 0) return refuse(Moe, a, "mlp_only_layers", "[] (experts in every layer)", why);
    const width = if (o.get("moe_intermediate_size") != null) try need(a, o, "moe_intermediate_size", why) orelse return null else intermediate;
    return .{ .experts = experts, .top_k = top_k, .width = width, .norm_topk = norm_topk };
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

/// A tensor's dims as safetensors lists them (HF linear weights are [out, in]; stacked experts lead with E).
pub const Shape = struct {
    dims: [3]usize,
    rank: u8,
    fn of(d: []const usize) Shape {
        var out: Shape = .{ .dims = .{ 0, 0, 0 }, .rank = @intCast(d.len) };
        for (d, 0..) |x, k| out.dims[k] = x;
        return out;
    }
    pub fn slice(s: *const Shape) []const usize {
        return s.dims[0..s.rank];
    }
};

/// Part `part` of a linear [out, in] (times `stack` experts when stack > 0): BF16 weight, or MLX's codes and groups.
fn linear(c: Config, out: usize, in: usize, stack: usize, part: []const u8, d: Dtype) ?Shape {
    const lead: []const usize = if (stack > 0) &.{stack} else &.{};
    var dims: [3]usize = undefined;
    @memcpy(dims[0..lead.len], lead);
    const rest = dims[lead.len..][0..2];
    if (std.mem.eql(u8, part, "weight") and d == .bf16) {
        rest.* = .{ out, in };
    } else if (c.quant) |q| {
        if (std.mem.eql(u8, part, "weight") and d == .u32 and in * q.bits % 32 == 0) {
            rest.* = .{ out, in * q.bits / 32 };
        } else if ((std.mem.eql(u8, part, "scales") or std.mem.eql(u8, part, "biases")) and d == .bf16 and in % q.group == 0) {
            rest.* = .{ out, in / q.group };
        } else return null;
    } else return null;
    return Shape.of(dims[0 .. lead.len + 2]);
}

fn eat(name: []const u8, prefix: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, name, prefix)) name[prefix.len..] else null;
}

/// "N.<rest>" with N a canonical index below `limit`: N and the rest.
fn index(name: []const u8, limit: usize) ?struct { usize, []const u8 } {
    const dot = std.mem.indexOfScalar(u8, name, '.') orelse return null;
    if (dot == 0 or (dot > 1 and name[0] == '0')) return null;
    const i = std.fmt.parseInt(usize, name[0..dot], 10) catch return null;
    return if (i < limit) .{ i, name[dot + 1 ..] } else null;
}

/// "<base>.<part>": the base and its part (weight, scales or biases).
fn split(name: []const u8) ?struct { []const u8, []const u8 } {
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return null;
    return .{ name[0..dot], name[dot + 1 ..] };
}

/// The shape Day-0 reads `name` with as dtype `d` under `c`; null for a tensor or dtype it does not implement.
pub fn expected(c: Config, name: []const u8, d: Dtype) ?Shape {
    const h: usize = c.hidden;
    const q: usize = @as(usize, c.heads) * c.head_dim;
    const kv: usize = @as(usize, c.kv_heads) * c.head_dim;
    const ff: usize = c.intermediate;
    const vec = d == .bf16; // norms and biases are BF16 vectors
    if (std.mem.eql(u8, name, "model.norm.weight")) return if (vec) Shape.of(&.{h}) else null;
    const top = split(name) orelse return null;
    if (std.mem.eql(u8, top[0], "model.embed_tokens")) return linear(c, c.vocab, h, 0, top[1], d);
    if (std.mem.eql(u8, top[0], "lm_head")) return if (c.tie_embeddings) null else linear(c, c.vocab, h, 0, top[1], d);
    const layer = index(eat(name, "model.layers.") orelse return null, c.layers) orelse return null;
    const rest = layer[1];
    const vectors = [_]struct { []const u8, usize }{
        .{ "input_layernorm.weight", h },           .{ "post_attention_layernorm.weight", h }, .{ "self_attn.q_proj.bias", q },
        .{ "self_attn.k_proj.bias", kv },           .{ "self_attn.v_proj.bias", kv },          .{ "self_attn.q_norm.weight", c.head_dim },
        .{ "self_attn.k_norm.weight", c.head_dim },
    };
    for (vectors) |t| if (std.mem.eql(u8, rest, t[0])) return if (vec) Shape.of(&.{t[1]}) else null;
    const lin = split(rest) orelse return null;
    const attn = [_]struct { []const u8, usize, usize }{
        .{ "self_attn.q_proj", q, h }, .{ "self_attn.k_proj", kv, h }, .{ "self_attn.v_proj", kv, h }, .{ "self_attn.o_proj", h, q },
    };
    for (attn) |t| if (std.mem.eql(u8, lin[0], t[0])) return linear(c, t[1], t[2], 0, lin[1], d);
    const m = c.moe orelse {
        const mlp = [_]struct { []const u8, usize, usize }{ .{ "mlp.gate_proj", ff, h }, .{ "mlp.up_proj", ff, h }, .{ "mlp.down_proj", h, ff } };
        for (mlp) |t| if (std.mem.eql(u8, lin[0], t[0])) return linear(c, t[1], t[2], 0, lin[1], d);
        return null;
    };
    const e: usize = m.experts;
    const w: usize = m.width;
    if (std.mem.eql(u8, lin[0], "mlp.gate") or std.mem.eql(u8, lin[0], "block_sparse_moe.gate")) return linear(c, e, h, 0, lin[1], d);
    const stacked = [_]struct { []const u8, usize, usize }{ .{ "mlp.switch_mlp.gate_proj", w, h }, .{ "mlp.switch_mlp.up_proj", w, h }, .{ "mlp.switch_mlp.down_proj", h, w } };
    for (stacked) |t| if (std.mem.eql(u8, lin[0], t[0])) return linear(c, t[1], t[2], e, lin[1], d);
    const banks = [_]struct { []const u8, [3][]const u8 }{ .{ "mlp.experts.", .{ "gate_proj", "up_proj", "down_proj" } }, .{ "block_sparse_moe.experts.", .{ "w1", "w3", "w2" } } };
    for (banks) |b| if (eat(lin[0], b[0])) |tail| {
        const x = index(tail, e) orelse return null;
        for (b[1], [_][2]usize{ .{ w, h }, .{ w, h }, .{ h, w } }) |nm, dims| if (std.mem.eql(u8, x[1], nm)) return linear(c, dims[0], dims[1], 0, lin[1], d);
    };
    return null;
}

/// Null when `name` is a tensor Day-0 reads with its config's dtype and shape; else why it is refused.
pub fn tensor(a: Allocator, c: Config, name: []const u8, d: Dtype, shape: []const usize) !?[]const u8 {
    const want = expected(c, name, d) orelse {
        if (expected(c, name, .bf16) != null or expected(c, name, .u32) != null)
            return try std.fmt.allocPrint(a, "Day-0 does not read {s} as {t} under this config", .{ name, d });
        return try std.fmt.allocPrint(a, "Day-0 does not implement tensor {s}", .{name});
    };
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

/// A refusal from inside block `key`, naming the block.
fn named(comptime T: type, a: Allocator, key: []const u8, why: *[]const u8) !?T {
    why.* = try std.fmt.allocPrint(a, "{s}: {s}", .{ key, why.* });
    return null;
}

fn missing(comptime T: type, a: Allocator, key: []const u8, why: *[]const u8) !?T {
    why.* = try std.fmt.allocPrint(a, "config.json has no {s}, and Day-0 assumes no default", .{key});
    return null;
}

fn refuse(comptime T: type, a: Allocator, key: []const u8, want: []const u8, why: *[]const u8) !?T {
    why.* = try std.fmt.allocPrint(a, "Day-0 implements {s} {s} only", .{ key, want });
    return null;
}

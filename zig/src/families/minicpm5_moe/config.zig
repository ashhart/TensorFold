//! MiniCPM5 MoE admission from config.json: every key read or named inert, none defaulted, refusals by key.
const std = @import("std");

pub const model_type = "minicpm5_moe";
pub const architecture = "MiniCPM5MoEForCausalLM";

pub const max_dim = 1 << 16;
pub const max_vocab = 1 << 20;
pub const max_layers = 256;
pub const max_experts = 1024;
pub const max_top_k = 64;
pub const max_head_dim = 512;
pub const max_window = 1 << 24;
pub const max_eos = 8;

pub const Config = struct {
    hidden: u32,
    intermediate: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    window: u32,
    eps: f64,
    rope_theta: f64,
    tie: bool,
    gated: bool,
    experts: u32,
    shared: u32,
    top_k: u32,
    moe_inter: u32,
    dense_layers: u32,
    routed_scale: f64,
    eos: [max_eos]u32 = @splat(0),
    eos_len: u8 = 0,

    /// Layers below first_k_dense_replace keep the dense MLP; every later layer routes to experts.
    pub fn isMoe(c: Config, layer: usize) bool {
        return layer >= c.dense_layers;
    }
    /// q_proj's rows: each head's query, then (gated) that head's output gate.
    pub fn qRows(c: Config) u64 {
        return @as(u64, c.heads) * c.head_dim * @as(u64, if (c.gated) 2 else 1);
    }
    pub fn kvRows(c: Config) u64 {
        return @as(u64, c.kv_heads) * c.head_dim;
    }
    pub fn attnWidth(c: Config) u64 {
        return @as(u64, c.heads) * c.head_dim;
    }
    /// The shared experts run as one MLP of n_shared_experts * moe_intermediate_size.
    pub fn sharedInter(c: Config) u32 {
        return c.shared * c.moe_inter;
    }
    pub fn moeLayers(c: Config) u32 {
        return c.layers - c.dense_layers;
    }
    pub fn eosIds(c: *const Config) []const u32 {
        return c.eos[0..c.eos_len];
    }
};

/// Keys with no arithmetic: names, token ids the server reads elsewhere, and training settings.
const inert = [_][]const u8{ "_name_or_path", "bos_token_id", "pad_token_id", "initializer_range", "transformers_version", "use_cache" };
/// Keys read below; each one is required unless its check says otherwise.
const read = [_][]const u8{
    "architectures",     "model_type",              "eos_token_id",          "hidden_act",            "hidden_size",
    "intermediate_size", "max_position_embeddings", "num_attention_heads",   "num_hidden_layers",     "num_key_value_heads",
    "rms_norm_eps",      "rope_scaling",            "rope_theta",            "tie_word_embeddings",   "torch_dtype",
    "dtype",             "vocab_size",              "head_dim",              "moe_intermediate_size", "n_routed_experts",
    "n_shared_experts",  "num_experts_per_tok",     "first_k_dense_replace", "routed_scaling_factor", "use_gated_attention",
};

/// The admitted config, or null with `why` naming the first key or value MiniCPM5 MoE does not implement.
pub fn parse(a: std.mem.Allocator, raw: []const u8, why: *[]const u8) !?Config {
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
    while (it.next()) |e| if (!oneOf(e.key_ptr.*, &inert) and !oneOf(e.key_ptr.*, &read)) {
        why.* = try std.fmt.allocPrint(a, "config key \"{s}\" is not implemented for {s}", .{ e.key_ptr.*, model_type });
        return null;
    };
    const mt = o.get("model_type") orelse return missing(a, "model_type", why);
    if (mt != .string or !std.mem.eql(u8, mt.string, model_type)) return refuse(a, "model_type", "\"" ++ model_type ++ "\"", why);
    const arch = o.get("architectures") orelse return missing(a, "architectures", why);
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or !std.mem.eql(u8, arch.array.items[0].string, architecture))
        return refuse(a, "architectures", "[\"" ++ architecture ++ "\"]", why);
    var c: Config = .{
        .hidden = try int(a, o, "hidden_size", 64, max_dim, why) orelse return null,
        .intermediate = try int(a, o, "intermediate_size", 1, max_dim, why) orelse return null,
        .layers = try int(a, o, "num_hidden_layers", 1, max_layers, why) orelse return null,
        .heads = try int(a, o, "num_attention_heads", 1, 1024, why) orelse return null,
        .kv_heads = try int(a, o, "num_key_value_heads", 1, 1024, why) orelse return null,
        .head_dim = try int(a, o, "head_dim", 2, max_head_dim, why) orelse return null,
        .vocab = try int(a, o, "vocab_size", 2, max_vocab, why) orelse return null,
        .window = try int(a, o, "max_position_embeddings", 1, max_window, why) orelse return null,
        .eps = try float(a, o, "rms_norm_eps", why) orelse return null,
        .rope_theta = try float(a, o, "rope_theta", why) orelse return null,
        .tie = try flag(a, o, "tie_word_embeddings", why) orelse return null,
        .gated = try flag(a, o, "use_gated_attention", why) orelse return null,
        .experts = try int(a, o, "n_routed_experts", 1, max_experts, why) orelse return null,
        .shared = try int(a, o, "n_shared_experts", 0, 16, why) orelse return null,
        .top_k = try int(a, o, "num_experts_per_tok", 1, max_top_k, why) orelse return null,
        .moe_inter = try int(a, o, "moe_intermediate_size", 1, max_dim, why) orelse return null,
        .dense_layers = try int(a, o, "first_k_dense_replace", 0, max_layers, why) orelse return null,
        .routed_scale = try float(a, o, "routed_scaling_factor", why) orelse return null,
    };
    const act = o.get("hidden_act") orelse return missing(a, "hidden_act", why);
    if (act != .string or !std.mem.eql(u8, act.string, "silu")) return refuse(a, "hidden_act", "\"silu\"", why);
    if (o.get("rope_scaling")) |rs| if (rs != .null) return refuse(a, "rope_scaling", "null", why);
    if (o.get("torch_dtype") == null and o.get("dtype") == null) return missing(a, "torch_dtype", why);
    for ([_][]const u8{ "torch_dtype", "dtype" }) |key| if (o.get(key)) |v|
        if (v != .string or !std.mem.eql(u8, v.string, "bfloat16")) return refuse(a, key, "\"bfloat16\"", why);
    if (!(c.eps > 0 and c.eps < 1)) return refuse(a, "rms_norm_eps", "a value in (0, 1)", why);
    if (!(c.rope_theta > 1 and c.rope_theta < 1e12)) return refuse(a, "rope_theta", "a value in (1, 1e12)", why);
    if (!(c.routed_scale > 0 and c.routed_scale < 1e3)) return refuse(a, "routed_scaling_factor", "a value in (0, 1000)", why);
    if (c.head_dim % 2 != 0) return refuse(a, "head_dim", "an even width (rotary pairs)", why);
    if (c.heads % c.kv_heads != 0) return refuse(a, "num_key_value_heads", "a divisor of num_attention_heads", why);
    if (c.top_k > c.experts) return refuse(a, "num_experts_per_tok", "at most n_routed_experts", why);
    if (c.dense_layers > c.layers) return refuse(a, "first_k_dense_replace", "at most num_hidden_layers", why);
    const eos = o.get("eos_token_id") orelse return missing(a, "eos_token_id", why);
    if (!eosIds(&c, eos)) return refuse(a, "eos_token_id", "an id or a list of up to 8 ids below vocab_size", why);
    return c;
}

fn eosIds(c: *Config, v: std.json.Value) bool {
    const items: []const std.json.Value = switch (v) {
        .integer => (&v)[0..1],
        .array => |list| list.items,
        else => return false,
    };
    if (items.len == 0 or items.len > max_eos) return false;
    for (items, 0..) |item, i| {
        if (item != .integer or item.integer < 0 or item.integer >= c.vocab) return false;
        c.eos[i] = @intCast(item.integer);
    }
    c.eos_len = @intCast(items.len);
    return true;
}

fn oneOf(key: []const u8, list: []const []const u8) bool {
    for (list) |k| if (std.mem.eql(u8, k, key)) return true;
    return false;
}

fn missing(a: std.mem.Allocator, key: []const u8, why: *[]const u8) !?Config {
    why.* = try std.fmt.allocPrint(a, "config.json has no \"{s}\"", .{key});
    return null;
}

fn refuse(a: std.mem.Allocator, key: []const u8, want: []const u8, why: *[]const u8) !?Config {
    why.* = try std.fmt.allocPrint(a, "config key \"{s}\" must be {s}", .{ key, want });
    return null;
}

fn int(a: std.mem.Allocator, o: std.json.ObjectMap, key: []const u8, min: u32, max: u32, why: *[]const u8) !?u32 {
    const v = o.get(key) orelse {
        why.* = try std.fmt.allocPrint(a, "config.json has no \"{s}\"", .{key});
        return null;
    };
    if (v != .integer or v.integer < min or v.integer > max) {
        why.* = try std.fmt.allocPrint(a, "config key \"{s}\" must be an integer from {d} to {d}", .{ key, min, max });
        return null;
    }
    return @intCast(v.integer);
}

fn float(a: std.mem.Allocator, o: std.json.ObjectMap, key: []const u8, why: *[]const u8) !?f64 {
    const v = o.get(key) orelse {
        why.* = try std.fmt.allocPrint(a, "config.json has no \"{s}\"", .{key});
        return null;
    };
    const x: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => {
            why.* = try std.fmt.allocPrint(a, "config key \"{s}\" must be a number", .{key});
            return null;
        },
    };
    if (!std.math.isFinite(x)) {
        why.* = try std.fmt.allocPrint(a, "config key \"{s}\" must be finite", .{key});
        return null;
    }
    return x;
}

fn flag(a: std.mem.Allocator, o: std.json.ObjectMap, key: []const u8, why: *[]const u8) !?bool {
    const v = o.get(key) orelse {
        why.* = try std.fmt.allocPrint(a, "config.json has no \"{s}\"", .{key});
        return null;
    };
    if (v != .bool) {
        why.* = try std.fmt.allocPrint(a, "config key \"{s}\" must be true or false", .{key});
        return null;
    }
    return v.bool;
}

//! Published Ergo geometry and policy fields, read strictly before generic config accessors run.
const std = @import("std");
const Object = std.json.ObjectMap;
const Fault = error{ InvalidErgoConfig_model_type, InvalidErgoConfig_num_hidden_layers, InvalidErgoConfig_hidden_size, InvalidErgoConfig_vocab_size, InvalidErgoConfig_max_position_embeddings, InvalidErgoConfig_num_attention_heads, InvalidErgoConfig_num_key_value_heads, InvalidErgoConfig_head_dim, InvalidErgoConfig_local_attention_window, InvalidErgoConfig_global_attention_every_n_layers, InvalidErgoConfig_rope_theta, InvalidErgoConfig_global_attention_scale, InvalidErgoConfig_rms_norm_eps, InvalidErgoConfig_first_dense_intermediate_size, InvalidErgoConfig_num_experts, InvalidErgoConfig_num_experts_per_tok, InvalidErgoConfig_moe_intermediate_size, InvalidErgoConfig_shared_intermediate_size, InvalidErgoConfig_moe_routed_scaling_factor, InvalidErgoConfig_moe_expert_output_rms_norm, InvalidErgoConfig_num_dense_blocks, InvalidErgoConfig_moe_routing_method };
fn bad(comptime key: []const u8) Fault {
    return @field(Fault, "InvalidErgoConfig_" ++ key);
}
fn integer(o: Object, comptime key: []const u8, min: i64) Fault!usize {
    const v = o.get(key) orelse return bad(key);
    if (v != .integer or v.integer < min) return bad(key);
    return std.math.cast(usize, v.integer) orelse bad(key);
}
fn number(o: Object, comptime key: []const u8) Fault!f64 {
    const v = o.get(key) orelse return bad(key);
    const f: f64 = switch (v) {
        .integer => @floatFromInt(v.integer),
        .float => v.float,
        else => return bad(key),
    };
    if (!std.math.isFinite(f)) return bad(key);
    if ((std.mem.eql(u8, key, "rms_norm_eps") or std.mem.eql(u8, key, "rope_theta")) and f <= 0) return bad(key);
    return f;
}
/// A present scale; the published configs write null, which is no extra scale (1.0), as mlx_tf reads it.
fn scale(o: Object, comptime key: []const u8) Fault!f32 {
    if (o.get(key)) |v| if (v == .null) return 1.0;
    return narrow(o, key);
}
fn narrow(o: Object, comptime key: []const u8) Fault!f32 {
    const f: f32 = @floatCast(try number(o, key));
    if (!std.math.isFinite(f)) return bad(key);
    if ((std.mem.eql(u8, key, "rms_norm_eps") or std.mem.eql(u8, key, "rope_theta")) and f <= 0) return bad(key);
    return f;
}

pub const Fields = struct {
    num_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
    max_position: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    global_every: usize,
    num_dense_blocks: usize,
    first_dense_intermediate_size: usize,
    num_experts: usize,
    top_k: usize,
    moe_intermediate_size: usize,
    shared_intermediate_size: usize,
    rope_theta: f64,
    rms_eps: f32,
    global_attention_scale: f32,
    routed_scaling_factor: f32,
};

pub fn matches(o: Object) bool {
    if (o.get("model_type")) |v| if (v == .string and std.mem.eql(u8, v.string, "ergo")) {
        return true;
    };
    if (o.get("architectures")) |v| if (v == .array) {
        for (v.array.items) |name| if (name == .string and std.mem.eql(u8, name.string, "ErgoForCausalLM")) {
            return true;
        };
    };
    return false;
}

pub fn parse(o: Object) Fault!Fields {
    const mt = o.get("model_type") orelse return bad("model_type");
    if (mt != .string or !std.mem.eql(u8, mt.string, "ergo")) return bad("model_type");
    const norm = o.get("moe_expert_output_rms_norm") orelse return bad("moe_expert_output_rms_norm");
    if (norm != .bool or !norm.bool) return bad("moe_expert_output_rms_norm");
    const route = o.get("moe_routing_method") orelse return bad("moe_routing_method");
    if (route != .string or !std.mem.eql(u8, route.string, "sigmoid_topk")) return bad("moe_routing_method");
    const f: Fields = .{
        .num_layers = try integer(o, "num_hidden_layers", 1),
        .hidden_size = try integer(o, "hidden_size", 1),
        .vocab_size = try integer(o, "vocab_size", 1),
        .max_position = try integer(o, "max_position_embeddings", 1),
        .num_heads = try integer(o, "num_attention_heads", 1),
        .num_kv_heads = try integer(o, "num_key_value_heads", 1),
        .head_dim = try integer(o, "head_dim", 1),
        .sliding_window = try integer(o, "local_attention_window", 1),
        .global_every = try integer(o, "global_attention_every_n_layers", 1),
        .num_dense_blocks = try integer(o, "num_dense_blocks", 0),
        .first_dense_intermediate_size = try integer(o, "first_dense_intermediate_size", 1),
        .num_experts = try integer(o, "num_experts", 1),
        .top_k = try integer(o, "num_experts_per_tok", 1),
        .moe_intermediate_size = try integer(o, "moe_intermediate_size", 1),
        .shared_intermediate_size = try integer(o, "shared_intermediate_size", 1),
        .rope_theta = try number(o, "rope_theta"),
        .rms_eps = try narrow(o, "rms_norm_eps"),
        .global_attention_scale = try scale(o, "global_attention_scale"),
        .routed_scaling_factor = try narrow(o, "moe_routed_scaling_factor"),
    };
    if (f.hidden_size % 128 != 0) return bad("hidden_size");
    if (f.num_heads % f.num_kv_heads != 0) return bad("num_key_value_heads");
    if (f.num_experts > 256) return bad("num_experts");
    if (f.num_layers > 128) return bad("num_hidden_layers");
    if (f.num_dense_blocks > f.num_layers) return bad("num_dense_blocks");
    if (f.top_k > 32 or f.top_k > f.num_experts) return bad("num_experts_per_tok");
    return f;
}

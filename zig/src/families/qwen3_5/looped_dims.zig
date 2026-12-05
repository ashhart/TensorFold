//! The base layer widths the adapter's shapes derive from, read from the base checkpoint's config.json.
const std = @import("std");
const config = @import("looped_config.zig");

pub const Dims = struct {
    hidden: usize,
    intermediate: usize,
    /// Query projection rows: heads * head_dim, doubled by the output gate.
    q_out: usize,
    kv_out: usize,
    /// `o_proj` input: query heads * head_dim.
    attn_in: usize,
    /// GatedDeltaNet `out_proj` input: value heads * value head dim.
    lin_in: usize,
    qkv_out: usize,
    /// GatedDeltaNet `in_proj_a` and `in_proj_b` rows: one per value head.
    gate_out: usize,
    /// Rows of every `pass_delta`, `rem_delta` and `*_pass`/`*_rem` table; the adapter's, not the base's.
    pass_rows: usize = 7,
};

pub const Error = error{BadBaseConfig} || config.Error;

fn uint(o: std.json.ObjectMap, key: []const u8) Error!usize {
    const x = o.get(key) orelse {
        config.say("the base config.json text_config.{s} is missing", .{key});
        return error.BadBaseConfig;
    };
    if (x != .integer or x.integer < 1) {
        config.say("the base config.json text_config.{s} is {f}; it must be a positive integer", .{ key, std.json.fmt(x, .{}) });
        return error.BadBaseConfig;
    }
    return std.math.cast(usize, x.integer) orelse error.BadBaseConfig;
}

/// Read a Qwen3.5 text config (`root` is config.json parsed) and refuse a base that is not 64 layers.
pub fn fromConfig(root: std.json.Value) Error!Dims {
    if (root != .object or root.object.get("text_config") == null or root.object.get("text_config").? != .object) {
        config.say("the base config.json has no text_config object", .{});
        return error.BadBaseConfig;
    }
    const t = root.object.get("text_config").?.object;
    const layers = try uint(t, "num_hidden_layers");
    if (layers != config.base_layers) {
        config.say("the base config.json has {d} layers; the adapter's {d}..{d} core is for {d}", .{ layers, config.core_start, config.core_end, config.base_layers });
        return error.UnsupportedAdapterLayout;
    }
    const head_dim = try uint(t, "head_dim");
    const heads = try uint(t, "num_attention_heads");
    const gate: usize = if (t.get("attn_output_gate")) |g| (if (g == .bool and g.bool) 2 else 1) else 1;
    const k_heads = try uint(t, "linear_num_key_heads");
    const v_heads = try uint(t, "linear_num_value_heads");
    const dk = try uint(t, "linear_key_head_dim");
    const dv = try uint(t, "linear_value_head_dim");
    return .{
        .hidden = try uint(t, "hidden_size"),
        .intermediate = try uint(t, "intermediate_size"),
        .q_out = gate * heads * head_dim,
        .kv_out = try uint(t, "num_key_value_heads") * head_dim,
        .attn_in = heads * head_dim,
        .lin_in = v_heads * dv,
        .qkv_out = 2 * k_heads * dk + v_heads * dv,
        .gate_out = v_heads,
    };
}

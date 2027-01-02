//! GLM-5.4 (glm_loop) from config.json: full GLM-5.3's layer shape, a loop over its middle layers, and its image tower.
const std = @import("std");
const fields = @import("config_fields");
const dsa = @import("glm_dsa_config");
const cfg = @import("config.zig");
const config_dsa = @import("config_dsa.zig");

pub const model_type = "glm_loop";
const text_source = "config.json text_config";

/// The layers' order: `prelude` once, `body` `cycles` times on the same weights, `coda` once; no body: no loop.
pub const Loop = struct {
    prelude: u32 = 0,
    body: u32 = 0,
    coda: u32 = 0,
    cycles: u32 = 2,
    window: u32 = 128, // the newest keys a later cycle adds to the first cycle's
    mxfp8: bool = false, // the MXFP8 release, whose config.json names its codes; the BF16 one names none

    /// Layer runs a token takes: 106 for the 78 stored layers of the release.
    pub fn runs(l: Loop) u32 {
        return l.prelude + l.body * l.cycles + l.coda;
    }

    /// The stored layer that run `i` (below `runs`) executes.
    pub fn layerOf(l: Loop, i: u32) u32 {
        if (i < l.prelude) return i;
        const at = i - l.prelude;
        if (at < l.body * l.cycles) return l.prelude + at % l.body;
        return at - l.body * (l.cycles - 1) + l.prelude;
    }
};

const Pin = struct { []const u8, i64 };
/// text_config's widths and fixed counts, as the kernels take them.
const text_pins = [_]Pin{
    .{ "hidden_size", 6144 },       .{ "intermediate_size", 12288 }, .{ "moe_intermediate_size", 2048 },
    .{ "num_attention_heads", 64 }, .{ "num_key_value_heads", 64 },  .{ "qk_head_dim", 256 },
    .{ "qk_nope_head_dim", 192 },   .{ "qk_rope_head_dim", 64 },     .{ "v_head_dim", 256 },
    .{ "q_lora_rank", 2048 },       .{ "kv_lora_rank", 512 },        .{ "index_n_heads", 32 },
    .{ "index_head_dim", 128 },     .{ "index_topk", 2048 },         .{ "num_experts_per_tok", 8 },
    .{ "n_shared_experts", 1 },     .{ "n_group", 1 },               .{ "topk_group", 1 },
    .{ "loop_cycles", 2 },          .{ "loop_swa_window", 128 },
};
/// vision_config's shape: 24 blocks into the text model's width.
const vision_pins = [_]Pin{
    .{ "depth", 24 },              .{ "hidden_size", 1024 },                   .{ "intermediate_size", 4096 },
    .{ "num_heads", 16 },          .{ "patch_size", 14 },                      .{ "spatial_merge_size", 2 },
    .{ "temporal_patch_size", 2 }, .{ "in_channels", 3 },                      .{ "image_size", 448 },
    .{ "out_hidden_size", 6144 },  .{ "projection_intermediate_size", 10240 },
};
const text_flags = [_]struct { []const u8, bool }{
    .{ "rope_interleave", true },               .{ "indexer_rope_interleave", true }, .{ "norm_topk_prob", true },
    .{ "index_share_for_mtp_iteration", true }, .{ "attention_bias", false },         .{ "tie_word_embeddings", false },
};
const text_words = [_]struct { []const u8, []const u8 }{
    .{ "model_type", "glm_loop_text" }, .{ "dtype", "bfloat16" },       .{ "hidden_act", "silu" },
    .{ "scoring_func", "sigmoid" },     .{ "topk_method", "noaux_tc" }, .{ "moe_router_dtype", "float32" },
};

/// Writes why `source`'s `key` is refused where config_fields' own readers have no such rule.
fn refuse(r: fields.Reader, key: []const u8, comptime why: []const u8, args: anytype) fields.Error {
    var w: std.Io.Writer = .fixed(&r.problem.bytes);
    w.print("{s}: {s} " ++ why, .{ r.source, key } ++ args) catch {}; // full: the text is cut, not refused
    r.problem.len = w.end;
    return error.BadConfigField;
}

fn pinned(r: fields.Reader, pins: []const Pin) !void {
    for (pins) |p| {
        const v = try r.requiredInt(i64, p[0], fields.any_int);
        if (v != p[1]) return refuse(r, p[0], "is {d}, not {d}", .{ v, p[1] });
    }
}

fn word(r: fields.Reader, key: []const u8, want: []const u8) !void {
    const v = try r.requiredString(key);
    if (!std.mem.eql(u8, v, want)) return refuse(r, key, "is \"{s}\", not \"{s}\"", .{ v, want });
}

fn number(r: fields.Reader, key: []const u8, want: f64) !void {
    const v = try r.requiredFloat(key);
    if (v != want) return refuse(r, key, "is {d}, not {d}", .{ v, want });
}

fn array(r: fields.Reader, key: []const u8) ![]const std.json.Value {
    const v = try r.value(key);
    return if (v == .array) v.array.items else refuse(r, key, "is not an array", .{});
}

/// `key` names one word a layer; `want` gives layer i's, or null when either of `either` may stand there.
fn perLayer(r: fields.Reader, key: []const u8, layers: u32, either: [2][]const u8, want: anytype) !void {
    const items = try array(r, key);
    if (items.len != layers) return refuse(r, key, "has {d} entries for {d} layers", .{ items.len, layers });
    for (items, 0..) |v, i| {
        if (v != .string) return refuse(r, key, "entry {d} is not a string", .{i});
        if (want.at(@intCast(i))) |w| {
            if (!std.mem.eql(u8, v.string, w)) return refuse(r, key, "entry {d} is \"{s}\", not \"{s}\"", .{ i, v.string, w });
        } else if (!std.mem.eql(u8, v.string, either[0]) and !std.mem.eql(u8, v.string, either[1]))
            return refuse(r, key, "entry {d} is \"{s}\", not \"{s}\" or \"{s}\"", .{ i, v.string, either[0], either[1] });
    }
}

/// Whether the config's quantization block is by `method`.
fn named(root: std.json.ObjectMap, method: []const u8) bool {
    const q = cfg.quantBlock(root) orelse return false;
    const v = q.get("quant_method") orelse return false;
    return v == .string and std.mem.eql(u8, v.string, method);
}

fn eos(r: fields.Reader, vocab: u32) !void {
    const ids = try array(r, "eos_token_id");
    if (ids.len == 0 or ids.len > 3) return refuse(r, "eos_token_id", "has {d} ids, not 1 to 3", .{ids.len});
    for (ids) |v| if (v != .integer or v.integer < 0 or v.integer >= vocab)
        return refuse(r, "eos_token_id", "holds an id outside the {d}-id vocabulary", .{vocab});
}

fn rope(r: fields.Reader) !void {
    const p: fields.Reader = .{ .object = try r.requiredObject("rope_parameters"), .source = text_source ++ " rope_parameters", .problem = r.problem };
    try word(p, "rope_type", "default");
    try number(p, "rope_theta", 8e6);
    try number(p, "partial_rotary_factor", 1);
    const s = try array(p, "mrope_section");
    const want = [_]i64{ 8, 12, 12 };
    if (s.len != want.len) return refuse(p, "mrope_section", "has {d} sections, not 3", .{s.len});
    for (s, want) |v, w| if (v != .integer or v.integer != w) return refuse(p, "mrope_section", "is not [8, 12, 12]", .{});
}

/// config.json of a glm_loop checkpoint: widths as released, smaller counts pass; `problem` names what is refused.
pub fn parse(gpa: std.mem.Allocator, json: []const u8, problem: *fields.Problem) !cfg.Config {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch |err| {
        if (err == error.OutOfMemory) return err;
        return refuse(.{ .object = .empty, .source = "config.json", .problem = problem }, "document", "is not valid JSON", .{});
    };
    defer parsed.deinit();
    const root: fields.Reader = .{ .object = try fields.object(parsed.value, .{ .source = "config.json", .key = "document" }, problem), .source = "config.json", .problem = problem };
    try word(root, "model_type", model_type);
    if (try root.requiredFlag("tie_word_embeddings")) return refuse(root, "tie_word_embeddings", "is true: the head is its own matrix", .{});
    const t: fields.Reader = .{ .object = try root.requiredObject("text_config"), .source = text_source, .problem = problem };
    for (text_words) |w| try word(t, w[0], w[1]);
    try pinned(t, &text_pins);
    for (text_flags) |f| if (try t.requiredFlag(f[0]) != f[1]) return refuse(t, f[0], "is {}, not {}", .{ !f[1], f[1] });
    try number(t, "rms_norm_eps", 1e-5);
    try number(t, "routed_scaling_factor", 2.5);
    try rope(t);

    const layers = try t.requiredInt(u32, "num_hidden_layers", .{ .min = 3, .max = 78 });
    const dense = try t.requiredInt(u32, "first_k_dense_replace", .{ .min = 0, .max = layers });
    _ = try t.requiredInt(u32, "n_routed_experts", .{ .min = 8, .max = 256 });
    _ = try t.requiredInt(u32, "num_nextn_predict_layers", .{ .min = 0, .max = 1 });
    _ = try t.requiredInt(u32, "max_position_embeddings", .{ .min = 1, .max = 1048576 });
    const vocab = try t.requiredInt(u32, "vocab_size", .{ .min = 128, .max = 154880 });
    if (vocab % 128 != 0) return refuse(t, "vocab_size", "is {d}, not a multiple of 128", .{vocab});
    try eos(t, vocab);
    const part: fields.Ints = .{ .min = 1, .max = layers };
    const loop: Loop = .{
        .prelude = try t.requiredInt(u32, "loop_prelude_layers", part),
        .body = try t.requiredInt(u32, "loop_layers", part),
        .coda = try t.requiredInt(u32, "loop_coda_layers", part),
        .mxfp8 = named(root.object, "mxfp8"),
    };
    if (loop.prelude + loop.body + loop.coda != layers)
        return refuse(t, "loop_layers", "and its prelude and coda hold {d} layers, not num_hidden_layers' {d}", .{ loop.prelude + loop.body + loop.coda, layers });
    try perLayer(t, "layer_types", layers, @splat(""), struct {
        fn at(_: @This(), _: u32) ?[]const u8 {
            return "indexed_attention";
        }
    }{});
    try perLayer(t, "mlp_layer_types", layers, @splat(""), struct {
        dense: u32,
        fn at(s: @This(), i: u32) ?[]const u8 {
            return if (i < s.dense) "dense" else "sparse";
        }
    }{ .dense = dense });
    // the loop and the coda each open on a layer with its own indexer, so no list of picks crosses their edges
    try perLayer(t, "indexer_types", layers, .{ "full", "shared" }, struct {
        l: Loop,
        fn at(s: @This(), i: u32) ?[]const u8 {
            return if (i == 0 or i == s.l.prelude or i == s.l.prelude + s.l.body) "full" else null;
        }
    }{ .l = loop });

    const v: fields.Reader = .{ .object = try root.requiredObject("vision_config"), .source = "config.json vision_config", .problem = problem };
    try word(v, "model_type", "glm_loop_vision");
    try word(v, "hidden_act", "silu");
    try pinned(v, &vision_pins);
    if (!try v.requiredFlag("attention_bias")) return refuse(v, "attention_bias", "is false: the tower's projections carry biases", .{});
    var c = try config_dsa.fromText(root.object, t.object, try dsa.fromText(t.object));
    c.loop = loop;
    return c;
}

test {
    _ = @import("config_loop_test.zig");
}

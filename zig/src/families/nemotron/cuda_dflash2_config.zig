//! A published DFlash2 config.json read for a Nemotron target: every field is used, pinned or known to be inert.
const std = @import("std");
const shared = @import("dflash").config;

pub const Config = shared.Config;
/// The target a drafter must be made for.
pub const Target = struct { hidden: usize, vocab: usize, layers: usize };

const Object = std.json.ObjectMap;
/// What a field may say: anything (read below, or `inert`), or one value alone.
const Rule = union(enum) { read, inert, null_only, no, yes, one, zero, text: []const u8 };
const Field = struct { []const u8, Rule };

/// `inert`: training's or the tokenizer's, no part of the draft pass (its tensors' types and shapes are checked).
const top = [_]Field{
    .{ "architectures", .read },            .{ "dflash_config", .read },                 .{ "hidden_size", .read },
    .{ "intermediate_size", .read },        .{ "num_hidden_layers", .read },             .{ "vocab_size", .read },
    .{ "draft_vocab_size", .read },         .{ "num_attention_heads", .read },           .{ "num_key_value_heads", .read },
    .{ "head_dim", .read },                 .{ "sliding_window", .read },                .{ "rms_norm_eps", .read },
    .{ "rope_theta", .read },               .{ "rope_parameters", .read },               .{ "rope_scaling", .read },
    .{ "layer_types", .read },              .{ "block_size", .read },                    .{ "num_target_layers", .read },
    .{ "is_causal", .read },                .{ "model_type", .{ .text = "qwen3" } },     .{ "hidden_act", .{ .text = "silu" } },
    .{ "dtype", .{ .text = "bfloat16" } },  .{ "torch_dtype", .{ .text = "bfloat16" } }, .{ "attention_bias", .no },
    .{ "tie_word_embeddings", .no },        .{ "has_embed_tokens", .no },                .{ "use_gemma_norm", .no },
    .{ "attention_sink_bias", .no },        .{ "use_sliding_window", .yes },             .{ "rope_is_neox_style", .yes },
    .{ "is_neox_style", .yes },             .{ "attention_dropout", .zero },             .{ "partial_rotary_factor", .one },
    .{ "max_position_embeddings", .inert }, .{ "initializer_range", .inert },            .{ "max_window_layers", .inert },
    .{ "pad_token_id", .inert },            .{ "bos_token_id", .inert },                 .{ "eos_token_id", .inert },
    .{ "transformers_version", .inert },    .{ "auto_map", .inert },                     .{ "use_cache", .inert },
};
const nested = [_]Field{
    .{ "block_size", .read },                 .{ "target_layer_ids", .read },    .{ "mask_token_id", .read },
    .{ "conv_kernel_size", .read },           .{ "conv_group_size", .read },     .{ "selector_rank", .read },
    .{ "selector_top_k", .read },             .{ "num_target_layers", .read },   .{ "attention_mode", .{ .text = "gqa" } },
    .{ "attention_sink_bias", .no },          .{ "output_multiplier", .one },    .{ "final_logit_softcapping", .null_only },
    .{ "attention_value_scale", .null_only }, .{ "projector_type", .null_only }, .{ "mask_token", .inert },
};
const rope_fields = [_]Field{ .{ "rope_theta", .read }, .{ "rope_type", .{ .text = "default" } }, .{ "partial_rotary_factor", .one }, .{ "use_fope", .no } };

/// `dir`'s config.json against `target`; a refusal logs the field it names.
pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: Target) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return error.DFlash2Config;
    defer gpa.free(bytes);
    var field: []const u8 = "";
    const c = parse(gpa, bytes, target, &field) catch |err| {
        if (field.len > 0) std.log.err("--drafter: {s}: this server does not serve its \"{s}\"", .{ path, field });
        return err;
    };
    return c;
}

/// The config, or DFlash2Config with the field at fault in `field` (one of the names above, or the unknown one's list).
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8, target: Target, field: *[]const u8) !Config {
    const doc = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.DFlash2Config;
    defer doc.deinit();
    if (doc.value != .object) return error.DFlash2Config;
    var r: Reader = .{ .o = doc.value.object, .field = field };
    try r.known(&top, "an unknown top-level field");
    const d = try r.nestedObject("dflash_config");
    var n: Reader = .{ .o = d, .field = field };
    try n.known(&nested, "an unknown dflash_config field");
    const names = r.o.get("architectures") orelse return r.bad("architectures");
    if (names != .array or names.array.items.len != 1 or names.array.items[0] != .string or !std.mem.eql(u8, names.array.items[0].string, "DFlash2DraftModel")) return r.bad("architectures");
    var c: Config = .{
        .hidden = try r.count("hidden_size"),
        .intermediate = try r.count("intermediate_size"),
        .layers = try r.count("num_hidden_layers"),
        .vocab = try r.count("vocab_size"),
        .heads = try r.count("num_attention_heads"),
        .kv_heads = try r.count("num_key_value_heads"),
        .head_dim = try r.count("head_dim"),
        .target_layers = std.math.cast(u32, target.layers) orelse return error.DraftForAnotherTarget,
        .block = try n.count("block_size"),
        .mask = try n.whole("mask_token_id"),
        .window = try r.count("sliding_window"),
        .group = try n.count("conv_group_size"),
        .conv = try n.count("conv_kernel_size"),
        .rank = try n.count("selector_rank"),
        .topk = try n.count("selector_top_k"),
        .eps = @floatCast(try r.number("rms_norm_eps")),
        .theta = try r.theta(),
        .causal = try r.flag("is_causal"),
        .taps = @splat(0),
        .tap_count = 0,
    };
    for ([_]struct { []const u8, u32 }{ .{ "block_size", c.block }, .{ "draft_vocab_size", c.vocab } }) |same| {
        if (r.o.get(same[0]) != null and try r.count(same[0]) != same[1]) return r.bad(same[0]);
    }
    for ([_]Reader{ r, n }) |x| if (x.o.get("num_target_layers")) |v| {
        if (v != .null and try x.count("num_target_layers") != c.target_layers) return error.DraftForAnotherTarget;
    };
    const types = r.o.get("layer_types") orelse return r.bad("layer_types");
    if (types != .array or types.array.items.len != c.layers) return r.bad("layer_types");
    for (types.array.items) |v| if (v != .string or !std.mem.eql(u8, v.string, "sliding_attention")) return r.bad("layer_types");
    const taps = d.get("target_layer_ids") orelse return n.bad("target_layer_ids");
    if (taps != .array or taps.array.items.len == 0 or taps.array.items.len > c.taps.len) return n.bad("target_layer_ids");
    for (taps.array.items, c.taps[0..taps.array.items.len]) |v, *t| {
        if (v != .integer or v.integer < 0 or v.integer >= target.layers) return n.bad("target_layer_ids");
        t.* = @intCast(v.integer);
    }
    c.tap_count = @intCast(taps.array.items.len);
    try c.bind(target.hidden, target.vocab, target.layers);
    // the launches' own bounds (dflash2_ops.zig): 128-wide heads, a top-k row of 16, the shared config's the rest
    if (c.head_dim != 128) return r.bad("head_dim");
    if (c.topk > 16) return n.bad("selector_top_k");
    c.check() catch return n.bad("dflash_config"); // sizes that do not fit together, a mask or a tap out of place
    return c;
}

const Reader = struct {
    o: Object,
    field: *[]const u8,

    fn bad(r: Reader, name: []const u8) error{DFlash2Config} {
        r.field.* = name;
        return error.DFlash2Config;
    }

    /// Every field is one of `fields` and says what its rule allows.
    fn known(r: Reader, fields: []const Field, unknown: []const u8) !void {
        for (r.o.keys(), r.o.values()) |name, v| {
            const f = for (fields) |f| {
                if (std.mem.eql(u8, f[0], name)) break f;
            } else {
                std.log.warn("--drafter: config.json holds \"{s}\", which this server does not know", .{name});
                return r.bad(unknown);
            };
            const ok = switch (f[1]) {
                .read, .inert => true,
                .null_only => v == .null,
                .no => v == .bool and !v.bool,
                .yes => v == .bool and v.bool,
                .one => value(v) == 1,
                .zero => value(v) == 0,
                .text => |t| v == .string and std.mem.eql(u8, v.string, t),
            };
            if (!ok) return r.bad(f[0]);
        }
    }

    fn value(v: std.json.Value) ?f64 {
        return switch (v) {
            .integer => |i| @floatFromInt(i),
            .float => |f| if (std.math.isFinite(f)) f else null,
            else => null,
        };
    }

    fn nestedObject(r: Reader, name: []const u8) !Object {
        const v = r.o.get(name) orelse return r.bad(name);
        return if (v == .object) v.object else r.bad(name);
    }

    fn whole(r: Reader, name: []const u8) !u32 {
        const v = r.o.get(name) orelse return r.bad(name);
        if (v != .integer) return r.bad(name);
        return std.math.cast(u32, v.integer) orelse r.bad(name);
    }

    fn count(r: Reader, name: []const u8) !u32 {
        const n = try r.whole(name);
        return if (n == 0) r.bad(name) else n;
    }

    fn number(r: Reader, name: []const u8) !f64 {
        return value(r.o.get(name) orelse return r.bad(name)) orelse r.bad(name);
    }

    fn flag(r: Reader, name: []const u8) !bool {
        const v = r.o.get(name) orelse return r.bad(name);
        return if (v == .bool) v.bool else r.bad(name);
    }

    /// The unscaled rope's base, the same wherever the config says it.
    fn theta(r: Reader) !f64 {
        var found: ?f64 = if (r.o.get("rope_theta") != null) try r.number("rope_theta") else null;
        for ([_][]const u8{ "rope_parameters", "rope_scaling" }) |name| {
            const v = r.o.get(name) orelse continue;
            if (v == .null) continue;
            if (v != .object) return r.bad(name);
            const rope: Reader = .{ .o = v.object, .field = r.field };
            rope.known(&rope_fields, name) catch return r.bad(name);
            const t = rope.number("rope_theta") catch return r.bad(name);
            if (found != null and found.? != t) return r.bad(name);
            found = t;
        }
        return found orelse r.bad("rope_theta");
    }
};

/// Whether `dir` holds a DFlash2 drafter by its architecture; a correlator head under that name is LiLiCorr's.
pub fn declared(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return false;
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return false;
    defer gpa.free(bytes);
    return isDFlash2(gpa, bytes);
}

pub fn isDFlash2(gpa: std.mem.Allocator, bytes: []const u8) bool {
    const Kind = struct { architectures: []const []const u8 = &.{}, dflash_config: struct { lilicorr_enabled: ?bool = null } = .{} };
    const doc = std.json.parseFromSlice(Kind, gpa, bytes, .{ .ignore_unknown_fields = true }) catch return false;
    defer doc.deinit();
    if (doc.value.dflash_config.lilicorr_enabled != null) return false;
    for (doc.value.architectures) |name| if (std.mem.eql(u8, name, "DFlash2DraftModel")) return true;
    return false;
}

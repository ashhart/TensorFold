//! Ling-3.1 / Ling-3.2 external DFlash2 draft model config parser and validator.
const std = @import("std");
const cfg = @import("config.zig");

pub const max_layers = 8;
pub const max_taps = 8;
pub const max_block = 16;
pub const head_dim: u32 = 128;
pub const default_full_window: u32 = 4096;

pub const Config = struct {
    causal: bool = false,
    hidden: u32 = 4096,
    intermediate: u32 = 12288,
    layers: u32 = 5,
    vocab: u32 = 157184,
    heads: u32 = 32,
    kv_heads: u32 = 8,
    head_dim: u32 = head_dim,
    target_layers: u32 = 72,
    block: u32 = 8,
    mask: u32 = 156894,
    window: u32 = default_full_window,
    group: u32 = 16,
    conv: u32 = 2,
    rank: u32 = 256,
    topk: u32 = 16,
    eps: f32 = 1e-6,
    theta: f64 = 6_000_000.0,
    taps: [max_taps]u32 = .{ 1, 18, 35, 52, 70, 0, 0, 0 },
    tap_count: u32 = 5,

    pub fn tapIds(c: *const Config) []const u32 {
        return c.taps[0..c.tap_count];
    }
    pub fn qWidth(c: *const Config) u32 {
        return c.heads * c.head_dim;
    }
    pub fn kvWidth(c: *const Config) u32 {
        return c.kv_heads * c.head_dim;
    }
    pub fn tapWidth(c: *const Config) u32 {
        return c.hidden * c.tap_count;
    }
    pub fn dynWidth(c: *const Config) u32 {
        return 2 * c.conv * (c.hidden / c.group);
    }
    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }
    pub fn depth(c: *const Config) u32 {
        return c.block - 1;
    }
};

fn obj(v: std.json.Value) !std.json.ObjectMap {
    return if (v == .object) v.object else error.BadDraftConfig;
}
fn uintField(o: std.json.ObjectMap, k: []const u8) !u32 {
    const v = o.get(k) orelse return error.BadDraftConfig;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.BadDraftConfig;
    return @intCast(v.integer);
}
fn numField(o: std.json.ObjectMap, k: []const u8) !f64 {
    const v = o.get(k) orelse return error.BadDraftConfig;
    const out: f64 = switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |n| n,
        else => return error.BadDraftConfig,
    };
    return if (std.math.isFinite(out)) out else error.BadDraftConfig;
}
fn strField(o: std.json.ObjectMap, k: []const u8, want: []const u8) !void {
    const v = o.get(k) orelse return error.BadDraftConfig;
    if (v != .string or !std.mem.eql(u8, v.string, want)) return error.BadDraftConfig;
}
fn boolField(o: std.json.ObjectMap, k: []const u8, want: bool) !void {
    const v = o.get(k) orelse return error.BadDraftConfig;
    if (v != .bool or v.bool != want) return error.BadDraftConfig;
}

fn configuredWindow() u32 {
    if (std.c.getenv("TF_LING_DFLASH_WINDOW")) |raw| {
        if (std.fmt.parseInt(u32, std.mem.span(raw), 10)) |v| {
            return std.mem.alignForward(u32, std.math.clamp(v, 128, 32768), 128);
        } else |_| {}
    }
    return default_full_window;
}

/// Parse and validate a DFlash2DraftModel config.json against a Ling target config.
pub fn parse(gpa: std.mem.Allocator, raw: []const u8, target: *const cfg.Config) !Config {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch return error.BadDraftConfig;
    defer parsed.deinit();
    const o = try obj(parsed.value);
    const d = try obj(o.get("dflash_config") orelse return error.BadDraftConfig);

    const arch = o.get("architectures") orelse return error.BadDraftConfig;
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.BadDraftConfig;
    try strField(o, "model_type", "qwen3");
    if (o.get("dtype")) |v| if (v != .string or !std.mem.eql(u8, v.string, "bfloat16")) return error.BadDraftConfig;
    try strField(o, "hidden_act", "silu");
    if (o.get("attention_bias")) |v| if (v != .bool or v.bool) return error.BadDraftConfig;
    if (o.get("tie_word_embeddings")) |v| if (v != .bool or v.bool) return error.BadDraftConfig;
    if (o.get("attention_dropout")) |_| if (try numField(o, "attention_dropout") != 0) return error.BadDraftConfig;

    const is_causal = if (o.get("is_causal")) |v| blk: {
        if (v != .bool) return error.BadDraftConfig;
        break :blk v.bool;
    } else false;

    const theta: f64 = blk: {
        if (o.get("rope_parameters")) |rp| {
            const rope = try obj(rp);
            if (rope.get("rope_type")) |rt| if (rt != .string or !std.mem.eql(u8, rt.string, "default")) return error.BadDraftConfig;
            break :blk try numField(rope, "rope_theta");
        }
        break :blk try numField(o, "rope_theta");
    };

    if (o.get("num_target_layers")) |v| if (v != .null) {
        if (v != .integer or v.integer != @as(i64, @intCast(target.layers))) return error.DraftForAnotherTarget;
    };
    if (d.get("num_target_layers")) |v| if (v != .null) {
        if (v != .integer or v.integer != @as(i64, @intCast(target.layers))) return error.DraftForAnotherTarget;
    };

    const window: u32 = blk: {
        if (o.get("sliding_window")) |sw| {
            if (sw == .integer and sw.integer > 0 and sw.integer <= std.math.maxInt(u32)) {
                break :blk @intCast(sw.integer);
            }
            if (sw != .null) return error.BadDraftConfig;
        }
        break :blk configuredWindow();
    };

    var c = Config{
        .causal = is_causal,
        .hidden = try uintField(o, "hidden_size"),
        .intermediate = try uintField(o, "intermediate_size"),
        .layers = try uintField(o, "num_hidden_layers"),
        .vocab = try uintField(o, "vocab_size"),
        .heads = try uintField(o, "num_attention_heads"),
        .kv_heads = try uintField(o, "num_key_value_heads"),
        .head_dim = try uintField(o, "head_dim"),
        .target_layers = @intCast(target.layers),
        .block = try uintField(d, "block_size"),
        .mask = try uintField(d, "mask_token_id"),
        .window = window,
        .group = try uintField(d, "conv_group_size"),
        .conv = try uintField(d, "conv_kernel_size"),
        .rank = try uintField(d, "selector_rank"),
        .topk = try uintField(d, "selector_top_k"),
        .eps = @floatCast(try numField(o, "rms_norm_eps")),
        .theta = theta,
        .taps = @splat(0),
        .tap_count = 0,
    };

    const taps = d.get("target_layer_ids") orelse return error.BadDraftConfig;
    if (taps != .array or taps.array.items.len == 0 or taps.array.items.len > max_taps) return error.BadDraftConfig;
    c.tap_count = @intCast(taps.array.items.len);
    for (taps.array.items, 0..) |v, i| {
        if (v != .integer or v.integer < 0 or v.integer >= @as(i64, @intCast(target.layers))) return error.BadDraftConfig;
        const id: u32 = @intCast(v.integer);
        for (c.taps[0..i]) |prev| if (prev == id) return error.BadDraftConfig;
        c.taps[i] = id;
    }

    if (o.get("layer_types")) |types| {
        if (types != .array or types.array.items.len != c.layers) return error.BadDraftConfig;
        for (types.array.items) |v| {
            if (v != .string) return error.BadDraftConfig;
            if (!std.mem.eql(u8, v.string, "full_attention") and !std.mem.eql(u8, v.string, "sliding_attention")) {
                return error.BadDraftConfig;
            }
        }
    }

    if (c.hidden != target.hidden or c.vocab != target.vocab) return error.DraftForAnotherTarget;
    if (c.layers == 0 or c.layers > max_layers or c.head_dim != head_dim) return error.BadDraftConfig;
    if (c.heads == 0 or c.kv_heads == 0 or c.heads % c.kv_heads != 0 or c.heads / c.kv_heads > 16) return error.BadDraftConfig;
    if (c.hidden % 256 != 0 or c.intermediate == 0 or c.intermediate % 256 != 0) return error.BadDraftConfig;
    if (c.group == 0 or c.hidden % c.group != 0 or c.conv != 2) return error.BadDraftConfig;
    if (c.block != 8 or c.window < c.block or c.mask >= c.vocab) return error.BadDraftConfig;
    if (c.rank != 256 or c.topk == 0 or c.topk > 16 or c.topk > c.vocab) return error.BadDraftConfig;
    if (!std.math.isFinite(c.eps) or c.eps <= 0 or !std.math.isFinite(c.theta) or c.theta <= 0) return error.BadDraftConfig;
    if (o.get("block_size")) |v| if (v != .integer or v.integer != c.block) return error.BadDraftConfig;
    return c;
}

test "ling dflash2 config: parses Ling-3.2-flash-DFlash2 and refuses target mismatches" {
    const a = std.testing.allocator;
    const raw =
        \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu",
        \\"hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":5,"vocab_size":157184,
        \\"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"num_target_layers":72,"block_size":8,
        \\"is_causal":false,"attention_bias":false,"tie_word_embeddings":false,"attention_dropout":0.0,
        \\"sliding_window":null,"rms_norm_eps":1e-6,"rope_parameters":{"rope_type":"default","rope_theta":6000000},
        \\"layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"],
        \\"dflash_config":{"block_size":8,"mask_token_id":156894,"conv_group_size":16,"conv_kernel_size":2,
        \\"selector_rank":256,"selector_top_k":16,"target_layer_ids":[1,18,35,52,70]}}
    ;
    var target: cfg.Config = undefined;
    target.hidden = 4096;
    target.vocab = 157184;
    target.layers = 72;
    const c = try parse(a, raw, &target);
    try std.testing.expect(!c.causal);
    try std.testing.expectEqual(@as(u32, 8), c.block);
    try std.testing.expectEqual(@as(u32, 7), c.depth());
    try std.testing.expectEqual(@as(u32, 1024), c.dynWidth());
    try std.testing.expectEqual(@as(u32, 20480), c.tapWidth());
    try std.testing.expectEqualSlices(u32, &.{ 1, 18, 35, 52, 70 }, c.tapIds());

    target.hidden = 2048;
    try std.testing.expectError(error.DraftForAnotherTarget, parse(a, raw, &target));
    target.hidden = 4096;
    target.layers = 40;
    try std.testing.expectError(error.DraftForAnotherTarget, parse(a, raw, &target));
}

//! Validated config.json parser for GLM-5.4 DFlash2 drafters (Speculators nested + flat dflash_config schemas).
const std = @import("std");
const gl_cfg = @import("config.zig");

pub const global_window: u32 = 16384;
pub const max_layers: usize = 8;
pub const max_taps: usize = 8;
pub const max_block: u32 = 16;
pub const max_top_k: u32 = 32;
pub const max_rank: u32 = 256;
pub const key_block: u32 = 256;

pub const Schema = enum {
    speculators_nested,
    flat_dflash_config,
};

pub const Config = struct {
    schema: Schema = .speculators_nested,
    layers: u32 = 5,
    heads: u32 = 96,
    kv_heads: u32 = 12,
    head_dim: u32 = 64,
    hidden: u32 = 6144,
    intermediate: u32 = 12288,
    vocab: u32 = 154880,
    window: u32 = 2048,
    block: u32 = 8,
    mask: u32 = 154856,
    rank: u32 = 256,
    topk: u32 = 16,
    group: u32 = 16,
    conv: u32 = 2,
    tap_count: u32 = 5,
    /// Strictly increasing execution boundaries in [0..effectiveLayers] (b==eff is pre-final-norm residual).
    boundaries: [max_taps]u32 = .{ 82, 88, 94, 100, 106, 0, 0, 0 },
    full: [max_layers]bool = @splat(false),
    theta: f64 = 8_000_000.0,
    eps: f32 = 1e-5,

    pub fn boundarySlice(c: *const Config) []const u32 {
        return c.boundaries[0..c.tap_count];
    }

    pub fn boundaryIndex(c: *const Config, boundary: u32) ?u32 {
        for (c.boundaries[0..c.tap_count], 0..) |b, i| {
            if (b == boundary) return @intCast(i);
        }
        return null;
    }

    pub fn qWidth(c: *const Config) u32 {
        return c.heads * c.head_dim;
    }

    pub fn kvWidth(c: *const Config) u32 {
        return c.kv_heads * c.head_dim;
    }

    pub fn tapWidth(c: *const Config) u32 {
        return c.tap_count * c.hidden;
    }

    pub fn convGroups(c: *const Config) u32 {
        return c.hidden / c.group;
    }

    pub fn dynWidth(c: *const Config) u32 {
        return 2 * c.conv * c.convGroups();
    }

    pub fn depth(c: *const Config) u32 {
        return c.block - 1;
    }

    pub fn span(c: *const Config, layer: usize, max_ctx: u32) u32 {
        const cap = if (max_ctx > 0) @min(max_ctx, global_window) else global_window;
        return if (c.full[layer]) @max(cap, c.window) else c.window;
    }

    pub fn ring(c: *const Config, layer: usize, max_ctx: u32) u32 {
        return std.mem.alignForward(u32, c.span(layer, max_ctx) + c.block, 128);
    }

    pub fn maxSpan(c: *const Config, max_ctx: u32) u32 {
        var m: u32 = c.window;
        for (0..c.layers) |i| m = @max(m, c.span(i, max_ctx));
        return m;
    }

    pub fn maxKeyBlocks(c: *const Config, max_ctx: u32) u32 {
        return (c.maxSpan(max_ctx) + c.block + key_block - 1) / key_block + 1;
    }
};

pub const Error = error{
    NotGlmLoopDFlash2,
    UnsupportedGlmLoopDFlash2,
} || std.mem.Allocator.Error;

fn readU32(o: std.json.ObjectMap, k: []const u8) Error!u32 {
    const v = o.get(k) orelse return error.NotGlmLoopDFlash2;
    if (v != .integer or v.integer < 0) return error.NotGlmLoopDFlash2;
    return std.math.cast(u32, v.integer) orelse error.UnsupportedGlmLoopDFlash2;
}

fn readOptU32(o: std.json.ObjectMap, k: []const u8) Error!?u32 {
    const v = o.get(k) orelse return null;
    if (v == .null) return null;
    if (v != .integer or v.integer < 0) return error.NotGlmLoopDFlash2;
    return std.math.cast(u32, v.integer) orelse error.UnsupportedGlmLoopDFlash2;
}

fn readF64(o: std.json.ObjectMap, k: []const u8) Error!f64 {
    const v = o.get(k) orelse return error.NotGlmLoopDFlash2;
    const val: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return error.NotGlmLoopDFlash2,
    };
    if (!std.math.isFinite(val)) return error.UnsupportedGlmLoopDFlash2;
    return val;
}

fn expectOptBool(o: std.json.ObjectMap, k: []const u8, want: bool) Error!void {
    if (o.get(k)) |v| {
        if (v != .bool or v.bool != want) return error.UnsupportedGlmLoopDFlash2;
    }
}

fn expectOptStr(o: std.json.ObjectMap, k: []const u8, want: []const u8) Error!void {
    if (o.get(k)) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, want)) return error.UnsupportedGlmLoopDFlash2;
    }
}

fn readTheta(layer_obj: std.json.ObjectMap) Error!f64 {
    if (layer_obj.get("rope_parameters")) |rp| {
        if (rp != .object) return error.NotGlmLoopDFlash2;
        if (rp.object.get("rope_type")) |rt| {
            if (rt != .string or !std.mem.eql(u8, rt.string, "default")) return error.UnsupportedGlmLoopDFlash2;
        }
        return readF64(rp.object, "rope_theta") catch try readF64(layer_obj, "rope_theta");
    }
    return readF64(layer_obj, "rope_theta");
}

fn parseLayerTypes(layer_obj: std.json.ObjectMap, c: *Config) Error!void {
    c.full = @splat(false);
    const lt = layer_obj.get("layer_types") orelse return;
    if (lt != .array or lt.array.items.len != c.layers) return error.UnsupportedGlmLoopDFlash2;
    for (lt.array.items, 0..) |item, i| {
        if (item != .string) return error.UnsupportedGlmLoopDFlash2;
        if (std.mem.eql(u8, item.string, "full_attention")) {
            c.full[i] = true;
        } else if (!std.mem.eql(u8, item.string, "sliding_attention")) {
            return error.UnsupportedGlmLoopDFlash2;
        }
    }
}

fn validateGeometry(c: *const Config, target: *const gl_cfg.Config) Error!void {
    const eff = target.effectiveLayers();
    if (c.layers == 0 or c.layers > max_layers) return error.UnsupportedGlmLoopDFlash2;
    if (c.hidden != target.hidden or c.vocab != target.vocab) return error.UnsupportedGlmLoopDFlash2;
    if (c.hidden == 0 or (c.hidden % 16) != 0) return error.UnsupportedGlmLoopDFlash2;
    if (c.intermediate == 0 or (c.intermediate % 16) != 0) return error.UnsupportedGlmLoopDFlash2;
    if (c.head_dim != 64 and c.head_dim != 128) return error.UnsupportedGlmLoopDFlash2;
    if (c.heads == 0 or c.kv_heads == 0 or (c.heads % c.kv_heads) != 0) return error.UnsupportedGlmLoopDFlash2;
    if (c.heads / c.kv_heads > 16) return error.UnsupportedGlmLoopDFlash2;
    if (c.block < 2 or c.block > max_block) return error.UnsupportedGlmLoopDFlash2;
    if (c.mask >= c.vocab) return error.UnsupportedGlmLoopDFlash2;
    if (c.window < c.block or c.window > global_window) return error.UnsupportedGlmLoopDFlash2;
    if (c.rank == 0 or c.rank > max_rank or (c.rank % 32) != 0) return error.UnsupportedGlmLoopDFlash2;
    if (c.topk == 0 or c.topk > max_top_k or c.topk > c.vocab) return error.UnsupportedGlmLoopDFlash2;
    if (c.group == 0 or (c.hidden % c.group) != 0) return error.UnsupportedGlmLoopDFlash2;
    if (c.conv == 0 or c.conv > 4) return error.UnsupportedGlmLoopDFlash2;
    if (!std.math.isFinite(c.eps) or c.eps <= 0 or !std.math.isFinite(c.theta) or c.theta <= 0)
        return error.UnsupportedGlmLoopDFlash2;
    if (c.tap_count == 0 or c.tap_count > max_taps) return error.UnsupportedGlmLoopDFlash2;
    for (c.boundaries[0..c.tap_count], 0..) |b, i| {
        if (b > eff) return error.UnsupportedGlmLoopDFlash2;
        if (i > 0 and b <= c.boundaries[i - 1]) return error.UnsupportedGlmLoopDFlash2;
    }
    _ = std.math.mul(u32, c.heads, c.head_dim) catch return error.UnsupportedGlmLoopDFlash2;
    _ = std.math.mul(u32, c.kv_heads, c.head_dim) catch return error.UnsupportedGlmLoopDFlash2;
    _ = std.math.mul(u32, c.tap_count, c.hidden) catch return error.UnsupportedGlmLoopDFlash2;
    _ = std.math.mul(u32, 2 * c.conv, c.hidden / c.group) catch return error.UnsupportedGlmLoopDFlash2;
}

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8, target: *const gl_cfg.Config) Error!Config {
    var doc = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.NotGlmLoopDFlash2;
    defer doc.deinit();
    if (doc.value != .object) return error.NotGlmLoopDFlash2;
    const o = doc.value.object;

    const arch = o.get("architectures") orelse return error.NotGlmLoopDFlash2;
    if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.NotGlmLoopDFlash2;

    try expectOptStr(o, "dtype", "bfloat16");
    try expectOptBool(o, "tie_word_embeddings", false);

    const has_nested = o.get("transformer_layer_config") != null;
    if (has_nested) {
        try expectOptStr(o, "speculators_model_type", "dflash2");
        try expectOptBool(o, "sliding_window_non_causal", true);
        try expectOptBool(o, "sample_from_anchor", false);
        const tl_val = o.get("transformer_layer_config").?;
        if (tl_val != .object) return error.NotGlmLoopDFlash2;
        const tl = tl_val.object;
        try expectOptStr(tl, "model_type", "qwen3");
        try expectOptStr(tl, "hidden_act", "silu");
        try expectOptBool(tl, "attention_bias", false);
        try expectOptBool(tl, "tie_word_embeddings", false);
        if (tl.get("rope_scaling")) |rs| if (rs != .null) return error.UnsupportedGlmLoopDFlash2;
        if (try readOptU32(o, "target_hidden_size")) |ths| if (ths != target.hidden) return error.UnsupportedGlmLoopDFlash2;

        const vocab = try readU32(tl, "vocab_size");
        if (try readOptU32(o, "draft_vocab_size")) |dvs| if (dvs != vocab) return error.UnsupportedGlmLoopDFlash2;

        var c = Config{
            .schema = .speculators_nested,
            .layers = try readU32(tl, "num_hidden_layers"),
            .heads = try readU32(tl, "num_attention_heads"),
            .kv_heads = try readU32(tl, "num_key_value_heads"),
            .head_dim = try readU32(tl, "head_dim"),
            .hidden = try readU32(tl, "hidden_size"),
            .intermediate = try readU32(tl, "intermediate_size"),
            .vocab = vocab,
            .window = (try readOptU32(tl, "sliding_window")) orelse 2048,
            .block = try readU32(o, "block_size"),
            .mask = try readU32(o, "mask_token_id"),
            .rank = try readU32(o, "selector_rank"),
            .topk = try readU32(o, "selector_top_k"),
            .group = try readU32(o, "conv_group_size"),
            .conv = try readU32(o, "conv_kernel_size"),
            .theta = try readTheta(tl),
            .eps = @floatCast(try readF64(tl, "rms_norm_eps")),
        };
        const aux_v = o.get("aux_hidden_state_layer_ids") orelse return error.NotGlmLoopDFlash2;
        if (aux_v != .array or aux_v.array.items.len == 0 or aux_v.array.items.len > max_taps)
            return error.UnsupportedGlmLoopDFlash2;
        c.tap_count = @intCast(aux_v.array.items.len);
        c.boundaries = @splat(0);
        for (aux_v.array.items, 0..) |item, i| {
            if (item != .integer or item.integer < 0) return error.UnsupportedGlmLoopDFlash2;
            c.boundaries[i] = std.math.cast(u32, item.integer) orelse return error.UnsupportedGlmLoopDFlash2;
        }
        try parseLayerTypes(tl, &c);
        try validateGeometry(&c, target);
        return c;
    }

    const dc_val = o.get("dflash_config") orelse return error.NotGlmLoopDFlash2;
    if (dc_val != .object) return error.NotGlmLoopDFlash2;
    const dc = dc_val.object;
    try expectOptStr(o, "model_type", "qwen3");
    try expectOptStr(o, "hidden_act", "silu");
    try expectOptBool(o, "is_causal", false);
    try expectOptBool(o, "attention_bias", false);
    if (o.get("rope_scaling")) |rs| if (rs != .null) return error.UnsupportedGlmLoopDFlash2;
    try expectOptBool(dc, "use_aux_hidden_state", true);
    try expectOptStr(dc, "tap_addressing", "executed_slot_output");
    if (dc.get("gate_scale")) |_| {
        const gs = try readF64(dc, "gate_scale");
        if (gs != 1.0) return error.UnsupportedGlmLoopDFlash2;
    }
    if (dc.get("loop_layout")) |ll_val| {
        if (ll_val != .object) return error.UnsupportedGlmLoopDFlash2;
        const ll = ll_val.object;
        if ((try readU32(ll, "prelude")) != target.loop_prelude_layers or
            (try readU32(ll, "loop")) != target.loop_layers or
            (try readU32(ll, "passes")) != target.loop_cycles or
            (try readU32(ll, "coda")) != target.loop_coda_layers)
        {
            return error.UnsupportedGlmLoopDFlash2;
        }
    }

    var c = Config{
        .schema = .flat_dflash_config,
        .layers = try readU32(o, "num_hidden_layers"),
        .heads = try readU32(o, "num_attention_heads"),
        .kv_heads = try readU32(o, "num_key_value_heads"),
        .head_dim = try readU32(o, "head_dim"),
        .hidden = try readU32(o, "hidden_size"),
        .intermediate = try readU32(o, "intermediate_size"),
        .vocab = try readU32(o, "vocab_size"),
        .window = (try readOptU32(o, "sliding_window")) orelse 2048,
        .block = try readU32(dc, "block_size"),
        .mask = try readU32(dc, "mask_token_id"),
        .rank = try readU32(dc, "selector_rank"),
        .topk = try readU32(dc, "selector_top_k"),
        .group = try readU32(dc, "conv_group_size"),
        .conv = try readU32(dc, "conv_kernel_size"),
        .theta = try readTheta(o),
        .eps = @floatCast(try readF64(o, "rms_norm_eps")),
    };
    const taps_v = dc.get("target_layer_ids") orelse return error.NotGlmLoopDFlash2;
    if (taps_v != .array or taps_v.array.items.len == 0 or taps_v.array.items.len > max_taps)
        return error.UnsupportedGlmLoopDFlash2;
    c.tap_count = @intCast(taps_v.array.items.len);
    c.boundaries = @splat(0);
    const eff = target.effectiveLayers();
    for (taps_v.array.items, 0..) |item, i| {
        if (item != .integer or item.integer < 0) return error.UnsupportedGlmLoopDFlash2;
        const slot = std.math.cast(u32, item.integer) orelse return error.UnsupportedGlmLoopDFlash2;
        if (slot >= eff) return error.UnsupportedGlmLoopDFlash2;
        c.boundaries[i] = slot + 1;
    }
    try parseLayerTypes(o, &c);
    try validateGeometry(&c, target);
    return c;
}

pub fn loadFromDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: *const gl_cfg.Config) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20));
    defer gpa.free(bytes);
    return parse(gpa, bytes, target);
}

test "glm_loop dflash2_config: parses Speculators nested schema and flat dflash_config schema" {
    const t = std.testing;
    const target = gl_cfg.Config{};

    const primary =
        \\{"architectures":["DFlash2DraftModel"],"speculators_model_type":"dflash2","dtype":"bfloat16",
        \\"aux_hidden_state_layer_ids":[82,88,94,100,106],"block_size":8,"conv_group_size":16,
        \\"conv_kernel_size":2,"draft_vocab_size":154880,"mask_token_id":154856,"sample_from_anchor":false,
        \\"selector_rank":256,"selector_top_k":16,"sliding_window_non_causal":true,"tie_word_embeddings":false,
        \\"transformer_layer_config":{"model_type":"qwen3","attention_bias":false,"head_dim":64,
        \\"hidden_act":"silu","hidden_size":6144,"intermediate_size":12288,"num_attention_heads":96,
        \\"num_hidden_layers":5,"num_key_value_heads":12,"rms_norm_eps":1e-5,"sliding_window":2048,
        \\"vocab_size":154880,"rope_parameters":{"rope_theta":8000000.0,"rope_type":"default"},
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"]}}
    ;
    const c1 = try parse(t.allocator, primary, &target);
    try t.expectEqual(Schema.speculators_nested, c1.schema);
    try t.expectEqual(@as(u32, 5), c1.layers);
    try t.expectEqual(@as(u32, 96), c1.heads);
    try t.expectEqual(@as(u32, 12), c1.kv_heads);
    try t.expectEqual(@as(u32, 64), c1.head_dim);
    try t.expectEqual(@as(u32, 8), c1.block);
    try t.expectEqual(@as(u32, 1536), c1.dynWidth());
    try t.expectEqual(@as(u32, 30720), c1.tapWidth());
    try t.expectEqualSlices(u32, &.{ 82, 88, 94, 100, 106 }, c1.boundarySlice());
    try t.expectEqual(@as(?u32, 0), c1.boundaryIndex(82));
    try t.expectEqual(@as(?u32, 4), c1.boundaryIndex(106));
    try t.expectEqual(@as(?u32, null), c1.boundaryIndex(81));

    const secondary =
        \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu",
        \\"attention_bias":false,"is_causal":false,"tie_word_embeddings":false,"head_dim":64,
        \\"hidden_size":6144,"intermediate_size":12288,"num_attention_heads":64,"num_hidden_layers":6,
        \\"num_key_value_heads":64,"rms_norm_eps":1e-5,"sliding_window":2048,"vocab_size":154880,
        \\"rope_parameters":{"rope_theta":8000000,"rope_type":"default"},
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention","full_attention"],
        \\"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"mask_token_id":154856,
        \\"selector_rank":256,"selector_top_k":16,"target_layer_ids":[5,19,61,75,89,103],
        \\"tap_addressing":"executed_slot_output","gate_scale":1.0,
        \\"loop_layout":{"prelude":26,"loop":28,"passes":2,"coda":24}}}
    ;
    const c2 = try parse(t.allocator, secondary, &target);
    try t.expectEqual(Schema.flat_dflash_config, c2.schema);
    try t.expectEqual(@as(u32, 6), c2.layers);
    try t.expectEqual(@as(u32, 64), c2.heads);
    try t.expectEqual(@as(u32, 64), c2.kv_heads);
    try t.expectEqual(@as(u32, 36864), c2.tapWidth());
    try t.expectEqualSlices(u32, &.{ 6, 20, 62, 76, 90, 104 }, c2.boundarySlice());
    try t.expect(!c2.full[3] and c2.full[4] and c2.full[5]);

    // Refusal tests: causal, out-of-range boundary, non-increasing taps, mismatched hidden.
    const bad_causal = try std.mem.replaceOwned(u8, t.allocator, primary, "\"sliding_window_non_causal\":true", "\"sliding_window_non_causal\":false");
    defer t.allocator.free(bad_causal);
    try t.expectError(error.UnsupportedGlmLoopDFlash2, parse(t.allocator, bad_causal, &target));

    const bad_bound = try std.mem.replaceOwned(u8, t.allocator, primary, "100,106]", "100,107]");
    defer t.allocator.free(bad_bound);
    try t.expectError(error.UnsupportedGlmLoopDFlash2, parse(t.allocator, bad_bound, &target));

    const bad_order = try std.mem.replaceOwned(u8, t.allocator, primary, "[82,88,94,100,106]", "[88,82,94,100,106]");
    defer t.allocator.free(bad_order);
    try t.expectError(error.UnsupportedGlmLoopDFlash2, parse(t.allocator, bad_order, &target));

    var wrong_target = target;
    wrong_target.hidden = 4096;
    try t.expectError(error.UnsupportedGlmLoopDFlash2, parse(t.allocator, primary, &wrong_target));
}

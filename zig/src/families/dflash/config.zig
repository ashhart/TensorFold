//! DFlash2 is a separate GQA contract (five layers over the 27B's taps, six over Ornith's eight), not the target's.
const std = @import("std");
const fields = @import("config_fields");
const cf = fields.Family(error.BadDraftConfig);
pub const repository = "z-lab/Qwen3.8-27B-DFlash2";
pub const max_taps = 8;
/// The 27B drafter's taps (five); `tap_count` says how many of a config's `taps` are in use.
pub const tap_ids = [max_taps]u32{ 5, 19, 33, 47, 61, 0, 0, 0 };
/// incoai/Ornith-1.5-122B-DFlash2: six layers over Ornith-1.5-122B's 48, a block of 16.
pub const flint_tap_ids = [max_taps]u32{ 5, 15, 26, 36, 46, 0, 0, 0 };
pub const ornith_tap_ids = [max_taps]u32{ 1, 7, 14, 20, 26, 32, 39, 45 };
/// incoai/Qwen3.8-Flash-Next-DFlash2: five layers over Flash Next's 48, averaged over four streams.
pub const flashnext_tap_ids = [max_taps]u32{ 5, 15, 25, 35, 45, 0, 0, 0 };
/// Dyluhn/Agnes-3.1-Pro-DFlash2: the Flash Next drafter retuned over Agnes's 56 layers.
pub const agnes_tap_ids = [max_taps]u32{ 5, 15, 33, 43, 53, 0, 0, 0 };
/// Nanbeige/Nanbeige4.3-3B-Dflash2: five full-attention layers over 44 logical steps (22 layers, two passes).
pub const nanbeige_tap_ids = [max_taps]u32{ 1, 10, 22, 32, 40, 0, 0, 0 };
/// The Kimi K3.1 drafter's five layer outputs over the target's 93 (families/kimi_k3/taps.zig `dflash2`).
pub const kimi_k31_tap_ids = [max_taps]u32{ 19, 37, 66, 78, 90, 0, 0, 0 };
/// Its config.json as published at revision 0cf2149218bd.
pub const nanbeige_fixture = @embedFile("nanbeige_fixture.json");
/// DFlash2 (conv kernels and a candidate selector) or z-lab's DFlash v1 (a plain qwen3 body, taps fused by fc).
pub const Variant = enum { dflash2, v1 };
pub const Config = struct {
    variant: Variant = .dflash2,
    causal: bool = false,
    hidden: u32 = 5120,
    intermediate: u32 = 17408,
    layers: u32 = 5,
    vocab: u32 = 248320,
    heads: u32 = 32,
    kv_heads: u32 = 8,
    head_dim: u32 = 128,
    target_layers: u32 = 64,
    block: u32 = 8,
    mask: u32 = 248070,
    window: u32 = 2048,
    group: u32 = 16,
    conv: u32 = 2,
    rank: u32 = 256,
    topk: u32 = 16,
    eps: f32 = 1e-6,
    theta: f64 = 10000000,
    taps: [max_taps]u32 = tap_ids,
    tap_count: u32 = 5,
    /// v1: the layers whose layer_types entry is full_attention (DFlash2 layers are all sliding).
    full: [8]bool = @splat(false),
    /// v1: the positions a stream's drafter context keeps (its full layers see all of them; 0: the window).
    history: u32 = 0,
    /// Positions kept: the ring's rows and the full layers' context; sliding layers see the last `window` - 1.
    pub fn span(c: Config) u32 {
        return if ((c.variant == .v1 or c.allFull()) and c.history > c.window) c.history else c.window;
    }
    /// A DFlash2 draft whose every layer is full attention: its span is the served context (`history`).
    pub fn allFull(c: Config) bool {
        return c.variant == .dflash2 and c.layers > 0 and c.layers <= c.full.len and std.mem.allEqual(bool, c.full[0..c.layers], true);
    }
    /// Rows layer `i` attends behind its block: its own window, or the whole span for a full layer.
    pub fn layerWindow(c: Config, i: usize) u32 {
        return if (c.full[i]) c.span() else c.window;
    }
    /// A ring row: v1 keeps fused, normed taps (fc and hidden_norm ran in the taps pass); DFlash2 keeps raw taps.
    pub fn ringWidth(c: Config) u32 {
        return if (c.variant == .v1) c.hidden else c.tapWidth();
    }
    pub fn qWidth(c: Config) u32 {
        return c.heads * c.head_dim;
    }
    pub fn kvWidth(c: Config) u32 {
        return c.kv_heads * c.head_dim;
    }
    pub fn tapWidth(c: Config) u32 {
        return c.hidden * c.tap_count;
    }
    pub fn tapIds(c: *const Config) []const u32 {
        return c.taps[0..c.tap_count];
    }
    pub fn dynamicWidth(c: Config) u32 {
        return 4 * (c.hidden / c.group);
    }
    pub fn depth(c: Config) u32 {
        return c.block - 1;
    }
    /// DFlash2: 15 a layer and six globals; v1: 11 a layer beside fc, hidden_norm and norm.
    pub fn tensorCount(c: Config) usize {
        return if (c.variant == .v1) 11 * @as(usize, c.layers) + 3 else 15 * @as(usize, c.layers) + 6;
    }
    /// DFlash2: seven linears and two conv projections a layer, fc and the selector's projection; v1: seven and fc.
    pub fn linearCount(c: Config) usize {
        return if (c.variant == .v1) 7 * @as(usize, c.layers) + 1 else 9 * @as(usize, c.layers) + 2;
    }
    pub fn check(c: Config) !void {
        if (c.variant == .v1) return c.checkV1();
        const dimensions = [_]u32{ c.hidden, c.intermediate, c.layers, c.vocab, c.heads, c.kv_heads, c.head_dim, c.target_layers, c.group, c.rank, c.topk };
        for (dimensions) |n| if (n == 0) return error.BadDraftConfig;
        if (c.hidden % 64 != 0 or c.intermediate % 64 != 0 or c.hidden % c.group != 0 or c.heads % c.kv_heads != 0 or c.head_dim % 2 != 0 or (c.block != 8 and c.block != 16) or c.conv != 2 or c.layers > 8 or c.mask >= c.vocab or c.topk > c.vocab or c.window < c.block) return error.BadDraftConfig;
        if (!std.math.isFinite(c.eps) or c.eps <= 0 or !std.math.isFinite(c.theta) or c.theta <= 0) return error.BadDraftConfig;
        if (c.tap_count == 0 or c.tap_count > max_taps) return error.BadDraftConfig;
        if (c.target_layers == 64 and !std.mem.eql(u32, c.tapIds(), tap_ids[0..5])) return error.UnsupportedDraftTaps;
        for (c.tapIds(), 0..) |tap, i| for (c.taps[0..i]) |previous| if (tap == previous) return error.UnsupportedDraftTaps;
        for (c.tapIds()) |i| if (i >= c.target_layers) return error.BadDraftConfig;
        const q = try std.math.mul(u32, c.heads, c.head_dim);
        _ = try std.math.mul(u32, c.kv_heads, c.head_dim);
        _ = try std.math.mul(u32, c.hidden, c.tap_count);
        _ = try std.math.mul(u32, c.hidden / c.group, 4);
        if (q % 64 != 0) return error.BadDraftConfig;
    }
    /// The drafters name in the serving and startup lines: DFlash for z-labs v1 layout, DFlash2 for its successor.
    pub fn kind(c: Config) []const u8 {
        return if (c.variant == .v1) "DFlash" else "DFlash2";
    }
    /// A draft reads one target's taps and vocabulary: its width, vocabulary and tapped depth.
    pub fn bind(c: Config, hidden: usize, vocab: usize, layers: usize) !void {
        if (hidden != c.hidden or vocab != c.vocab or layers != c.target_layers) return error.DraftForAnotherTarget;
    }
    /// v1 has no conv kernels and no selector (group, conv and rank zero); its lattice keeps the head's top-k.
    fn checkV1(c: Config) !void {
        const dimensions = [_]u32{ c.hidden, c.intermediate, c.layers, c.vocab, c.heads, c.kv_heads, c.head_dim, c.target_layers, c.topk, c.tap_count };
        for (dimensions) |n| if (n == 0) return error.BadDraftConfig;
        if (c.group != 0 or c.conv != 0 or c.rank != 0) return error.BadDraftConfig;
        if (c.hidden % 64 != 0 or c.intermediate % 64 != 0 or c.heads % c.kv_heads != 0 or c.head_dim % 2 != 0 or c.block < 2 or c.block > 16 or c.layers > 8 or c.tap_count > max_taps or c.mask >= c.vocab or c.topk > 16 or c.topk > c.vocab or c.window < c.block) return error.BadDraftConfig;
        if (!std.math.isFinite(c.eps) or c.eps <= 0 or !std.math.isFinite(c.theta) or c.theta <= 0) return error.BadDraftConfig;
        for (c.taps[0..c.tap_count]) |i| if (i >= c.target_layers) return error.BadDraftConfig;
        for (c.taps[0..c.tap_count], 0..) |tap, i| for (c.taps[0..i]) |previous| if (tap == previous) return error.UnsupportedDraftTaps;
        for (c.taps[c.tap_count..]) |unused| if (unused != 0) return error.BadDraftConfig;
        for (c.full[c.layers..]) |unused| if (unused) return error.BadDraftConfig;
        const q = try std.math.mul(u32, c.heads, c.head_dim);
        _ = try std.math.mul(u32, c.kv_heads, c.head_dim);
        _ = try std.math.mul(u32, c.hidden, c.tap_count);
        if (q % 64 != 0) return error.BadDraftConfig;
    }
    /// Published Qwen, Ornith, Flint, Flash Next and Nanbeige shapes admitted by draft runtimes.
    pub fn requireStock(c: Config) !void {
        try c.check();
        if (c.causal) return error.NotStockDFlash2;
        const stock = c.hidden == 5120 and c.intermediate == 17408 and c.layers == 5 and c.heads == 32 and c.kv_heads == 8 and c.target_layers == 64 and c.mask == 248070 and c.block == 8 and c.tap_count == 5;
        const ornith = c.hidden == 3072 and c.intermediate == 9216 and c.layers == 6 and c.heads == 32 and c.kv_heads == 8 and c.target_layers == 48 and c.mask == 248077 and c.block == 16 and c.tap_count == 8 and std.mem.eql(u32, c.tapIds(), ornith_tap_ids[0..8]);
        const flint = c.hidden == 2048 and c.intermediate == 6144 and c.layers == 5 and c.heads == 32 and c.kv_heads == 8 and c.target_layers == 49 and c.vocab == 150144 and c.mask == 150019 and c.block == 8 and c.tap_count == 5 and c.theta == 10000 and std.mem.eql(u32, c.tapIds(), flint_tap_ids[0..5]);
        const sliding = c.head_dim == 128 and c.window == 2048 and c.group == 16 and c.conv == 2 and c.rank == 256 and c.topk == 16 and c.eps == 1e-6;
        if (flint and sliding) return;
        if (c.allFull() or std.mem.indexOfScalar(bool, &c.full, true) != null) return c.requireNanbeige();
        const flashnext = c.hidden == 2560 and c.intermediate == 7680 and c.layers == 5 and c.heads == 32 and c.kv_heads == 8 and c.vocab == 248320 and c.mask == 248077 and c.block == 8 and c.theta == 10000 and if (flashnextTaps(c.target_layers)) |taps| std.mem.eql(u32, c.tapIds(), taps) else false;
        if (flashnext and sliding) return;
        if (c.vocab != 248320 or c.head_dim != 128 or c.window != 2048 or c.group != 16 or c.conv != 2 or c.rank != 256 or c.topk != 16 or c.eps != 1e-6 or c.theta != 10000000 or !(stock or ornith)) return error.NotStockDFlash2;
    }
    /// The one published full-attention shape: Nanbeige4.3-3B's draft, every field pinned.
    fn requireNanbeige(c: Config) !void {
        const pinned: Config = .{ .hidden = 3072, .intermediate = 10752, .layers = 5, .vocab = 166144, .heads = 48, .kv_heads = 8, .target_layers = 44, .mask = 166143, .window = 8, .eps = 1e-5, .theta = 120000000, .taps = nanbeige_tap_ids, .full = .{ true, true, true, true, true, false, false, false }, .history = c.history };
        if (!std.meta.eql(c, pinned)) return error.NotStockDFlash2;
    }
};
/// The five layers a Flash Next drafter reads, by its target's layer count; null for a target no drafter was made for.
pub fn flashnextTaps(target_layers: usize) ?[]const u32 {
    return switch (target_layers) {
        48 => flashnext_tap_ids[0..5],
        56 => agnes_tap_ids[0..5],
        else => null,
    };
}
const object = cf.object;
fn integer(o: std.json.ObjectMap, name: []const u8) !u32 {
    return cf.int(u32, o, name, .{});
}
fn number(o: std.json.ObjectMap, name: []const u8) !f64 {
    const value = try cf.floatField(o, name);
    return if (std.math.isFinite(value)) value else error.BadDraftConfig;
}
fn text(o: std.json.ObjectMap, name: []const u8, wanted: []const u8) !void {
    if (!std.mem.eql(u8, try cf.string(o, name), wanted)) return error.BadDraftConfig;
}
/// The admitted parent a drafter's config is read against: its layer count is the one the config must name.
pub const Target = struct { layers: u32, required_block: ?u32 = null };
/// Match a declared layer count to the target. The causal profile also treats null as unspecified.
fn targetLayers(o: std.json.ObjectMap, target: ?Target, nullable: bool) !u32 {
    const declared = o.get("num_target_layers");
    if (declared == null or (nullable and declared.? == .null)) {
        const t = target orelse return error.DraftTargetLayersMissing;
        return t.layers;
    }
    const n = try integer(o, "num_target_layers");
    if (target) |t| if (t.layers != n) return error.DraftForAnotherTarget;
    return n;
}
/// A drafter's config read alone: every field its own, `num_target_layers` included.
pub fn parse(gpa: std.mem.Allocator, raw: []const u8) !Config {
    return parseWith(gpa, raw, null);
}
/// A drafter's config read against its admitted parent (`target`); every other check is the context-free parse's.
pub fn parseWith(gpa: std.mem.Allocator, raw: []const u8, target: ?Target) !Config {
    return parseProfile(gpa, raw, target, false);
}

/// Read the published causal Qwen4 profile without admitting it to the stock execution paths.
pub fn parseQwen4(gpa: std.mem.Allocator, raw: []const u8, target: Target) !Config {
    return parseProfile(gpa, raw, target, true);
}

fn parseProfile(gpa: std.mem.Allocator, raw: []const u8, target: ?Target, causal: bool) !Config {
    const p = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer p.deinit();
    const o = try object(p.value);
    const d = try object(o.get("dflash_config") orelse return error.BadDraftConfig);
    if (causal) if (target.?.required_block) |block| {
        if (try integer(d, "block_size") != block or try integer(o, "block_size") != block)
            return error.DraftBlockMismatch;
    };
    const architectures = o.get("architectures") orelse return error.BadDraftConfig;
    if (!causal and architectures == .array and architectures.array.items.len == 1 and architectures.array.items[0] == .string and std.mem.eql(u8, architectures.array.items[0].string, "DFlashDraftModel")) return parseV1(o, d, target);
    if (architectures != .array or architectures.array.items.len != 1 or architectures.array.items[0] != .string or !std.mem.eql(u8, architectures.array.items[0].string, "DFlash2DraftModel")) return error.BadDraftConfig;
    if (!causal and fullLayers(o)) return parseFull(o, d, target);
    try text(o, "model_type", "qwen3");
    try text(o, "dtype", "bfloat16");
    try text(o, "hidden_act", "silu");
    for ([_][]const u8{ "attention_bias", "tie_word_embeddings" }) |key| {
        const v = o.get(key) orelse return error.BadDraftConfig;
        if (v != .bool or v.bool) return error.BadDraftConfig;
    }
    const mask = o.get("is_causal") orelse return error.BadDraftConfig;
    if (mask != .bool or mask.bool != causal) return error.BadDraftConfig;
    const sliding = o.get("use_sliding_window") orelse return error.BadDraftConfig;
    if (sliding != .bool or !sliding.bool or try number(o, "attention_dropout") != 0) return error.BadDraftConfig;
    const rope = try object(o.get("rope_parameters") orelse return error.BadDraftConfig);
    try text(rope, "rope_type", "default");
    if (!causal) if (o.get("rope_scaling")) |v| {
        if (v != .null) return error.BadDraftConfig;
    };
    var c = Config{ .causal = causal, .hidden = try integer(o, "hidden_size"), .intermediate = try integer(o, "intermediate_size"), .layers = try integer(o, "num_hidden_layers"), .vocab = try integer(o, "vocab_size"), .heads = try integer(o, "num_attention_heads"), .kv_heads = try integer(o, "num_key_value_heads"), .head_dim = try integer(o, "head_dim"), .target_layers = try targetLayers(o, target, causal), .block = try integer(d, "block_size"), .mask = try integer(d, "mask_token_id"), .window = try integer(o, "sliding_window"), .group = try integer(d, "conv_group_size"), .conv = try integer(d, "conv_kernel_size"), .rank = try integer(d, "selector_rank"), .topk = try integer(d, "selector_top_k"), .eps = @floatCast(try number(o, "rms_norm_eps")), .theta = try number(rope, "rope_theta") };
    const taps = d.get("target_layer_ids") orelse return error.BadDraftConfig;
    if (taps != .array or taps.array.items.len == 0 or taps.array.items.len > max_taps) return error.BadDraftConfig;
    c.tap_count = @intCast(taps.array.items.len);
    c.taps = @splat(0);
    for (taps.array.items, 0..) |v, i| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.BadDraftConfig;
        c.taps[i] = @intCast(v.integer);
    }
    const types = o.get("layer_types") orelse return error.BadDraftConfig;
    if (types != .array or types.array.items.len != c.layers) return error.BadDraftConfig;
    for (types.array.items) |v| if (v != .string or !std.mem.eql(u8, v.string, "sliding_attention")) return error.BadDraftConfig;
    if (causal) try checkQwen4(c, o, d, rope) else try c.requireStock();
    return c;
}

/// Whether every entry of `layer_types` names full attention (a draft with no sliding window).
fn fullLayers(o: std.json.ObjectMap) bool {
    const types = o.get("layer_types") orelse return false;
    if (types != .array or types.array.items.len == 0) return false;
    for (types.array.items) |v| if (v != .string or !std.mem.eql(u8, v.string, "full_attention")) return false;
    return true;
}

/// A full-attention DFlash2 (Nanbeige's): no window and no `is_causal` key; its span is the served context.
fn parseFull(o: std.json.ObjectMap, d: std.json.ObjectMap, target: ?Target) !Config {
    try text(o, "model_type", "qwen3");
    try text(o, "dtype", "bfloat16");
    try text(o, "hidden_act", "silu");
    try text(d, "attention_mode", "gqa");
    for ([_][]const u8{ "attention_bias", "tie_word_embeddings", "use_sliding_window" }) |key| {
        const v = o.get(key) orelse return error.BadDraftConfig;
        if (v != .bool or v.bool) return error.BadDraftConfig;
    }
    // the draft attends to its whole block both ways; a config that says otherwise is not this reading
    if (o.get("is_causal")) |v| if (v != .bool or v.bool) return error.BadDraftConfig;
    if ((o.get("sliding_window") orelse return error.BadDraftConfig) != .null) return error.BadDraftConfig;
    if (try number(o, "attention_dropout") != 0) return error.BadDraftConfig;
    const rope = try object(o.get("rope_parameters") orelse return error.BadDraftConfig);
    try text(rope, "rope_type", "default");
    if (o.get("rope_scaling")) |v| if (v != .null) return error.BadDraftConfig;
    const block = try integer(o, "block_size");
    if (d.get("block_size") != null and try integer(d, "block_size") != block) return error.BadDraftConfig;
    var c = Config{ .hidden = try integer(o, "hidden_size"), .intermediate = try integer(o, "intermediate_size"), .layers = try integer(o, "num_hidden_layers"), .vocab = try integer(o, "vocab_size"), .heads = try integer(o, "num_attention_heads"), .kv_heads = try integer(o, "num_key_value_heads"), .head_dim = try integer(o, "head_dim"), .target_layers = try targetLayers(o, target, false), .block = block, .mask = try integer(d, "mask_token_id"), .window = block, .group = try integer(d, "conv_group_size"), .conv = try integer(d, "conv_kernel_size"), .rank = try integer(d, "selector_rank"), .topk = try integer(d, "selector_top_k"), .eps = @floatCast(try number(o, "rms_norm_eps")), .theta = try number(rope, "rope_theta"), .taps = @splat(0) };
    if (try integer(o, "draft_vocab_size") != c.vocab or c.layers == 0 or c.layers > c.full.len) return error.BadDraftConfig;
    if (o.get("layer_types").?.array.items.len != c.layers) return error.DraftLayerTypes; // one per layer
    const taps = d.get("target_layer_ids") orelse return error.BadDraftConfig;
    if (taps != .array or taps.array.items.len == 0 or taps.array.items.len > max_taps) return error.BadDraftConfig;
    c.tap_count = @intCast(taps.array.items.len);
    for (taps.array.items, 0..) |v, i| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.BadDraftConfig;
        c.taps[i] = @intCast(v.integer);
    }
    for (c.full[0..c.layers]) |*f| f.* = true;
    try c.requireStock();
    return c;
}

fn checkQwen4(c: Config, o: std.json.ObjectMap, d: std.json.ObjectMap, rope: std.json.ObjectMap) !void {
    try c.check();
    const expected: Config = .{
        .causal = true,
        .hidden = 2048,
        .intermediate = 6144,
        .heads = 16,
        .kv_heads = 2,
        .target_layers = 40,
        .mask = 248077,
        .taps = .{ 19, 23, 27, 31, 35, 0, 0, 0 },
    };
    if (!std.meta.eql(c, expected)) return error.UnsupportedQwen4Draft;
    if (try targetLayers(d, .{ .layers = c.target_layers }, true) != c.target_layers or try integer(o, "block_size") != c.block or
        try integer(o, "draft_vocab_size") != c.vocab or try integer(o, "max_window_layers") != c.layers)
        return error.BadDraftConfig;
    try text(d, "attention_mode", "gqa");
    for ([_][]const u8{ "has_embed_tokens", "use_gemma_norm", "attention_sink_bias" }) |key| {
        const v = o.get(key) orelse return error.BadDraftConfig;
        if (v != .bool or v.bool) return error.BadDraftConfig;
    }
    const sink = d.get("attention_sink_bias") orelse return error.BadDraftConfig;
    if (sink != .bool or sink.bool or try number(d, "output_multiplier") != 1) return error.BadDraftConfig;
    for ([_][]const u8{ "projector_type", "attention_value_scale", "final_logit_softcapping" }) |key| {
        if ((d.get(key) orelse return error.BadDraftConfig) != .null) return error.BadDraftConfig;
    }
    for ([_][]const u8{ "is_neox_style", "rope_is_neox_style" }) |key| {
        const v = o.get(key) orelse return error.BadDraftConfig;
        if (v != .bool or !v.bool) return error.BadDraftConfig;
    }
    if (try number(o, "rope_theta") != c.theta or try number(o, "partial_rotary_factor") != 1) return error.BadDraftConfig;
    const scaling = try object(o.get("rope_scaling") orelse return error.BadDraftConfig);
    for ([_]std.json.ObjectMap{ rope, scaling }) |alias| {
        try text(alias, "rope_type", "default");
        const fo = alias.get("use_fope") orelse return error.BadDraftConfig;
        if (fo != .bool or fo.bool or try number(alias, "rope_theta") != c.theta or
            try number(alias, "partial_rotary_factor") != 1) return error.BadDraftConfig;
    }
}
/// z-lab's DFlash v1 layout (DFlashDraftModel): its taps, block, mask and layer kinds from the config.
fn parseV1(o: std.json.ObjectMap, d: std.json.ObjectMap, target: ?Target) !Config {
    try text(o, "model_type", "qwen3");
    try text(o, "dtype", "bfloat16");
    try text(o, "hidden_act", "silu");
    for ([_][]const u8{ "attention_bias", "tie_word_embeddings" }) |key| {
        const v = o.get(key) orelse return error.BadDraftConfig;
        if (v != .bool or v.bool) return error.BadDraftConfig;
    }
    // the draft attends to its whole block both ways; a config that says otherwise is not this reading
    if (o.get("is_causal")) |v| if (v != .bool or v.bool) return error.BadDraftConfig;
    for ([_][]const u8{ "conv_group_size", "conv_kernel_size", "selector_rank", "selector_top_k" }) |key| if (d.get(key) != null) return error.BadDraftConfig;
    const sliding = o.get("use_sliding_window") orelse return error.BadDraftConfig;
    if (sliding != .bool or !sliding.bool or try number(o, "attention_dropout") != 0) return error.BadDraftConfig;
    const rope = try object(o.get("rope_parameters") orelse return error.BadDraftConfig);
    try text(rope, "rope_type", "default");
    if (o.get("rope_scaling")) |v| if (v != .null) return error.BadDraftConfig;
    var c = Config{ .variant = .v1, .hidden = try integer(o, "hidden_size"), .intermediate = try integer(o, "intermediate_size"), .layers = try integer(o, "num_hidden_layers"), .vocab = try integer(o, "vocab_size"), .heads = try integer(o, "num_attention_heads"), .kv_heads = try integer(o, "num_key_value_heads"), .head_dim = try integer(o, "head_dim"), .target_layers = try targetLayers(o, target, false), .block = try integer(d, "block_size"), .mask = try integer(d, "mask_token_id"), .window = try integer(o, "sliding_window"), .group = 0, .conv = 0, .rank = 0, .topk = 16, .eps = @floatCast(try number(o, "rms_norm_eps")), .theta = try number(rope, "rope_theta"), .taps = @splat(0), .tap_count = 0 };
    const taps = d.get("target_layer_ids") orelse return error.BadDraftConfig;
    if (taps != .array or taps.array.items.len == 0 or taps.array.items.len > max_taps) return error.BadDraftConfig;
    for (taps.array.items, 0..) |v, i| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.BadDraftConfig;
        c.taps[i] = @intCast(v.integer);
    }
    c.tap_count = @intCast(taps.array.items.len);
    if (c.layers == 0 or c.layers > 8) return error.BadDraftConfig;
    const types = o.get("layer_types") orelse return error.BadDraftConfig;
    if (types != .array or types.array.items.len != c.layers) return error.BadDraftConfig;
    for (types.array.items, 0..) |v, i| {
        if (v != .string) return error.BadDraftConfig;
        if (std.mem.eql(u8, v.string, "full_attention")) c.full[i] = true else if (!std.mem.eql(u8, v.string, "sliding_attention")) return error.BadDraftConfig;
    }
    try c.check();
    return c;
}

test "stock contracts count81native tensors47eligiblelinears and seven mask predictions" {
    const c = Config{};
    try c.requireStock();
    try std.testing.expectEqual(@as(usize, 81), c.tensorCount());
    try std.testing.expectEqual(@as(usize, 47), c.linearCount());
    try std.testing.expectEqual(@as(u32, 7), c.depth());
}
test "both drafters keep main's epsilon and rope theta: either changed refuses the 27B's and Ornith's" {
    const ornith = Config{ .hidden = 3072, .intermediate = 9216, .layers = 6, .target_layers = 48, .mask = 248077, .block = 16, .taps = ornith_tap_ids, .tap_count = 8 };
    try ornith.requireStock();
    for ([_]Config{ .{}, ornith }) |base| {
        var c = base;
        c.eps = 1e-5;
        try std.testing.expectError(error.NotStockDFlash2, c.requireStock());
        c = base;
        c.theta = 1000000;
        try std.testing.expectError(error.NotStockDFlash2, c.requireStock());
    }
}
test "tap convention is fixed after decoder blocks and cannot be shifted" {
    var c = Config{};
    c.taps[0] = 4;
    try std.testing.expectError(error.UnsupportedDraftTaps, c.check());
}
test "block slots and finite dimensions are admitted before operators" {
    var c = Config{};
    c.block = 12;
    try std.testing.expectError(error.BadDraftConfig, c.check());
    c = .{};
    c.hidden = 0;
    try std.testing.expectError(error.BadDraftConfig, c.check());
    c = .{};
    c.eps = std.math.nan(f32);
    try std.testing.expectError(error.BadDraftConfig, c.check());
}

pub const fixture =
    \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu",
    \\"hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":5,"vocab_size":248320,
    \\"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"num_target_layers":64,
    \\"is_causal":false,"attention_bias":false,"tie_word_embeddings":false,"attention_dropout":0.0,
    \\"use_sliding_window":true,"sliding_window":2048,"rms_norm_eps":0.000001,
    \\"rope_parameters":{"rope_type":"default","rope_theta":10000000},
    \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
    \\"dflash_config":{"block_size":8,"mask_token_id":248070,"conv_group_size":16,"conv_kernel_size":2,
    \\"selector_rank":256,"selector_top_k":16,"target_layer_ids":[5,19,33,47,61]}}
;
test "actual nested cached schema resolves the stock noncausal draft and tap order" {
    const c = try parse(std.testing.allocator, fixture);
    try std.testing.expectEqualDeep(Config{}, c);
}
test "a causal reading or changed native storage cannot silently become the default" {
    const a = std.testing.allocator;
    var p = try std.json.parseFromSlice(std.json.Value, a, fixture, .{});
    defer p.deinit();
    try p.value.object.put(p.arena.allocator(), "is_causal", .{ .bool = true });
    const text_json = try std.json.Stringify.valueAlloc(a, p.value, .{});
    defer a.free(text_json);
    try std.testing.expectError(error.BadDraftConfig, parse(a, text_json));
}
test "a draft whose rope is scaled by a rope_scaling block is refused, not read as plain rope" {
    const a = std.testing.allocator;
    const scaled = try std.mem.replaceOwned(u8, a, fixture, "\"layer_types\"", "\"rope_scaling\":{\"type\":\"yarn\",\"factor\":4.0},\"layer_types\"");
    defer a.free(scaled);
    try std.testing.expectError(error.BadDraftConfig, parse(a, scaled));
}

test "Flint DFlash2 binds only its published target shape and post-block taps" {
    const c = try parse(std.testing.allocator, @embedFile("flint_fixture.json"));
    try c.bind(2048, 150144, 49);
    try std.testing.expectEqualSlices(u32, flint_tap_ids[0..5], c.tapIds());
    try std.testing.expectEqual(@as(u32, 10240), c.tapWidth());
    try std.testing.expectEqual(@as(usize, 81), c.tensorCount());
    try std.testing.expectError(error.DraftForAnotherTarget, c.bind(5120, 248320, 64));
    var bad = c;
    bad.taps[0] -= 1;
    try std.testing.expectError(error.NotStockDFlash2, bad.requireStock());
    bad = c;
    bad.theta = 10000000;
    try std.testing.expectError(error.NotStockDFlash2, bad.requireStock());
}
// z-lab/Qwen3.5-9B-DFlash's config.json, as published (Ornith-1.5-9B-DFlash publishes the same file).
pub const v1_fixture =
    \\{"architectures":["DFlashDraftModel"],"attention_bias":false,"attention_dropout":0.0,
    \\"auto_map":{"AutoModel":"dflash.DFlashDraftModel"},"bos_token_id":null,
    \\"dflash_config":{"block_size":16,"mask_token_id":248077,"target_layer_ids":[1,5,9,13,17,21,25,29]},
    \\"dtype":"bfloat16","eos_token_id":248044,"head_dim":128,"hidden_act":"silu","hidden_size":4096,
    \\"initializer_range":0.02,"intermediate_size":12288,
    \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
    \\"max_position_embeddings":262144,"max_window_layers":6,"model_type":"qwen3","num_attention_heads":32,
    \\"num_hidden_layers":6,"num_key_value_heads":8,"num_target_layers":32,"pad_token_id":null,"rms_norm_eps":1e-06,
    \\"rope_parameters":{"rope_theta":10000000,"rope_type":"default"},"sliding_window":4096,"tie_word_embeddings":false,
    \\"transformers_version":"5.7.0","use_cache":true,"use_sliding_window":true,"vocab_size":248320}
;
test "Flash Next DFlash2 requires the published completed-layer taps" {
    var c: Config = .{
        .hidden = 2560,
        .intermediate = 7680,
        .target_layers = 48,
        .mask = 248077,
        .theta = 10000,
        .taps = flashnext_tap_ids,
    };
    try c.requireStock();
    try std.testing.expectEqual(@as(u32, 12800), c.tapWidth());
    var bad = c;
    bad.taps[0] = 6;
    try std.testing.expectError(error.NotStockDFlash2, bad.requireStock());
    bad = c;
    bad.target_layers = 56;
    try std.testing.expectError(error.NotStockDFlash2, bad.requireStock());
    bad.taps = agnes_tap_ids;
    try bad.requireStock();
    c.full[0] = true;
    try std.testing.expectError(error.NotStockDFlash2, c.requireStock());
}

test "a DFlash v1 config reads its own taps, layer kinds, block and window" {
    const c = try parse(std.testing.allocator, v1_fixture);
    try std.testing.expectEqual(Variant.v1, c.variant);
    try std.testing.expectEqual(@as(u32, 8), c.tap_count);
    try std.testing.expectEqualSlices(u32, &.{ 1, 5, 9, 13, 17, 21, 25, 29 }, c.taps[0..8]);
    try std.testing.expectEqual(@as(u32, 16), c.block);
    try std.testing.expectEqual(@as(u32, 15), c.depth());
    try std.testing.expectEqual(@as(u32, 248077), c.mask);
    try std.testing.expectEqual(@as(u32, 4096), c.window);
    try std.testing.expectEqual(@as(u32, 4096), c.hidden);
    try std.testing.expectEqual(@as(u32, 12288), c.intermediate);
    try std.testing.expectEqual(@as(u32, 6), c.layers);
    try std.testing.expectEqual(@as(u32, 32), c.target_layers);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, false, false, true }, c.full[0..6]);
    try std.testing.expectEqual(@as(u32, 32768), c.tapWidth());
    try std.testing.expectEqual(@as(u32, 0), c.rank);
    try std.testing.expectEqual(@as(u32, 16), c.topk);
}
test "a DFlash v1 draft counts eleven tensors a layer and seven linears a layer beside fc" {
    const c = try parse(std.testing.allocator, v1_fixture);
    try std.testing.expectEqual(@as(usize, 69), c.tensorCount());
    try std.testing.expectEqual(@as(usize, 43), c.linearCount());
}
test "a DFlash v1 config whose taps fall past the target or repeat is refused" {
    const a = std.testing.allocator;
    const past = try std.mem.replaceOwned(u8, a, v1_fixture, "25,29]", "25,32]");
    defer a.free(past);
    try std.testing.expectError(error.BadDraftConfig, parse(a, past));
    const repeated = try std.mem.replaceOwned(u8, a, v1_fixture, "25,29]", "25,25]");
    defer a.free(repeated);
    try std.testing.expectError(error.UnsupportedDraftTaps, parse(a, repeated));
}
test "a DFlash v1 config that asks for a causal draft is refused" {
    const a = std.testing.allocator;
    const causal = try std.mem.replaceOwned(u8, a, v1_fixture, "\"attention_bias\":false", "\"attention_bias\":false,\"is_causal\":true");
    defer a.free(causal);
    try std.testing.expectError(error.BadDraftConfig, parse(a, causal));
}
test "a v1 draft keeps fused ring rows and gives its full layer the whole span" {
    var c = try parse(std.testing.allocator, v1_fixture);
    try std.testing.expectEqual(@as(u32, 4096), c.ringWidth());
    try std.testing.expectEqual(@as(u32, 4096), c.span());
    c.history = 32768;
    try std.testing.expectEqual(@as(u32, 32768), c.span());
    try std.testing.expectEqual(@as(u32, 4096), c.layerWindow(0));
    try std.testing.expectEqual(@as(u32, 32768), c.layerWindow(5));
}
test "DFlash2 keeps raw tap rows and its window everywhere" {
    var c = Config{};
    c.history = 32768;
    try std.testing.expectEqual(@as(u32, 25600), c.ringWidth());
    try std.testing.expectEqual(@as(u32, 2048), c.layerWindow(0));
    try std.testing.expectEqual(@as(u32, 2048), c.span());
}
test "the stock DFlash2 config keeps its five taps and twenty-five-thousand-wide rows" {
    const c = try parse(std.testing.allocator, fixture);
    try std.testing.expectEqual(Variant.dflash2, c.variant);
    try std.testing.expectEqual(@as(u32, 5), c.tap_count);
    try std.testing.expectEqual(@as(u32, 25600), c.tapWidth());
}
test "a v1 config names its drafter DFlash, and DFlash2 stays DFlash2" {
    try std.testing.expectEqualStrings("DFlash", (try parse(std.testing.allocator, v1_fixture)).kind());
    try std.testing.expectEqualStrings("DFlash2", (try parse(std.testing.allocator, fixture)).kind());
}

/// `text` without its `"num_target_layers":N,` field, as a release that leaves it out writes it.
pub fn omitTargetLayers(a: std.mem.Allocator, config: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, config, "\"num_target_layers\":").?;
    const end = std.mem.indexOfScalarPos(u8, config, at, ',').? + 1;
    return std.mem.concat(a, u8, &.{ config[0..at], config[end..] });
}
test "DFlash target layers: an omitted count takes the parent's and gives the explicit config's plan" {
    const a = std.testing.allocator;
    for ([_]struct { text: []const u8, layers: u32 }{ .{ .text = fixture, .layers = 64 }, .{ .text = v1_fixture, .layers = 32 }, .{ .text = @embedFile("flint_fixture.json"), .layers = 49 } }) |c| {
        const omitted = try omitTargetLayers(a, c.text);
        defer a.free(omitted);
        const explicit = try parse(a, c.text);
        try std.testing.expectEqualDeep(explicit, try parseWith(a, omitted, .{ .layers = c.layers }));
        try std.testing.expectEqualDeep(explicit, try parseWith(a, c.text, .{ .layers = c.layers }));
        try std.testing.expectError(error.DraftTargetLayersMissing, parse(a, omitted)); // no parent: still refused
        try std.testing.expectError(error.DraftForAnotherTarget, parseWith(a, c.text, .{ .layers = c.layers + 1 }));
        try std.testing.expectError(error.DraftForAnotherTarget, parseWith(a, c.text, .{ .layers = c.layers - 1 }));
    }
}
test "DFlash target layers: a parent's count never widens the stock shapes, and taps must lie inside it" {
    const a = std.testing.allocator;
    const omitted = try omitTargetLayers(a, fixture);
    defer a.free(omitted);
    try std.testing.expectError(error.NotStockDFlash2, parseWith(a, omitted, .{ .layers = 65 }));
    try std.testing.expectError(error.BadDraftConfig, parseWith(a, omitted, .{ .layers = 48 })); // tap 61 past it
    const v1 = try omitTargetLayers(a, v1_fixture);
    defer a.free(v1);
    try std.testing.expectError(error.BadDraftConfig, parseWith(a, v1, .{ .layers = 24 })); // taps 25 and 29 past it
    const repeated = try std.mem.replaceOwned(u8, a, v1, "[1,5,9,13,17,21,25,29]", "[1,5,9,13,17,21,25,25]");
    defer a.free(repeated);
    try std.testing.expectError(error.UnsupportedDraftTaps, parseWith(a, repeated, .{ .layers = 32 }));
}

//! RadixArk/Qwen4-35B-A3B-Dflash2 drafter config (z-lab/dflash DFlash2DraftModel) for the FlashNext XPU engine.
const std = @import("std");

pub const DConfig = struct {
    hidden: usize, // 2048: the target's
    inter: usize, // 6144
    layers: usize, // 5
    heads: usize, // 16 query heads
    kv_heads: usize, // 2
    head_dim: usize, // 128
    eps: f64, // rms_norm_eps: every drafter norm
    theta: f64, // RoPE theta, NeoX over the whole head
    window: usize, // sliding_window: a key is visible while q - k < window
    block: usize, // block_size: the anchor and block - 1 mask rows
    mask_id: usize,
    causal: bool, // is_causal: block key j visible to block row i only when j <= i
    taps: [8]usize = @splat(0), // target layers whose output feeds the context, increasing
    ntaps: usize = 0,
    conv_k: usize, // conv_kernel_size
    conv_g: usize, // conv_group_size: channels that share one dynamic weight
    sel_rank: usize, // selector_rank
    sel_k: usize, // selector_top_k
    out_mult: f64, // output_multiplier on the draft logits
    softcap: f64, // final_logit_softcapping (0: off)
    vocab: usize,

    pub fn tapList(c: *const DConfig) []const usize {
        return c.taps[0..c.ntaps];
    }

    /// Channel groups of a grouped dynamic convolution (hidden / conv_g): 128.
    pub fn convGroups(c: DConfig) usize {
        return c.hidden / c.conv_g;
    }

    /// Width of a kernel_projection output row: 2 (prepare, finish) x conv_k x groups = 512.
    pub fn dynWidth(c: DConfig) usize {
        return 2 * c.conv_k * c.convGroups();
    }

    /// Draft K/V bytes a context token: layers x (K + V) x kv_heads x head_dim bf16 = 5120.
    pub fn kvBytesPerToken(c: DConfig) usize {
        return c.layers * 2 * c.kv_heads * c.head_dim * 2;
    }

    /// The drafter's config.json. Refuses a shape the fn_dflash2.cl kernels are not built for.
    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !DConfig {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch return error.BadDrafterConfig;
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadDrafterConfig;
        const top = parsed.value.object;
        const arch = if (top.get("architectures")) |a| (if (a == .array and a.array.items.len > 0 and a.array.items[0] == .string) a.array.items[0].string else "") else "";
        if (!std.mem.eql(u8, arch, "DFlash2DraftModel")) return error.NotDFlash2;
        const df: ?std.json.ObjectMap = if (top.get("dflash_config")) |v| (if (v == .object) v.object else null) else null;
        var c: DConfig = .{
            .hidden = try need(top, "hidden_size"),
            .inter = try need(top, "intermediate_size"),
            .layers = try need(top, "num_hidden_layers"),
            .heads = try need(top, "num_attention_heads"),
            .kv_heads = try need(top, "num_key_value_heads"),
            .head_dim = int(top, "head_dim") orelse return error.MissingField,
            .eps = num(top.get("rms_norm_eps") orelse return error.MissingField),
            .theta = 0,
            .window = int(top, "sliding_window") orelse return error.MissingField,
            .block = try pick(df, top, "block_size"),
            .mask_id = try pick(df, top, "mask_token_id"),
            .causal = false,
            .conv_k = try pick(df, top, "conv_kernel_size"),
            .conv_g = try pick(df, top, "conv_group_size"),
            .sel_rank = try pick(df, top, "selector_rank"),
            .sel_k = try pick(df, top, "selector_top_k"),
            .out_mult = pickNum(df, top, "output_multiplier", 1.0),
            .softcap = pickNum(df, top, "final_logit_softcapping", 0.0),
            .vocab = try need(top, "vocab_size"),
        };
        c.theta = if (top.get("rope_theta")) |v| num(v) else 0;
        if (top.get("rope_parameters")) |rp| if (rp == .object) {
            if (rp.object.get("rope_theta")) |v| c.theta = num(v);
            if (!std.mem.eql(u8, str(rp.object, "rope_type") orelse "default", "default")) return error.UnsupportedRope;
            if (rp.object.get("partial_rotary_factor")) |v| if (num(v) != 1.0) return error.UnsupportedRope;
        };
        if (c.theta <= 0) return error.UnsupportedRope;
        if (boolean(top, "attention_bias")) return error.Unsupported;
        if (!std.mem.eql(u8, str(top, "hidden_act") orelse "silu", "silu")) return error.UnsupportedActivation;
        if (boolean(top, "use_gemma_norm")) return error.Unsupported;
        if (pickNum(df, top, "input_embedding_scale", 1.0) != 1.0) return error.Unsupported;
        if (pickNum(df, top, "attention_value_scale", 1.0) != 1.0) return error.Unsupported;
        if (pickBool(df, top, "attention_sink_bias")) return error.Unsupported;
        // the reference (Qwen3DFlashAttention): is_causal when set, else causal on sliding layers
        c.causal = if (top.get("is_causal")) |v| switch (v) {
            .bool => |b| b,
            .null => true,
            else => return error.BadDrafterConfig,
        } else true;
        const lt = top.get("layer_types") orelse return error.LayerPattern;
        if (lt != .array or lt.array.items.len != c.layers) return error.LayerPattern;
        for (lt.array.items) |t| if (t != .string or !std.mem.eql(u8, t.string, "sliding_attention")) return error.LayerPattern;
        const ids = (if (df) |d| d.get("target_layer_ids") else null) orelse top.get("target_layer_ids") orelse return error.MissingField;
        if (ids != .array) return error.MissingField;
        for (ids.array.items) |v| {
            if (v != .integer or v.integer < 0) return error.BadTap;
            if (c.ntaps == c.taps.len) return error.TooManyTaps;
            c.taps[c.ntaps] = @intCast(v.integer);
            if (c.ntaps > 0 and c.taps[c.ntaps] <= c.taps[c.ntaps - 1]) return error.TapsOutOfOrder;
            c.ntaps += 1;
        }
        try c.check();
        return c;
    }

    /// The fn_dflash2.cl shape: 128-wide heads, 16 candidates, a block of at most 16, 2-tap conv, 2048 hidden, 5 taps.
    pub fn check(c: DConfig) !void {
        if (c.head_dim != 128) return error.HeadDim;
        if (c.kv_heads == 0 or c.heads % c.kv_heads != 0) return error.HeadGroups;
        if (c.heads / c.kv_heads != 8 or c.kv_heads != 2) return error.HeadGroups; // fn_df2_attend: 8 per KV head
        if (c.sel_k != 16) return error.SelectorTopK;
        if (c.block < 2 or c.block > 16) return error.BlockSize;
        if (c.conv_k != 2) return error.ConvKernel;
        if (c.hidden != 2048) return error.Hidden;
        if (c.ntaps != 5) return error.TapCount;
        if (c.conv_g != 16) return error.ConvGroups;
        if (c.sel_rank != 256) return error.SelectorRank;
        if (c.inter == 0 or c.inter % 256 != 0) return error.Intermediate;
        if (c.window == 0 or c.window > max_window) return error.Window;
        if (c.layers == 0 or c.layers > max_layers) return error.Layers;
    }
};

/// Ring rows above the window: a prompt chunk of up to max_chunk_rows (2048) rows lands without overwriting live keys.
pub const max_window: usize = 2048;
pub const max_layers: usize = 8;

fn str(o: std.json.ObjectMap, k: []const u8) ?[]const u8 {
    const v = o.get(k) orelse return null;
    return if (v == .string) v.string else null;
}
fn int(o: std.json.ObjectMap, k: []const u8) ?usize {
    const v = o.get(k) orelse return null;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else null;
}
fn need(o: std.json.ObjectMap, k: []const u8) !usize {
    return int(o, k) orelse error.MissingField;
}
fn num(v: std.json.Value) f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch 0,
        else => 0,
    };
}
fn boolean(o: std.json.ObjectMap, k: []const u8) bool {
    const v = o.get(k) orelse return false;
    return v == .bool and v.bool;
}
/// dflash_config->key first, then the top level (the reference's _draft_value).
fn pick(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8) !usize {
    if (df) |d| if (int(d, k)) |v| return v;
    return int(top, k) orelse error.MissingField;
}
fn pickNum(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8, default: f64) f64 {
    if (df) |d| if (d.get(k)) |v| if (v != .null) return num(v);
    return if (top.get(k)) |v| (if (v == .null) default else num(v)) else default;
}
fn pickBool(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8) bool {
    if (df) |d| if (d.get(k)) |v| return v == .bool and v.bool;
    return boolean(top, k);
}

/// RadixArk/Qwen4-35B-A3B-Dflash2 config.json (the fields parse reads).
pub const fixture =
    \\{"hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5, "model_type": "qwen3",
    \\ "intermediate_size": 6144, "hidden_act": "silu", "rms_norm_eps": 1e-06, "use_gemma_norm": false,
    \\ "num_attention_heads": 16, "attention_bias": false, "is_causal": true,
    \\ "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
    \\ "sliding_window": 2048, "rope_theta": 10000000, "partial_rotary_factor": 1.0,
    \\ "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
    \\ "num_key_value_heads": 2, "head_dim": 128, "block_size": 8,
    \\ "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077,
    \\  "attention_mode": "gqa", "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
    \\  "output_multiplier": 1.0, "final_logit_softcapping": null, "attention_sink_bias": false, "attention_value_scale": null},
    \\ "architectures": ["DFlash2DraftModel"], "torch_dtype": "bfloat16"}
;

test "dflash2 config: parse reads RadixArk's Qwen4-35B-A3B DFlash2 (is_causal true)" {
    const c = try DConfig.parse(std.testing.allocator, fixture);
    try std.testing.expect(c.causal);
    try std.testing.expectEqualSlices(usize, &.{ 19, 23, 27, 31, 35 }, c.tapList());
    try std.testing.expectEqual(@as(usize, 8), c.block);
    try std.testing.expectEqual(@as(usize, 248077), c.mask_id);
    try std.testing.expectEqual(@as(usize, 2048), c.window);
    try std.testing.expectEqual(@as(usize, 256), c.sel_rank);
    try std.testing.expectEqual(@as(usize, 16), c.sel_k);
    try std.testing.expectEqual(@as(usize, 5), c.layers);
    try std.testing.expectEqual(@as(usize, 6144), c.inter);
    try std.testing.expectEqual(@as(f64, 10_000_000), c.theta);
    try std.testing.expectEqual(@as(f64, 1.0), c.out_mult);
    try std.testing.expectEqual(@as(f64, 0.0), c.softcap);
    try std.testing.expectEqual(@as(usize, 128), c.convGroups());
    try std.testing.expectEqual(@as(usize, 512), c.dynWidth());
    try std.testing.expectEqual(@as(usize, 5120), c.kvBytesPerToken());
}

test "dflash2 config: is_causal false and absent both parse" {
    const a = std.testing.allocator;
    const off_t = try std.mem.replaceOwned(u8, a, fixture, "\"is_causal\": true", "\"is_causal\": false");
    defer a.free(off_t);
    try std.testing.expect(!(try DConfig.parse(a, off_t)).causal);
    const none = try std.mem.replaceOwned(u8, a, fixture, "\"is_causal\": true,", "");
    defer a.free(none);
    try std.testing.expect((try DConfig.parse(a, none)).causal);
}

test "dflash2 config: refuses shapes the kernels do not build" {
    const a = std.testing.allocator;
    const bad = [_][2][]const u8{
        .{ "\"selector_top_k\": 16", "\"selector_top_k\": 8" },
        .{ "\"head_dim\": 128", "\"head_dim\": 64" },
        .{ "\"DFlash2DraftModel\"", "\"DFlashDraftModel\"" },
        .{ "[19, 23, 27, 31, 35]", "[23, 19, 27, 31, 35]" },
        .{ "[19, 23, 27, 31, 35]", "[19, 23, 27, 31]" },
        .{ "\"block_size\": 8, \"target", "\"block_size\": 17, \"target" },
        .{ "\"conv_kernel_size\": 2", "\"conv_kernel_size\": 3" },
        .{ "\"conv_group_size\": 16", "\"conv_group_size\": 32" },
        .{ "\"intermediate_size\": 6144", "\"intermediate_size\": 0" },
        .{ "\"hidden_size\": 2048", "\"hidden_size\": 4096" },
        .{ "\"num_attention_heads\": 16", "\"num_attention_heads\": 12" },
        .{ "\"sliding_attention\", \"sliding_attention\"]", "\"sliding_attention\", \"full_attention\"]" },
        .{ "\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"" },
    };
    for (bad) |b| {
        const t = try std.mem.replaceOwned(u8, a, fixture, b[0], b[1]);
        defer a.free(t);
        try std.testing.expect(!std.mem.eql(u8, t, fixture));
        try std.testing.expect(std.meta.isError(DConfig.parse(a, t)));
    }
}

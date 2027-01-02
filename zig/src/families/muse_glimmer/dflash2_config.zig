//! Muse Glimmer 1.5 DFlash-2 drafter config, kernel args, and Metal pipelines.
const std = @import("std");
const config_fields = @import("config_fields");
const cf = config_fields.Family(error.BadDrafterConfig);
const mtl = @import("metal");
const store = @import("store.zig");

const Ref = store.Ref;
pub const topk_chunks: u32 = 64;
pub const topk_k: u32 = 16;

pub const DConfig = struct {
    layers: u32 = 5,
    hidden: u32 = 6656,
    intermediate: u32 = 19968,
    n_heads: u32 = 32,
    n_kv: u32 = 8,
    head_dim: u32 = 128,
    vocab: u32 = 202048,
    sliding_window: u32 = 2048,
    rms_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 500000.0,
    block_size: u32 = 16,
    mask_token_id: u32 = 201818,
    conv_k: u32 = 2,
    conv_g: u32 = 16,
    sel_rank: u32 = 256,
    sel_top_k: u32 = 16,
    taps: [8]u32 = @splat(0),
    ntaps: u32 = 0,
    out_mult: f32 = 1.0, // the assistant's own logit scale, not the target's (Meta's export: 1.0, no softcap)
    softcap: f32 = 0.0,

    pub fn qDim(c: DConfig) u32 {
        return c.n_heads * c.head_dim;
    }

    pub fn kvDim(c: DConfig) u32 {
        return c.n_kv * c.head_dim;
    }

    pub fn convGroups(c: DConfig) u32 {
        return c.hidden / c.conv_g;
    }

    pub fn convDynDim(c: DConfig) u32 {
        return 2 * c.conv_k * c.convGroups();
    }

    pub fn tapIndexOf(c: DConfig, layer: usize) ?u32 {
        for (c.taps[0..c.ntaps], 0..) |t, i| {
            if (t == layer) return @intCast(i);
        }
        return null;
    }

    pub fn parse(a: std.mem.Allocator, text: []const u8) !DConfig {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadDrafterConfig;
        const top = parsed.value.object;
        const arch = blk: {
            const arr = top.get("architectures") orelse break :blk "";
            if (arr == .array and arr.array.items.len > 0 and arr.array.items[0] == .string) break :blk arr.array.items[0].string;
            break :blk "";
        };
        if (!std.mem.eql(u8, arch, "DFlash2DraftModel")) return error.NotDFlash2;
        const df: ?std.json.ObjectMap = if (top.get("dflash_config")) |v| (if (v == .object) v.object else null) else null;

        var c = DConfig{
            .layers = try needU32(top, "num_hidden_layers"),
            .hidden = try needU32(top, "hidden_size"),
            .intermediate = try needU32(top, "intermediate_size"),
            .n_heads = try needU32(top, "num_attention_heads"),
            .n_kv = try needU32(top, "num_key_value_heads"),
            .head_dim = optU32(top, "head_dim") orelse 128,
            .vocab = try needU32(top, "vocab_size"),
            .sliding_window = optU32(top, "sliding_window") orelse 2048,
            .rms_norm_eps = optF32(top, "rms_norm_eps") orelse 1e-5,
            .block_size = pickU32(df, top, "block_size") orelse 16,
            .mask_token_id = pickU32(df, top, "mask_token_id") orelse return error.MissingMaskToken,
            .conv_k = pickU32(df, top, "conv_kernel_size") orelse 2,
            .conv_g = pickU32(df, top, "conv_group_size") orelse 16,
            .sel_rank = pickU32(df, top, "selector_rank") orelse 256,
            .sel_top_k = pickU32(df, top, "selector_top_k") orelse 16,
            .out_mult = pickF32(df, top, "output_multiplier") orelse 1.0,
            .softcap = pickF32(df, top, "final_logit_softcapping") orelse 0.0,
        };
        if (top.get("rope_parameters")) |rp| if (rp == .object) {
            if (optF32(rp.object, "rope_theta")) |th| c.rope_theta = th;
        };
        if (optF32(top, "rope_theta")) |th| c.rope_theta = th;

        const ids = (if (df) |d| d.get("target_layer_ids") else null) orelse top.get("target_layer_ids") orelse return error.MissingTapIds;
        if (ids != .array or ids.array.items.len == 0 or ids.array.items.len > c.taps.len) return error.BadTapIds;
        for (ids.array.items, 0..) |v, i| {
            if (v != .integer) return error.BadTapIds;
            c.taps[i] = std.math.cast(u32, v.integer) orelse return error.BadTapIds;
            c.ntaps += 1;
        }
        if (c.layers == 0 or c.hidden == 0 or c.intermediate == 0 or c.n_heads == 0 or c.n_kv == 0 or c.vocab == 0 or c.conv_k == 0 or c.conv_g == 0) return error.UnsupportedDrafterGeometry;
        if (c.head_dim != 128 or c.sel_rank != 256 or c.sel_top_k != 16) return error.UnsupportedDrafterGeometry;
        if (c.block_size < 2 or c.block_size > 16) return error.UnsupportedDrafterBlock;
        if (c.hidden % c.conv_g != 0) return error.UnsupportedDrafterGeometry;
        _ = std.math.mul(u32, c.n_heads, c.head_dim) catch return error.UnsupportedDrafterGeometry;
        _ = std.math.mul(u32, c.n_kv, c.head_dim) catch return error.UnsupportedDrafterGeometry;
        const conv_rows = std.math.mul(u32, c.conv_k, c.convGroups()) catch return error.UnsupportedDrafterGeometry;
        _ = std.math.mul(u32, 2, conv_rows) catch return error.UnsupportedDrafterGeometry;
        if (c.vocab > topk_chunks * 256 * topk_k) return error.UnsupportedDrafterVocab;
        return c;
    }

    pub fn loadFromDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) !DConfig {
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
        defer a.free(text);
        return parse(a, text);
    }
};

pub const Q8SetupArgs = extern struct {
    N: u32,
    K: u32,
};

pub const Q8Mat = struct {
    wp_off: usize = 0,
    sp_off: usize = 0,
};

pub const DLayer = struct {
    in_norm: Ref,
    post_norm: Ref,
    q_norm: Ref,
    k_norm: Ref,
    q_proj: Ref,
    k_proj: Ref,
    v_proj: Ref,
    o_proj: Ref,
    mlp_gate: Ref,
    mlp_up: Ref,
    mlp_down: Ref,
    aconv_proj: Ref,
    aconv_base: Ref,
    mconv_proj: Ref,
    mconv_base: Ref,
    q_q8: Q8Mat = .{},
    k_q8: Q8Mat = .{},
    v_q8: Q8Mat = .{},
    o_q8: Q8Mat = .{},
    mlp_gate_q8: Q8Mat = .{},
    mlp_up_q8: Q8Mat = .{},
    mlp_down_q8: Q8Mat = .{},
    aconv_q8: Q8Mat = .{},
    mconv_q8: Q8Mat = .{},
};

pub const DfTapArgs = extern struct { rows: u32, hidden: u32, ntaps: u32, tap_idx: u32 };
pub const DfEmbedArgs = extern struct { hidden: u32, block: u32, anchor_tok: u32, mask_tok: u32 };
pub const DfQkRopeArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    ring_size: u32,
    ring_mask: u32,
    slot: u32,
    pos0: u32,
    mode: u32,
    eps: f32,
    theta: f32,
};
pub const DfConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, taps: u32 };
pub const DfAttnArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    slot: u32,
    pos0: u32,
    window: u32,
    ring_size: u32,
    ring_mask: u32,
    splits: u32,
    sm_scale: f32,
};
pub const DfTopkP1Args = extern struct { vocab: u32, rows: u32, chunks: u32, out_mult: f32, softcap: f32 };
pub const DfTopkP2Args = extern struct { rows: u32, n: u32, k: u32 };
pub const DfWalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, anchor_tok: u32 };
pub const DfTreeEdgesArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, anchor_tok: u32 };

pub const DfPipelines = struct {
    tap: mtl.Pipeline,
    block_embed: mtl.Pipeline,
    qk_norm_rope_kv: mtl.Pipeline,
    tree_qk_norm_rope_kv: mtl.Pipeline,
    conv_prep: mtl.Pipeline,
    conv_finish_add: mtl.Pipeline,
    attn: mtl.Pipeline,
    attn_nax: ?mtl.Pipeline = null,
    attn_reduce: ?mtl.Pipeline = null,
    softcap_topk_p1: mtl.Pipeline,
    topk_p2: mtl.Pipeline,
    walk: mtl.Pipeline,
    tree_edges: mtl.Pipeline,
    q8_quant: ?mtl.Pipeline = null,
    q8_nax_bf16: ?mtl.Pipeline = null,
    q8_nax_f32: ?mtl.Pipeline = null,
    q8_nax_gu_swiglu: ?mtl.Pipeline = null,
    q8_nax_m2_bf16: ?mtl.Pipeline = null,
    q8_nax_m2_f32: ?mtl.Pipeline = null,
    q8_nax_m2_gu_swiglu: ?mtl.Pipeline = null,
    q8_nax_m4_bf16: ?mtl.Pipeline = null,
    q8_nax_m4_f32: ?mtl.Pipeline = null,
    q4_quant: ?mtl.Pipeline = null,
    q4_nax_f32: ?mtl.Pipeline = null,
    q4_nax_m2_f32: ?mtl.Pipeline = null,
    q4_nax_m4_f32: ?mtl.Pipeline = null,

    pub const DispatchPipe = struct {
        pipe: mtl.Pipeline,
        threads: u32,
        bm: u32 = 16,
    };

    /// Selects the Q8_g64 SK=8 NAX M-tile height (0 when NAX is unavailable -> BF16 fallback).
    pub fn selectQ8DenseBm(rows: u32, has_nax: bool) u32 {
        if (!has_nax or rows == 0 or rows > 128) return 0;
        if (rows > 32) return 64;
        if (rows > 16) return 32;
        return 16;
    }

    /// Selects the fused Q8_g64 SK=8 NAX Gate+Up+SwiGLU M-tile height (0 when NAX is unavailable).
    pub fn selectQ8GuSwigluBm(rows: u32, has_nax: bool) u32 {
        if (!has_nax or rows == 0 or rows > 128) return 0;
        if (rows > 16) return 32;
        return 16;
    }

    pub fn q8DensePipeForRows(p: *const DfPipelines, f32_out: bool, rows: u32) ?DispatchPipe {
        const want_bm = selectQ8DenseBm(rows, true);
        if (want_bm == 0) return null;
        if (want_bm >= 64) {
            if (if (f32_out) p.q8_nax_m4_f32 else p.q8_nax_m4_bf16) |pipe|
                return .{ .pipe = pipe, .threads = 256, .bm = 64 };
        }
        if (want_bm >= 32) {
            if (if (f32_out) p.q8_nax_m2_f32 else p.q8_nax_m2_bf16) |pipe|
                return .{ .pipe = pipe, .threads = 256, .bm = 32 };
        }
        if (if (f32_out) p.q8_nax_f32 else p.q8_nax_bf16) |pipe|
            return .{ .pipe = pipe, .threads = 256, .bm = 16 };
        return null;
    }

    pub fn q8GuSwigluPipeForRows(p: *const DfPipelines, rows: u32) ?DispatchPipe {
        const want_bm = selectQ8GuSwigluBm(rows, true);
        if (want_bm == 0) return null;
        if (want_bm >= 32) {
            if (p.q8_nax_m2_gu_swiglu) |pipe|
                return .{ .pipe = pipe, .threads = 256, .bm = 32 };
        }
        if (p.q8_nax_gu_swiglu) |pipe|
            return .{ .pipe = pipe, .threads = 256, .bm = 16 };
        return null;
    }

    /// Selects the Q4_g64 SK=8 NAX lm_head M-tile height (0 when NAX is unavailable -> fallback).
    pub fn selectQ4LmHeadBm(rows: u32, has_nax: bool) u32 {
        if (!has_nax or rows == 0 or rows > 128) return 0;
        if (rows > 32) return 64;
        if (rows > 16) return 32;
        return 16;
    }

    pub fn q4LmHeadPipeForRows(p: *const DfPipelines, rows: u32) ?DispatchPipe {
        const want_bm = selectQ4LmHeadBm(rows, true);
        if (want_bm == 0) return null;
        if (want_bm >= 64) {
            if (p.q4_nax_m4_f32) |pipe| return .{ .pipe = pipe, .threads = 256, .bm = 64 };
        }
        if (want_bm >= 32) {
            if (p.q4_nax_m2_f32) |pipe| return .{ .pipe = pipe, .threads = 256, .bm = 32 };
        }
        if (p.q4_nax_f32) |pipe| return .{ .pipe = pipe, .threads = 256, .bm = 16 };
        return null;
    }

    fn optPipe(dev: mtl.Device, lib: mtl.Library, name: []const u8) ?mtl.Pipeline {
        return mtl.Pipeline.init(dev, lib, name, false) catch null;
    }

    pub fn init(dev: mtl.Device, lib: mtl.Library) !DfPipelines {
        const use_nax = dev.tensorUnits();
        return .{
            .tap = try mtl.Pipeline.init(dev, lib, "mg_df_tap", false),
            .block_embed = try mtl.Pipeline.init(dev, lib, "mg_df_block_embed", false),
            .qk_norm_rope_kv = try mtl.Pipeline.init(dev, lib, "mg_df_qk_norm_rope_kv", false),
            .tree_qk_norm_rope_kv = try mtl.Pipeline.init(dev, lib, "mg_tree_df_qk_norm_rope_kv", false),
            .conv_prep = try mtl.Pipeline.init(dev, lib, "mg_df_conv_prep", false),
            .conv_finish_add = try mtl.Pipeline.init(dev, lib, "mg_df_conv_finish_add", false),
            .attn = try mtl.Pipeline.init(dev, lib, "mg_df_attn", false),
            .attn_nax = if (use_nax) optPipe(dev, lib, "mg_df_attn_nax") else null,
            .attn_reduce = if (use_nax) optPipe(dev, lib, "mg_df_attn_reduce") else null,
            .softcap_topk_p1 = try mtl.Pipeline.init(dev, lib, "mg_df_softcap_topk_p1", false),
            .topk_p2 = try mtl.Pipeline.init(dev, lib, "mg_df_topk_p2", false),
            .walk = try mtl.Pipeline.init(dev, lib, "mg_df_walk", false),
            .tree_edges = try mtl.Pipeline.init(dev, lib, "mg_df_tree_edges", false),
            .q8_quant = if (use_nax) optPipe(dev, lib, "mg_q8g64_quant_packed") else null,
            .q8_nax_bf16 = if (use_nax) optPipe(dev, lib, "mg_q8g64_nax_ks8_bf16") else null,
            .q8_nax_f32 = if (use_nax) optPipe(dev, lib, "mg_q8g64_nax_ks8_f32") else null,
            .q8_nax_gu_swiglu = if (use_nax) optPipe(dev, lib, "mg_q8g64_nax_ks8_gu_swiglu") else null,
            .q8_nax_m2_bf16 = if (use_nax) optPipe(dev, lib, "mg_q8g64_nax_ks8_m2_bf16") else null,
            .q8_nax_m2_f32 = if (use_nax) optPipe(dev, lib, "mg_q8g64_nax_ks8_m2_f32") else null,
            .q8_nax_m2_gu_swiglu = if (use_nax) optPipe(dev, lib, "mg_q8g64_nax_ks8_m2_gu_swiglu") else null,
            .q8_nax_m4_bf16 = if (use_nax) optPipe(dev, lib, "mg_q8g64_nax_ks8_m4_bf16") else null,
            .q8_nax_m4_f32 = if (use_nax) optPipe(dev, lib, "mg_q8g64_nax_ks8_m4_f32") else null,
            .q4_quant = if (use_nax) optPipe(dev, lib, "mg_q4g64_quant_packed") else null,
            .q4_nax_f32 = if (use_nax) optPipe(dev, lib, "mg_q4g64_nax_ks8_f32") else null,
            .q4_nax_m2_f32 = if (use_nax) optPipe(dev, lib, "mg_q4g64_nax_ks8_m2_f32") else null,
            .q4_nax_m4_f32 = if (use_nax) optPipe(dev, lib, "mg_q4g64_nax_ks8_m4_f32") else null,
        };
    }

    pub fn deinit(p: *DfPipelines) void {
        p.tap.deinit();
        p.block_embed.deinit();
        p.qk_norm_rope_kv.deinit();
        p.tree_qk_norm_rope_kv.deinit();
        p.conv_prep.deinit();
        p.conv_finish_add.deinit();
        p.attn.deinit();
        if (p.attn_nax) |an| an.deinit();
        if (p.attn_reduce) |ar| ar.deinit();
        p.softcap_topk_p1.deinit();
        p.topk_p2.deinit();
        p.walk.deinit();
        p.tree_edges.deinit();
        const opt_pipes = [_]?mtl.Pipeline{
            p.q8_quant,       p.q8_nax_bf16,   p.q8_nax_f32,          p.q8_nax_gu_swiglu,
            p.q8_nax_m2_bf16, p.q8_nax_m2_f32, p.q8_nax_m2_gu_swiglu, p.q8_nax_m4_bf16,
            p.q8_nax_m4_f32,  p.q4_quant,      p.q4_nax_f32,          p.q4_nax_m2_f32,
            p.q4_nax_m4_f32,
        };
        for (opt_pipes) |mp| if (mp) |q| q.deinit();
    }
};

fn optU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    return cf.maybeInt(u32, obj, key, .absent, .{ .min = 0, .max = std.math.maxInt(u32) }) catch null;
}

fn needU32(obj: std.json.ObjectMap, key: []const u8) !u32 {
    return optU32(obj, key) orelse error.MissingField;
}

fn pickU32(df: ?std.json.ObjectMap, top: std.json.ObjectMap, key: []const u8) ?u32 {
    if (df) |d| if (optU32(d, key)) |v| return v;
    return optU32(top, key);
}

fn pickF32(df: ?std.json.ObjectMap, top: std.json.ObjectMap, key: []const u8) ?f32 {
    if (df) |d| if (optF32(d, key)) |v| return v;
    return optF32(top, key);
}

fn optF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    return cf.maybeFloat32(obj, key, .absent) catch null;
}

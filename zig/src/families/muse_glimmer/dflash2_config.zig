//! Muse Glimmer 1.5 DFlash-2 config, kernel loader, lane types, and host selector walk.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const lanes = @import("lanes");
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Function = cuda.Function;
const bfr = core.bf16_round;

pub const block: usize = 16;
pub const draft_depth: usize = block - 1; // 15
pub const head_dim: usize = 128;
pub const num_layers: usize = 5;
pub const num_taps: usize = 5;
pub const attn_chunk: usize = 128;
pub const attn_shared: u32 = 2 * attn_chunk * head_dim * 2; // 65536
pub const max_batch: usize = 8; // streams drafted in one GPU batch (8 * 16 = 128 rows)
pub const absorb_rows: usize = 512;
pub const max_pieces: usize = 64;
pub const windows: usize = 16;

/// DFlash-2 draft config parsed from the assistant checkpoint config.json.
pub const DConfig = struct {
    hidden: usize = c.hidden,
    inter: usize = c.intermediate,
    layers: usize = num_layers,
    heads: usize = 32,
    kv_heads: usize = 8,
    head_dim: usize = head_dim,
    vocab: usize = c.vocab,
    block_size: usize = block,
    window: usize = c.sliding_window,
    mask_id: u32 = 201818,
    conv_k: usize = 2,
    conv_g: usize = 16,
    sel_rank: usize = 256,
    sel_top_k: usize = 16,
    eps: f32 = 1e-5,
    theta: f64 = 500000.0,
    taps: [num_taps]u32 = .{ 1, 13, 25, 37, 49 },

    pub fn ringRows(self: DConfig) usize {
        return std.mem.alignForward(usize, self.window + self.block_size, attn_chunk); // 2176
    }

    pub fn attnChunks(self: DConfig) usize {
        return (self.window + self.block_size - 1 + attn_chunk - 1) / attn_chunk + 1; // 18
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !DConfig {
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer parsed.deinit();
        const root = parsed.value;
        if (root != .object) return error.BadDFlash2Config;
        const obj = root.object;
        const df = if (obj.get("dflash_config")) |v| if (v == .object) v.object else return error.BadDFlash2Config else return error.BadDFlash2Config;

        var cfg: DConfig = .{};
        cfg.hidden = try reqUsize(obj, "hidden_size");
        cfg.inter = try reqUsize(obj, "intermediate_size");
        cfg.layers = try reqUsize(obj, "num_hidden_layers");
        cfg.heads = try reqUsize(obj, "num_attention_heads");
        cfg.kv_heads = try reqUsize(obj, "num_key_value_heads");
        cfg.head_dim = optUsize(obj, "head_dim") orelse head_dim;
        cfg.vocab = try reqUsize(obj, "vocab_size");
        cfg.window = optUsize(obj, "sliding_window") orelse c.sliding_window;
        cfg.eps = @floatCast(optF64(obj, "rms_norm_eps") orelse 1e-5);
        if (obj.get("rope_parameters")) |rp| if (rp == .object) {
            cfg.theta = optF64(rp.object, "rope_theta") orelse cfg.theta;
        };
        cfg.block_size = try reqUsize(df, "block_size");
        cfg.mask_id = @intCast(try reqUsize(df, "mask_token_id"));
        cfg.conv_k = optUsize(df, "conv_kernel_size") orelse 2;
        cfg.conv_g = optUsize(df, "conv_group_size") orelse 16;
        cfg.sel_rank = optUsize(df, "selector_rank") orelse 256;
        cfg.sel_top_k = optUsize(df, "selector_top_k") orelse 16;

        const tids = df.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (tids != .array or tids.array.items.len != num_taps) return error.UnsupportedDFlash2Geometry;
        for (tids.array.items, 0..) |v, i| {
            if (v != .integer or v.integer < 0 or v.integer + 1 >= c.layers) return error.UnsupportedDFlash2Geometry;
            cfg.taps[i] = @intCast(v.integer);
        }

        if (cfg.hidden != c.hidden or cfg.inter != c.intermediate or cfg.layers != num_layers or
            cfg.heads != 32 or cfg.kv_heads != 8 or cfg.head_dim != head_dim or cfg.vocab != c.vocab or
            cfg.block_size != block or cfg.conv_k != 2 or cfg.conv_g != 16 or cfg.sel_rank != 256 or cfg.sel_top_k != 16)
            return error.UnsupportedDFlash2Geometry;
        if (cfg.mask_id >= cfg.vocab) return error.BadDFlash2Config;
        return cfg;
    }
};

fn reqUsize(o: std.json.ObjectMap, k: []const u8) !usize {
    const v = o.get(k) orelse return error.BadDFlash2Config;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else error.BadDFlash2Config;
}

fn optUsize(o: std.json.ObjectMap, k: []const u8) ?usize {
    const v = o.get(k) orelse return null;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else null;
}

fn optF64(o: std.json.ObjectMap, k: []const u8) ?f64 {
    const v = o.get(k) orelse return null;
    return switch (v) {
        .float => |x| x,
        .integer => |x| @floatFromInt(x),
        else => null,
    };
}

/// Segment for tf_rcd_prep: K and V ring pointers, first row in batch, starting token position.
pub const PrepSeg = extern struct { k: u64, v: u64, begin: i64, pos: i64 };

/// Segment for tf_rcd_attn_part: ring K/V base, anchor, lowest absorbed pos, span, ring rows.
pub const AttnSeg = extern struct { ring: u64, anchor: i32, from: i32, span: i32, rows: i32 };

/// Args passed by value to tf_fn_df2_topk16.
pub const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };

pub const DConv = struct {
    proj: wts.Proj,
    base: u64, // bf16 [2, 2, hidden]
};

pub const DLayer = struct {
    in_norm: u64, // bf16 [hidden]
    post_norm: u64, // bf16 [hidden]
    q_norm: u64, // bf16 [128]
    k_norm: u64, // bf16 [128]
    q: wts.Proj,
    k: wts.Proj,
    v: wts.Proj,
    o: wts.Proj,
    gate: wts.Proj,
    up: wts.Proj,
    down: wts.Proj,
    aconv: DConv,
    mconv: DConv,
};

pub const DKernels = struct {
    mod_d: cuda.Module, // ricursive_dflash2
    mod_a: cuda.Module, // ricursive_dflash2_attn
    mod_t: cuda.Module, // flashnext_dflash2
    add_norm: Function,
    prep: Function,
    conv: Function,
    attn_part: Function,
    attn_merge: Function,
    topk16: Function,

    pub fn load(d: *const cuda.Driver) !DKernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod_d = try cuda.Module.load(d, cuda.kernels.ricursive_dflash2);
        errdefer mod_d.unload();
        var mod_a = try cuda.Module.load(d, cuda.kernels.ricursive_dflash2_attn);
        errdefer mod_a.unload();
        var mod_t = try cuda.Module.load(d, cuda.kernels.flashnext_dflash2);
        errdefer mod_t.unload();
        const attn_part = try mod_a.function("tf_rcd_attn_part");
        try attn_part.allowDynamicShared(attn_shared);
        return .{
            .mod_d = mod_d,
            .mod_a = mod_a,
            .mod_t = mod_t,
            .add_norm = try mod_d.function("tf_rcd_add_norm"),
            .prep = try mod_d.function("tf_rcd_prep"),
            .conv = try mod_d.function("tf_rcd_conv"),
            .attn_part = attn_part,
            .attn_merge = try mod_a.function("tf_rcd_attn_merge"),
            .topk16 = try mod_t.function("tf_fn_df2_topk16"),
        };
    }

    pub fn unload(k: *DKernels) void {
        k.mod_t.unload();
        k.mod_a.unload();
        k.mod_d.unload();
    }
};

pub const Lane = struct {
    id: u32 = 0,
    ring: DeviceBuffer, // [layers][2 (K,V)][ring_rows][kv_heads_loc * head_dim] bf16
    from: u64 = 0,
    end: u64 = 0,
    held: [draft_depth]u32 = @splat(0),
    held_len: usize = 0,
};

pub const Piece = struct {
    lane: *Lane,
    begin: usize,
    pos: u64,
};

pub fn int(x: usize) c_int {
    return @intCast(x);
}

pub fn ceil(n: usize, d: usize) u32 {
    return @intCast((n + d - 1) / d);
}

pub fn laneBytesFor(cfg: DConfig, kv_heads_loc: usize) usize {
    return cfg.layers * 2 * cfg.ringRows() * kv_heads_loc * cfg.head_dim * 2;
}

pub fn laneBytes(cfg: DConfig) usize {
    return laneBytesFor(cfg, cfg.kv_heads);
}

/// Device bytes per opened stream (drafter KV rings + target tap ring).
pub fn streamBytesFor(cfg: DConfig, kv_heads_loc: usize) usize {
    return laneBytesFor(cfg, kv_heads_loc) + mdl.tap_rows * num_taps * cfg.hidden * 2;
}

pub fn streamBytes(cfg: DConfig) usize {
    return streamBytesFor(cfg, cfg.kv_heads);
}

/// Host selector walk: greedy chain over each slot top-k candidates scoring logit + <pred[prev]*hid[e], succ[cand]>.
pub fn selWalk(
    top: usize,
    rank: usize,
    vocab: usize,
    values: []const f32,
    ids: []const u32,
    hidden: []const u16,
    pred: []const u16,
    succ: []const u16,
    anchor: u32,
    out: []u32,
) usize {
    var ah: [512]f32 = undefined;
    var prev: usize = anchor;
    for (out, 0..) |*o, e| {
        const a = pred[prev * rank ..][0..rank];
        const h = hidden[e * rank ..][0..rank];
        for (ah[0..rank], a, h) |*x, p, q| x.* = bfr.round32(bfr.value(p) * bfr.value(q));
        var best: f32 = -std.math.inf(f32);
        var pick: usize = 0;
        for (0..top) |cand_i| {
            const id = ids[e * top + cand_i];
            if (id >= vocab) continue;
            const b = succ[@as(usize, id) * rank ..][0..rank];
            var pair: f32 = 0;
            var g: usize = 0;
            while (g < rank) : (g += 32) {
                var part: f32 = 0;
                for (ah[g..][0..32], b[g..][0..32]) |x, y| part += x * bfr.value(y);
                pair += part;
            }
            const s = values[e * top + cand_i] + pair;
            if (s > best) {
                best = s;
                pick = cand_i;
            }
        }
        const id = ids[e * top + pick];
        if (id >= vocab) return e;
        o.* = id;
        prev = id;
    }
    return out.len;
}

test "DConfig.parse accepts Muse Glimmer 1.5 DFlash-2 assistant config" {
    const json =
        \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":6656,
        \\"intermediate_size":19968,"num_hidden_layers":5,"num_attention_heads":32,
        \\"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-05,
        \\"rope_parameters":{"rope_theta":500000.0},"vocab_size":202048,"sliding_window":2048,
        \\"dflash_config":{"block_size":16,"mask_token_id":201818,"target_layer_ids":[1,13,25,37,49],
        \\"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}}
    ;
    const cfg = try DConfig.parse(std.testing.allocator, json);
    try std.testing.expectEqual(@as(usize, 2176), cfg.ringRows());
    try std.testing.expectEqual(@as(usize, 18), cfg.attnChunks());
    try std.testing.expectEqualSlices(u32, &.{ 1, 13, 25, 37, 49 }, &cfg.taps);
}

test "selWalk picks highest logit + bilinear codebook score" {
    const rank = 32;
    const vocab = 4;
    const top = 2;
    var pred: [vocab * rank]u16 = @splat(0);
    var succ: [vocab * rank]u16 = @splat(0);
    var hid: [rank]u16 = @splat(0);
    pred[0 * rank + 0] = bfr.bits(2.0);
    hid[0] = bfr.bits(2.0);
    succ[2 * rank + 0] = bfr.bits(1.0); // score boost = +4.0 for cand id=2
    const vals = [_]f32{ 3.0, 1.0 };
    const ids = [_]u32{ 1, 2 };
    var out: [1]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 1), selWalk(top, rank, vocab, &vals, &ids, &hid, &pred, &succ, 0, &out));
    try std.testing.expectEqual(@as(u32, 2), out[0]);
}

//! The validated Flash Next shapes; outside flashnext_memory this is `@import("flashnext_memory").shape`.
const std = @import("std");

pub const Id = enum { flashnext_125b, qwen4_35b };

/// One checkpoint family's `config.json` geometry; a mixed or unknown combination refuses before allocation.
pub const Shape = struct {
    trained: usize, // max_position_embeddings
    d: usize, // hidden_size
    layers: usize,
    gdn_layers: usize,
    qsa_layers: usize,
    attn_planes: usize, // one sparse-attention KV plane per QSA layer plus the MTP layer
    experts: usize,
    topk: usize,
    expert_width: usize,
    shared_width: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    hc_count: usize,
    hc_lowrank: usize,
    index_heads: usize,
    index_kv_heads: usize,
    index_dim: usize,
    index_budget: usize,
    index_ratio: usize,
    conv: usize,
    vocab: usize,
    rotary_dim: usize,
    ngram_heads: usize,
    ple_tail: usize,
    pmax: usize,
    pw_attn: usize, // fused sparse-attention projection width
    pw_gdn: usize, // fused linear-attention projection width

    pub fn wide(s: Shape) usize {
        return 4 * s.d;
    }
    pub fn nl(s: Shape) usize {
        return s.experts + 1;
    }
    pub fn slots(s: Shape) usize {
        return s.topk + 1;
    }
    pub fn dnWidth(s: Shape) usize {
        return s.hc_lowrank + s.conv;
    }
    pub fn kvpWidth(s: Shape) usize {
        return (s.value_heads + s.kv_heads) * s.head_dim;
    }
    pub fn attnRow(s: Shape) usize {
        return (s.key_heads + s.kv_heads) * s.key_dim + s.rotary_dim;
    }
    pub fn selectorIndex(s: Shape) usize {
        return s.nl() * 4 - 1;
    }
    pub fn soRow(s: Shape) usize {
        return s.value_heads * s.key_dim * s.value_dim * 4;
    }
    pub fn csRow(s: Shape) usize {
        return 3 * s.wide() * 2;
    }
    pub fn qWidth(s: Shape) usize {
        return s.heads * s.head_dim;
    }
    pub fn kvRow(s: Shape) usize {
        return s.kv_heads * s.head_dim;
    }
    pub fn indexWidth(s: Shape) usize {
        return s.index_heads * s.index_dim;
    }
};

/// The launch-site name `role#[w]` the role table records for a kernel at those function-constant widths.
pub fn site(comptime role: []const u8, comptime widths: anytype) []const u8 {
    return comptime blk: {
        var name: []const u8 = role ++ "#[";
        const ws = if (@TypeOf(widths) == usize) .{widths} else widths;
        for (ws, 0..) |w, i| {
            if (i > 0) name = name ++ ", ";
            name = name ++ switch (@typeInfo(@TypeOf(w))) {
                .int, .comptime_int => std.fmt.comptimePrint("{d}", .{w}),
                else => std.fmt.comptimePrint("{s}", .{w}),
            };
        }
        break :blk name ++ "]";
    };
}

pub const flashnext_125b: Shape = .{
    .trained = 262144,
    .d = 2560,
    .layers = 48,
    .gdn_layers = 36,
    .qsa_layers = 12,
    .attn_planes = 13,
    .experts = 512,
    .topk = 10,
    .expert_width = 640,
    .shared_width = 640,
    .heads = 24,
    .kv_heads = 2,
    .head_dim = 256,
    .key_heads = 16,
    .value_heads = 48,
    .key_dim = 128,
    .value_dim = 128,
    .hc_count = 4,
    .hc_lowrank = 320,
    .index_heads = 4,
    .index_kv_heads = 1,
    .index_dim = 128,
    .index_budget = 2048,
    .index_ratio = 4,
    .conv = 4,
    .vocab = 248320,
    .rotary_dim = 64,
    .ngram_heads = 8,
    .ple_tail = 9,
    .pmax = 8192,
    .pw_attn = 13952,
    .pw_gdn = 16480,
};

pub const qwen4_35b: Shape = .{
    .trained = 1048576,
    .d = 2048,
    .layers = 40,
    .gdn_layers = 30,
    .qsa_layers = 10,
    .attn_planes = 11,
    .experts = 256,
    .topk = 8,
    .expert_width = 512,
    .shared_width = 512,
    .heads = 16,
    .kv_heads = 2,
    .head_dim = 256,
    .key_heads = 16,
    .value_heads = 32,
    .key_dim = 128,
    .value_dim = 128,
    .hc_count = 4,
    .hc_lowrank = 256,
    .index_heads = 4,
    .index_kv_heads = 1,
    .index_dim = 128,
    .index_budget = 2048,
    .index_ratio = 4,
    .conv = 4,
    .vocab = 248320,
    .rotary_dim = 64,
    .ngram_heads = 8,
    .ple_tail = 9,
    .pmax = 8192,
    .pw_attn = 9856,
    .pw_gdn = 12352,
};

/// The only shape the Metal runtime serves; a validated `qwen4_35b` config still refuses until its kernels land.
pub const active = flashnext_125b;

/// True when every config-declared dimension matches the row; `c` is the caller module's `config.Config`.
fn matches(s: Shape, c: anytype) bool {
    if (!(s.d == c.hidden and s.vocab == c.vocab and s.layers == c.layers and
        s.heads == c.heads and s.kv_heads == c.kv_heads and s.head_dim == c.head_dim and
        s.rotary_dim == c.rotary_dim and s.key_heads == c.key_heads and
        s.value_heads == c.value_heads and s.key_dim == c.key_dim and
        s.value_dim == c.value_dim and s.conv == c.conv and s.experts == c.experts and
        s.topk == c.topk and s.expert_width == c.expert_width and
        s.shared_width == c.shared_width and s.hc_count == c.hc_count and
        s.hc_lowrank == c.hc_lowrank and s.index_heads == c.index_heads and
        s.index_kv_heads == c.index_kv_heads and s.index_dim == c.index_dim and
        s.index_budget == c.index_budget and s.index_ratio == c.index_ratio and
        s.ngram_heads == c.ngram_heads)) return false;
    var gdn: usize = 0;
    var qsa: usize = 0;
    for (c.kinds[0..c.layers]) |kind| switch (kind) {
        .linear_attention => gdn += 1,
        .sparse_attention => qsa += 1,
    };
    return gdn == s.gdn_layers and qsa == s.qsa_layers;
}

/// The row a parsed config declares, or a refusal when no row covers it.
pub fn detect(c: anytype) error{UnsupportedFlashNextShape}!Id {
    if (matches(flashnext_125b, c)) return .flashnext_125b;
    if (matches(qwen4_35b, c)) return .qwen4_35b;
    return error.UnsupportedFlashNextShape;
}

/// Detection plus the served check: only `active` may reach allocation.
pub fn served(c: anytype) !Id {
    const id = try detect(c);
    if (id != .flashnext_125b) return error.FlashNextShapeNotServed;
    return id;
}

test "Flash Next shape: the served row is the 125B table and every derived width matches its literals" {
    const s = flashnext_125b;
    try std.testing.expectEqual(active, s);
    try std.testing.expectEqual(@as(usize, 10240), s.wide());
    try std.testing.expectEqual(@as(usize, 513), s.nl());
    try std.testing.expectEqual(@as(usize, 11), s.slots());
    try std.testing.expectEqual(@as(usize, 324), s.dnWidth());
    try std.testing.expectEqual(@as(usize, 12800), s.kvpWidth());
    try std.testing.expectEqual(@as(usize, 2368), s.attnRow());
    try std.testing.expectEqual(@as(usize, 2051), s.selectorIndex());
    try std.testing.expectEqual(@as(usize, 3 * 10240 * 2), s.csRow());
    try std.testing.expectEqual(@as(usize, 48 * 128 * 128 * 4), s.soRow());
    try std.testing.expectEqual(@as(usize, 6144), s.qWidth());
    try std.testing.expectEqual(@as(usize, 512), s.kvRow());
    try std.testing.expectEqualStrings("q4_hc_norm_none#[10240]", site("q4_hc_norm_none", s.wide()));
    try std.testing.expectEqualStrings("lane_qmm_xsum#[2560]", site("lane_qmm_xsum", s.d));
    try std.testing.expectEqualStrings("lane_qmm_xsum#[6144]", site("lane_qmm_xsum", s.qWidth()));
    try std.testing.expectEqualStrings("q4_attn_merge_gate#[24, 16, 256]", site("q4_attn_merge_gate", .{ s.heads, s.key_heads, s.head_dim }));
    try std.testing.expectEqualStrings("q4_attn_parts#[24, 256]", site("q4_attn_parts", .{ s.heads, s.head_dim }));
    try std.testing.expectEqualStrings("mtp:q4_hc_norm_none#[10240]", site("mtp:q4_hc_norm_none", s.wide()));
    try std.testing.expectEqualStrings("mtp:lane_qmm_xsum#[4R, 2560]", site("mtp:lane_qmm_xsum", .{ "4R", s.d }));
}

test "Flash Next shape: the 35B row carries the issue's geometry and differs only where the config differs" {
    const a = flashnext_125b;
    const b = qwen4_35b;
    try std.testing.expect(b.d < a.d and b.layers < a.layers and b.experts < a.experts);
    try std.testing.expectEqual(a.hc_count, b.hc_count);
    try std.testing.expectEqual(a.kv_heads, b.kv_heads);
    try std.testing.expectEqual(a.head_dim, b.head_dim);
    try std.testing.expectEqual(a.key_heads, b.key_heads);
    try std.testing.expectEqual(a.key_dim, b.key_dim);
    try std.testing.expectEqual(a.value_dim, b.value_dim);
    try std.testing.expectEqual(a.conv, b.conv);
    try std.testing.expectEqual(a.vocab, b.vocab);
    try std.testing.expectEqual(a.rotary_dim, b.rotary_dim);
    try std.testing.expectEqual(a.ngram_heads, b.ngram_heads);
    try std.testing.expectEqual(a.pmax, b.pmax);
    try std.testing.expectEqual(@as(usize, 8192), b.wide());
    try std.testing.expectEqual(@as(usize, 257), b.nl());
    try std.testing.expectEqual(@as(usize, 9), b.slots());
    try std.testing.expectEqual(@as(usize, 260), b.dnWidth());
    try std.testing.expectEqual(@as(usize, 8704), b.kvpWidth());
    try std.testing.expectEqual(@as(usize, 2368), b.attnRow());
    try std.testing.expectEqual(@as(usize, 1027), b.selectorIndex());
}

test "Flash Next shape: the glue source's served geometry is the active row's" {
    const glue = @import("replay_glue_source.zig");
    try std.testing.expectEqualDeep(glue.served, glue.geometry(active));
}

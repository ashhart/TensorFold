//! Flash Next tree-speculative kernel launchers: slot RoPE, tree PLE conv, indexer, sparse attention, GDN, and keep.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const S = util.S;
const P = util.P;
const C = util.C;
const F = util.F;
const CF = util.CF;
const CI = util.CI;
const Args = util.Args;
const Error = util.Error;
const ad = util.ad;
const dim = util.dim;
const cdiv = util.cdiv;
const wmma = @import("flashnext_wmma.zig");

/// Matches `FnTreePath` in `flashnext/tree.hpp`: kept window row indices in ascending order.
pub const TreePath = extern struct {
    len: c_int,
    rows: [16]c_int = @splat(0),

    pub fn from(path: []const u32) Error!TreePath {
        if (path.len == 0 or path.len > 16) return util.invalid("treePath");
        var p: TreePath = .{ .len = @intCast(path.len) };
        for (path, 0..) |r, i| p.rows[i] = @intCast(r);
        return p;
    }
};

/// Matches `FnTreeConvArgs` in `flashnext/tree_gdn.hpp`.
pub const TreeConvArgs = extern struct {
    x: u64,
    kind: c_int,
    weight: u64,
    state: u64,
    states: u64 = 0,
    qn: u64,
    kn: u64,
    v: u64,
    tree_tab: u64,
    channels: c_int,
    kernel: c_int,
    rows: c_int,
    kw: c_int,
    vw: c_int,
    qw: u64 = 0,
    kw_w: u64 = 0,
    eps: f32 = 0,
    norm: c_int = 0,
    ga: u64 = 0,
    gb: u64 = 0,
    a_log: u64 = 0,
    dt_bias: u64 = 0,
    gate: u64 = 0,
    beta: u64 = 0,
    gcount: c_int = 0,
    heads: c_int = 0,
};

pub const Fns = struct {
    qk_rope_slot: Function,
    ple_conv_tree: Function,
    idx_pool_tree: Function,
    idx_scores_tree: Function,
    idx_scores_wmma_bf16: Function,
    idx_scores_small_wmma_bf16: Function,
    has_wmma: bool = false,
    sparse_parts_tree: [3]Function,
    sparse_lanes_tree: [3][2]Function,
    conv_split_tree: Function,
    gdn_tree: [2]Function, // dk 128, 16
    gdn_replay_tree: [2]Function, // dk 128, 16
    tree_kv_keep: Function,
    tree_tail_keep: Function,
    tree_linear_keep: Function,

    pub fn load(m: Module) Error!Fns {
        return .{
            .qk_rope_slot = try m.function("tf_fn_qk_rope_slot"),
            .ple_conv_tree = try m.function("tf_fn_ple_conv_tree"),
            .idx_pool_tree = try m.function("tf_fn_idx_pool_tree"),
            .idx_scores_tree = try m.function("tf_fn_idx_scores_tree"),
            .idx_scores_wmma_bf16 = try m.function("tf_fn_idx_scores_wmma_bf16"),
            .idx_scores_small_wmma_bf16 = try m.function("tf_fn_idx_scores_small_wmma_bf16"),
            .sparse_parts_tree = .{
                try m.function("tf_fn_sparse_parts6_tree"),
                try m.function("tf_fn_sparse_parts8_tree"),
                try m.function("tf_fn_sparse_parts12_tree"),
            },
            .sparse_lanes_tree = .{
                .{ try m.function("tf_fn_sparse_lanes6_f16_tree"), try m.function("tf_fn_sparse_lanes6_bf16_tree") },
                .{ try m.function("tf_fn_sparse_lanes8_f16_tree"), try m.function("tf_fn_sparse_lanes8_bf16_tree") },
                .{ try m.function("tf_fn_sparse_lanes12_f16_tree"), try m.function("tf_fn_sparse_lanes12_bf16_tree") },
            },
            .conv_split_tree = try m.function("tf_fn_conv_split_tree"),
            .gdn_tree = .{ try m.function("tf_fn_gdn_tree_128"), try m.function("tf_fn_gdn_tree_16") },
            .gdn_replay_tree = .{ try m.function("tf_fn_gdn_replay_tree_128"), try m.function("tf_fn_gdn_replay_tree_16") },
            .tree_kv_keep = try m.function("tf_fn_tree_kv_keep"),
            .tree_tail_keep = try m.function("tf_fn_tree_tail_keep"),
            .tree_linear_keep = try m.function("tf_fn_tree_linear_keep"),
        };
    }
};

const threads = 256;

pub fn qkRopeSlot(
    l: *const Launcher,
    src: C,
    kind: c_int,
    s_row: c_longlong,
    s_head: c_int,
    weight: CF,
    eps: f32,
    rows: c_int,
    heads: c_int,
    width: c_int,
    rotary: c_int,
    theta: f32,
    pos: CI,
    slot_ptr: CI,
    wide: F,
    cache: P,
    total: c_int,
    s: S,
) Error!void {
    if (width > 512) return util.invalid("qkRopeSlot");
    var a: Args = .{};
    inline for (.{ ad(src), kind, s_row, s_head, ad(weight), eps, rows, heads, width, rotary, theta, ad(pos), ad(slot_ptr), ad(wide), ad(cache), total }) |v| try a.add(v);
    try l.go(l.fnx_tree.qk_rope_slot, dim(cdiv(@as(i64, rows) * heads, 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn pleConvTree(
    l: *const Launcher,
    cin: C,
    weight: CF,
    gated: C,
    h: C,
    out: P,
    tree_tab: CI,
    kind: c_int,
    rows: c_int,
    width: c_int,
    taps: c_int,
    dilation: c_int,
    s: S,
) Error!void {
    var a: Args = .{};
    inline for (.{ ad(cin), ad(weight), ad(gated), ad(h), ad(out), ad(tree_tab), kind, rows, width, taps, dilation }) |v| try a.add(v);
    try l.flat(l.fnx_tree.ple_conv_tree, @as(i64, rows) * width, s, &a);
}

pub fn idxPoolTree(
    l: *const Launcher,
    raw: C,
    row_pooled: P,
    scale: CF,
    tree_tab: CI,
    pos0_ptr: CI,
    complete: CI,
    kind: c_int,
    rows: c_int,
    dims: c_int,
    ratio: c_int,
    rotary: c_int,
    theta: f32,
    eps: f32,
    extra_blocks: c_int,
    s: S,
) Error!void {
    if (rows == 0 or extra_blocks == 0) return;
    if (dims > threads) return util.invalid("idxPoolTree");
    var a: Args = .{};
    inline for (.{ ad(raw), ad(row_pooled), ad(scale), ad(tree_tab), ad(pos0_ptr), ad(complete), kind, dims, ratio, rotary, theta, eps, extra_blocks }) |v| try a.add(v);
    try l.go(l.fnx_tree.idx_pool_tree, dim(extra_blocks, rows, 1), dim(threads, 1, 1), 0, s, &a);
}

pub fn idxScoresTree(
    l: *const Launcher,
    q: CF,
    pooled: C,
    row_pooled: C,
    pos0_ptr: CI,
    complete: CI,
    scores: F,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    dims: c_int,
    blocks: c_int,
    stride: i64,
    top: c_int,
    ratio: c_int,
    extra_blocks: c_int,
    s: S,
) Error!void {
    if (blocks == 0) return;
    if (dims > threads) return util.invalid("idxScoresTree");
    var a: Args = .{};
    inline for (.{ ad(q), ad(pooled), ad(row_pooled), ad(pos0_ptr), ad(complete), ad(scores), kind, rows, heads, dims, blocks, stride, top, ratio, extra_blocks }) |v| try a.add(v);
    const tile = wmma.fp32Tile(@import("../kernels.zig").arch, kind, heads, dims, blocks);
    try l.go(l.fnx_tree.idx_scores_tree, dim(cdiv(blocks, tile), cdiv(rows, 8), 1), dim(threads, 1, 1), 0, s, &a);
}

/// BF16-rounded `q` indexer block scores: dispatches WMMA on gfx11/gfx12 when eligible, else fp32 reference.
pub fn idxScoresBf16(
    l: *const Launcher,
    q: CF,
    pooled: C,
    complete: CI,
    scores: F,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    dims: c_int,
    blocks: c_int,
    stride: i64,
    top: c_int,
    s: S,
) Error!void {
    if (blocks == 0 or rows == 0) return;
    switch (wmma.plain(.{ .fuse = l.fuse, .has_wmma = l.fnx_tree.has_wmma, .kind = kind, .rows = rows, .heads = heads, .dims = dims, .q = ad(q), .pooled = ad(pooled) })) {
        .small => {
            var a: Args = .{};
            inline for (.{ ad(q), ad(pooled), @as(u64, 0), @as(u64, 0), ad(complete), ad(scores), rows, blocks, stride, top, @as(c_int, 1), @as(c_int, 0) }) |v| try a.add(v);
            return l.go(l.fnx_tree.idx_scores_small_wmma_bf16, dim(cdiv(blocks, 64), 1, 1), dim(128, 1, 1), 0, s, &a);
        },
        .tiles => {
            var a: Args = .{};
            inline for (.{ ad(q), ad(pooled), ad(complete), ad(scores), rows, blocks, stride, top }) |v| try a.add(v);
            return l.go(l.fnx_tree.idx_scores_wmma_bf16, dim(cdiv(blocks, 64), cdiv(rows, 64), 1), dim(256, 1, 1), 0, s, &a);
        },
        .fp32 => return l.fn_idx_scores(q, pooled, complete, scores, kind, rows, heads, dims, blocks, stride, top, s),
    }
}

/// BF16-rounded `q` tree-decode indexer block scores: dispatches WMMA small-row path on gfx11/gfx12 when eligible.
pub fn idxScoresTreeBf16(
    l: *const Launcher,
    q: CF,
    pooled: C,
    row_pooled: C,
    pos0_ptr: CI,
    complete: CI,
    scores: F,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    dims: c_int,
    blocks: c_int,
    stride: i64,
    top: c_int,
    ratio: c_int,
    extra_blocks: c_int,
    s: S,
) Error!void {
    if (blocks == 0 or rows == 0) return;
    const call: wmma.Call = .{ .fuse = l.fuse, .has_wmma = l.fnx_tree.has_wmma, .kind = kind, .rows = rows, .heads = heads, .dims = dims, .q = ad(q), .pooled = ad(pooled), .row_pooled = ad(row_pooled), .ratio = ratio };
    if (wmma.tree(call) == .small) {
        var a: Args = .{};
        inline for (.{ ad(q), ad(pooled), ad(row_pooled), ad(pos0_ptr), ad(complete), ad(scores), rows, blocks, stride, top, ratio, extra_blocks }) |v| try a.add(v);
        return l.go(l.fnx_tree.idx_scores_small_wmma_bf16, dim(cdiv(blocks, 64), 1, 1), dim(128, 1, 1), 0, s, &a);
    }
    return idxScoresTree(l, q, pooled, row_pooled, pos0_ptr, complete, scores, kind, rows, heads, dims, blocks, stride, top, ratio, extra_blocks, s);
}

fn sparseBucket(heads: c_int, kv_heads: c_int) usize {
    const group = @divExact(heads, kv_heads);
    return if (group <= 6) 0 else if (group <= 8) 1 else 2;
}

pub fn sparseAttentionTree(
    l: *const Launcher,
    q: CF,
    k: C,
    v: C,
    cache_kind: c_int,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    parts_o: F,
    parts_ms: F,
    out: F,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    parts: c_int,
    tree_tab: CI,
    t_base_ptr: CI,
    s: S,
) Error!void {
    if (dims > 256 or @rem(heads, kv_heads) != 0 or @divExact(heads, kv_heads) > 12) return util.invalid("sparseAttentionTree");
    const wide = sparseBucket(heads, kv_heads);
    const aligned = ((ad(q) | ad(k) | ad(v) | ad(parts_o)) & 15) == 0;
    if ((cache_kind == 1 or cache_kind == 2) and dims > 0 and @rem(dims, 8) == 0 and aligned) {
        var c: Args = .{};
        inline for (.{ ad(q), ad(k), ad(v), ad(ids), id_stride, ad(count), ad(sparse), ad(parts_o), ad(parts_ms), heads, kv_heads, dims, cap, scale, parts, ad(tree_tab), ad(t_base_ptr) }) |x| try c.add(x);
        const kind: usize = @intCast(cache_kind - 1);
        const block_threads: u32 = if (wide == 2) 128 else 64;
        try l.go(l.fnx_tree.sparse_lanes_tree[wide][kind], dim(kv_heads, rows, parts), dim(block_threads, 1, 1), 0, s, &c);
    } else {
        var a: Args = .{};
        inline for (.{ ad(q), ad(k), ad(v), cache_kind, ad(ids), id_stride, ad(count), ad(sparse), ad(parts_o), ad(parts_ms), heads, kv_heads, dims, cap, scale, parts, ad(tree_tab), ad(t_base_ptr) }) |x| try a.add(x);
        try l.go(l.fnx_tree.sparse_parts_tree[wide], dim(kv_heads, rows, parts), dim(256, 1, 1), 0, s, &a);
    }
    var b: Args = .{};
    inline for (.{ ad(parts_o), ad(parts_ms), ad(out), heads, dims, parts }) |x| try b.add(x);
    try l.go(l.fnx.sparse_merge, dim(heads, rows, 1), dim(256, 1, 1), 0, s, &b);
}

pub fn convSplitTree(l: *const Launcher, c: TreeConvArgs, s: S) Error!void {
    if (c.kernel < 1 or c.kernel > 8 or c.rows < 1 or c.rows > 16) return util.invalid("convSplitTree");
    if (c.norm != 0 and (c.norm != 128 or @rem(c.kw, 128) != 0)) return util.invalid("convSplitTree");
    var a: Args = .{};
    try a.add(c);
    const gate_blocks = if (c.ga != 0) cdiv(c.gcount, 128) else 0;
    try l.go(l.fnx_tree.conv_split_tree, dim(cdiv(c.channels, 128) + gate_blocks, 1, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn gdnTree(
    l: *const Launcher,
    q: CF,
    k: CF,
    v: CF,
    gate: CF,
    beta: CF,
    state: CF,
    y: F,
    snaps: F,
    tree_tab: CI,
    length: c_int,
    key_heads: c_int,
    value_heads: c_int,
    dk: c_int,
    dv: c_int,
    s: S,
) Error!void {
    if ((dk != 16 and dk != 128) or @rem(dv, 8) != 0 or key_heads < 1 or @rem(value_heads, key_heads) != 0 or length < 1 or length > 16)
        return util.invalid("gdnTree");
    var a: Args = .{};
    inline for (.{ ad(q), ad(k), ad(v), ad(gate), ad(beta), ad(state), ad(y), ad(snaps), ad(tree_tab), length, key_heads, value_heads, dv }) |x| try a.add(x);
    const wide: usize = if (dk == 128) 0 else 1;
    try l.go(l.fnx_tree.gdn_tree[wide], dim(@divExact(dv, 8), value_heads, 1), dim(32, 8, 1), 0, s, &a);
}

pub fn treeKvKeep(
    l: *const Launcher,
    mem_base: P,
    sparse_count: c_int,
    sparse_bytes: i64,
    kv_bytes: i64,
    kv_heads: c_int,
    head_dim: c_int,
    index_dim: c_int,
    cap: i64,
    pos0: c_int,
    path: TreePath,
    s: S,
) Error!void {
    if (sparse_count == 0 or path.len <= 1) return;
    const width = @max(kv_heads * head_dim, index_dim);
    var a: Args = .{};
    inline for (.{ ad(mem_base), sparse_bytes, kv_bytes, kv_heads, head_dim, index_dim, cap, pos0, path }) |x| try a.add(x);
    try l.go(l.fnx_tree.tree_kv_keep, dim(cdiv(width, 256), sparse_count, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn treeTailKeep(
    l: *const Launcher,
    cin: C,
    tail_dst: P,
    tail_rows: c_int,
    width: c_int,
    path: TreePath,
    s: S,
) Error!void {
    if (tail_rows == 0 or width == 0) return;
    var a: Args = .{};
    inline for (.{ ad(cin), ad(tail_dst), tail_rows, width, path }) |x| try a.add(x);
    try l.go(l.fnx_tree.tree_tail_keep, dim(cdiv(width, 256), tail_rows, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn gdnReplayTree(
    l: *const Launcher,
    mem_linear_base: P,
    kept_base: C,
    kept_stride_bytes: i64,
    conv_bytes: i64,
    state_bytes: i64,
    room: c_int,
    key_heads: c_int,
    value_heads: c_int,
    dk: c_int,
    dv: c_int,
    linear_count: c_int,
    path: TreePath,
    s: S,
) Error!void {
    if (linear_count == 0) return;
    if ((dk != 16 and dk != 128) or @rem(dv, 8) != 0 or key_heads < 1 or @rem(value_heads, key_heads) != 0)
        return util.invalid("gdnReplayTree");
    var a: Args = .{};
    inline for (.{ ad(mem_linear_base), ad(kept_base), kept_stride_bytes, conv_bytes, state_bytes, room, key_heads, value_heads, dv, path }) |x| try a.add(x);
    const wide: usize = if (dk == 128) 0 else 1;
    try l.go(l.fnx_tree.gdn_replay_tree[wide], dim(@divExact(dv, 8), value_heads, linear_count), dim(32, 8, 1), 0, s, &a);
}

pub fn treeLinearKeep(
    l: *const Launcher,
    mem_linear_base: P,
    window_base: C,
    linear_count: c_int,
    max_window: c_int,
    conv_words: i64,
    state_words: i64,
    last: c_int,
    copy_state: c_int,
    s: S,
) Error!void {
    if (linear_count == 0) return;
    const words = if (copy_state != 0) @max(conv_words, @divTrunc(state_words + 3, 4)) else conv_words;
    const blocks = @min(@as(c_int, 256), @max(@as(c_int, 1), cdiv(words, 256)));
    var a: Args = .{};
    inline for (.{ ad(mem_linear_base), ad(window_base), linear_count, max_window, conv_words, state_words, last, copy_state }) |x| try a.add(x);
    try l.go(l.fnx_tree.tree_linear_keep, dim(blocks, linear_count, 1), dim(256, 1, 1), 0, s, &a);
}

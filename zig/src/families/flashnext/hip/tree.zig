//! Flash Next HIP tree-speculative verification and non-prefix keep helpers.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const ngram = @import("ngram.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;

/// Int32 entries per row in the device tree table: [parent (-1 at root), depth, needs_snap, anc[0..15]].
pub const stride = 19;
pub const anc_off = 3;
const parts = 16;

/// Builds `[n][19]i32` ancestor table from `parents` (null: linear chain `parent[r] = r - 1`).
pub fn buildTable(parents: ?[]const i32, n: usize, out: [][stride]i32) !void {
    if (n == 0 or n > cache.max_window or out.len < n) return error.WindowTooWide;
    if (parents) |ps| if (ps.len != n or ps[0] != -1) return error.BadTree;
    for (0..n) |r| {
        @memset(&out[r], 0);
        if (r == 0) {
            out[0][0] = -1;
            out[0][1] = 0;
            out[0][anc_off] = 0;
            continue;
        }
        const p: i32 = if (parents) |ps| ps[r] else @as(i32, @intCast(r)) - 1;
        if (p < 0 or p >= @as(i32, @intCast(r))) return error.BadTree;
        const pu: usize = @intCast(p);
        const depth: usize = @intCast(out[pu][1] + 1);
        if (depth >= 16) return error.BadTree;
        out[r][0] = p;
        out[r][1] = @intCast(depth);
        for (0..depth) |d| out[r][anc_off + d] = out[pu][anc_off + d];
        out[r][anc_off + depth] = @intCast(r);
        if (r >= pu + 2) out[pu][2] = 1;
    }
}

/// Validates a kept `path` against `parents` (null: chain) and returns whether `path` is a contiguous prefix `0..k-1`.
pub fn validatePath(parents: ?[]const i32, rows: usize, path: []const u32) !bool {
    if (path.len == 0 or path.len > rows or path[0] != 0) return error.BadKeep;
    var prefix = true;
    for (path, 0..) |r, i| {
        if (r >= rows) return error.BadKeep;
        if (r != i) prefix = false;
        if (i > 0) {
            if (r <= path[i - 1]) return error.BadKeep;
            const expected: i32 = @intCast(path[i - 1]);
            const actual: i32 = if (parents) |ps| ps[r] else @as(i32, @intCast(r)) - 1;
            if (actual != expected) return error.BadKeep;
        }
    }
    return prefix;
}

/// Whether any segment in `segs` carries tree parents.
pub fn anyTree(segs: []const forward.Seg) bool {
    for (segs) |g| if (g.parents != null) return true;
    return false;
}

/// Stages per-row positions (depth-based RoPE), distinct write slots, ends, complete blocks, tree table, and n-grams.
pub fn stageSegment(
    d: model.Dims,
    hasher: *const ngram.Hasher,
    g: forward.Seg,
    all_snaps: bool,
    pos_out: []i32,
    slot_out: []i32,
    ends_out: []i32,
    complete_out: []i32,
    tree_out: [][stride]i32,
    hashed_out: [][ngram.heads]u32,
) !void {
    const n = g.tokens.len;
    try buildTable(g.parents, n, tree_out[0..n]);
    if (all_snaps) for (0..n) |r| {
        tree_out[r][2] = 1;
    };
    for (0..n) |r| {
        const depth: usize = @intCast(tree_out[r][1]);
        pos_out[r] = @intCast(g.pos + depth);
        slot_out[r] = @intCast(g.pos + r);
        ends_out[r] = @intCast(g.pos + depth + 1);
        complete_out[r] = @intCast((g.pos + depth + 1) / d.index_ratio);
    }
    if (g.parents) |ps| {
        hasher.idsTree(g.c.history, g.tokens, ps, hashed_out[0..n]);
    } else {
        hasher.ids(g.c.history, g.tokens, hashed_out[0..n]);
    }
}

/// Tree Gated DeltaNet over every segment: ancestor Conv1D + snapshots, parent-reloading GDN + snapshots, gated norm.
pub fn linear(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    x: Tensor,
    rows: usize,
    dev_tree: u64,
) !Tensor {
    const d = m.dims;
    const ch = d.convWidth();
    const kw = d.key_heads * d.key_dim;
    const vw = d.value_heads * d.value_dim;
    var outs: [4]Tensor = undefined;
    if (!try o.projectGroup(x, &.{ l.qkv, l.z, l.a, l.b }, rows, &outs)) {
        if (!try o.projectGroup(x, &.{ l.qkv, l.z }, rows, outs[0..2])) {
            outs[0] = try o.project(x, l.qkv, rows, false);
            outs[1] = try o.project(x, l.z, rows, false);
        }
        outs[2] = try o.project(x, l.a, rows, false);
        outs[3] = try o.project(x, l.b, rows, false);
    }
    const qkv, const z, const a, const b = outs;
    const q = try o.arena.of(f32, rows * kw);
    const use_plan = m.gdn != null;
    const k_arena = if (!use_plan) try o.arena.of(f32, rows * kw) else 0;
    const v_arena = if (!use_plan) try o.arena.of(f32, rows * vw) else 0;
    const g_arena = if (!use_plan) try o.arena.of(f32, rows * d.value_heads) else 0;
    const b_arena = if (!use_plan) try o.arena.of(f32, rows * d.value_heads) else 0;
    const y = try o.arena.of(f32, rows * vw);
    var off: usize = 0;
    for (segs) |g| {
        const n = g.tokens.len;
        const at_tree = dev_tree + off * stride * 4;
        const snap = g.c.snapshot(index, 0);
        const live = g.c.linearAt(index);
        const kept: @import("gdn_replay.zig").Plan.Kept = if (m.gdn) |slots| (slots.planFor(g.c.id) orelse return error.CachesNotPlanned).keptTreeOf(g.c.slot[index]) else .{
            .k = k_arena + off * kw * 4,
            .v = v_arena + off * vw * 4,
            .gate = g_arena + off * d.value_heads * 4,
            .beta = b_arena + off * d.value_heads * 4,
        };
        try o.l.fn_conv_split_tree(.{
            .x = forward.at(qkv, off * ch).ptr,
            .kind = @backingInt(m.act),
            .weight = l.conv,
            .state = live.conv,
            .states = snap.conv,
            .qn = q + off * kw * 4,
            .kn = kept.k,
            .v = kept.v,
            .tree_tab = at_tree,
            .channels = @intCast(ch),
            .kernel = @intCast(d.conv),
            .rows = @intCast(n),
            .kw = @intCast(kw),
            .vw = @intCast(vw),
            .qw = m.qk.q,
            .kw_w = m.qk.k,
            .eps = m.qk.eps,
            .norm = 128,
            .ga = forward.at(a, off * d.value_heads).ptr,
            .gb = forward.at(b, off * d.value_heads).ptr,
            .a_log = l.a_log,
            .dt_bias = l.dt_bias,
            .gate = kept.gate,
            .beta = kept.beta,
            .gcount = @intCast(n * d.value_heads),
            .heads = @intCast(d.value_heads),
        }, o.stream);
        try o.l.fn_gdn_tree(
            @ptrFromInt(q + off * kw * 4),
            @ptrFromInt(kept.k),
            @ptrFromInt(kept.v),
            @ptrFromInt(kept.gate),
            @ptrFromInt(kept.beta),
            @ptrFromInt(live.state),
            @ptrFromInt(y + off * vw * 4),
            @ptrFromInt(snap.state),
            @ptrFromInt(at_tree),
            @intCast(n),
            @intCast(d.key_heads),
            @intCast(d.value_heads),
            @intCast(d.key_dim),
            @intCast(d.value_dim),
            o.stream,
        );
        off += n;
    }
    const out = try take(o, m.act, rows * vw);
    try o.gnormOut(y, l.norm, z, out, rows * d.value_heads, d.value_dim, d.eps, d.gate);
    return o.project(out, l.out, rows, l.out.partial);
}

/// Tree sparse attention: depth RoPE, distinct KV/raw write slots, per-row new-block pooling, ancestor key remap.
pub fn sparse(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    segs: []const forward.Seg,
    layer: usize,
    x: Tensor,
    rows: usize,
    in: forward.Inputs,
) !Tensor {
    const hd = d.head_dim;
    const di = d.index_dim;
    const width = (d.index_heads + 1) * di;
    const kind = @backingInt(m.act);
    var outs: [4]Tensor = undefined;
    if (!try o.projectGroup(x, &.{ s.q, s.k, s.v, s.index }, rows, &outs)) {
        for (&outs, [_]model.Projection{ s.q, s.k, s.v, s.index }) |*t, p| t.* = try o.project(x, p, rows, false);
    }
    const qg, const keys, const values, const idx = outs;
    const q32 = try o.arena.of(f32, rows * d.heads * hd);
    try o.qkRope(qg, d.heads * 2 * hd, 2 * hd, s.q_norm, d.eps, rows, d.heads, hd, d.rotary, d.theta, in.pos, q32, null, 0);
    const iq = try o.arena.of(f32, rows * d.index_heads * di);
    try o.qkRope(idx, width, di, s.iq_norm, d.eps, rows, d.index_heads, di, d.rotary, d.theta, in.pos, iq, null, 0);
    const att = try o.arena.of(f32, rows * d.heads * hd);
    const extra_blocks = (cache.max_window + d.index_ratio - 1) / d.index_ratio;
    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
    var off: usize = 0;
    for (segs) |g| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const n = g.tokens.len;
        const kv = g.c.sparse(layer);
        const cap = g.c.layout.cap;
        const at_pos = in.pos + off * 4;
        const at_slot = in.slot + off * 4;
        const at_tree = in.tree + off * stride * 4;
        const at_ends = in.ends + off * 4;
        const at_complete = in.complete + off * 4;
        try o.l.fn_qk_rope_slot(
            @ptrFromInt(forward.at(keys, off * d.kv_heads * hd).ptr),
            kind,
            @intCast(d.kv_heads * hd),
            @intCast(hd),
            @ptrFromInt(s.k_norm),
            d.eps,
            @intCast(n),
            @intCast(d.kv_heads),
            @intCast(hd),
            @intCast(d.rotary),
            d.theta,
            @ptrFromInt(at_pos),
            @ptrFromInt(at_slot),
            null,
            @ptrFromInt(kv.k),
            @intCast(cap),
            o.stream,
        );
        try o.kvWriteAt(forward.at(values, off * d.kv_heads * hd), kv.v, n, d.kv_heads, hd, cap, at_slot);
        const raw = try take(o, m.act, n * di);
        try o.copyCols(forward.at(idx, off * width), width, d.index_heads * di, raw.ptr, n, di);
        try o.kvWriteAt(raw, kv.raw, n, 1, di, cap, at_slot);
        const row_pooled = try take(o, m.act, n * extra_blocks * di);
        try o.l.fn_idx_pool_tree(
            @ptrFromInt(kv.raw),
            @ptrFromInt(row_pooled.ptr),
            @ptrFromInt(s.ik_norm),
            @ptrFromInt(at_tree),
            @ptrFromInt(at_pos),
            @ptrFromInt(at_complete),
            kind,
            @intCast(n),
            @intCast(di),
            @intCast(d.index_ratio),
            @intCast(d.rotary),
            d.theta,
            d.eps,
            @intCast(extra_blocks),
            o.stream,
        );
        const nb = in.bound;
        const scores = try o.arena.of(f32, n * nb);
        try o.l.fn_idx_scores_tree_bf16(
            @ptrFromInt(iq + off * d.index_heads * di * 4),
            @ptrFromInt(kv.pooled),
            @ptrFromInt(row_pooled.ptr),
            @ptrFromInt(at_pos),
            @ptrFromInt(at_complete),
            @ptrFromInt(scores),
            kind,
            @intCast(n),
            @intCast(d.index_heads),
            @intCast(di),
            @intCast(nb),
            @intCast(nb),
            @intCast(d.index_top),
            @intCast(d.index_ratio),
            @intCast(extra_blocks),
            o.stream,
        );
        const list = try o.arena.of(i32, n * key_stride);
        const counts = try o.arena.of(i32, n);
        const flags = try o.arena.of(i32, n);
        try o.l.fn_idx_select(
            @ptrFromInt(scores),
            @intCast(nb),
            @ptrFromInt(at_complete),
            @ptrFromInt(at_ends),
            @ptrFromInt(list),
            @intCast(key_stride),
            @ptrFromInt(counts),
            @ptrFromInt(flags),
            @intCast(n),
            @intCast(d.index_top),
            @intCast(d.index_ratio),
            o.stream,
        );
        const po = try o.arena.of(f32, n * d.heads * parts * hd);
        const pm = try o.arena.of(f32, n * d.heads * parts * 2);
        try o.l.fn_sparse_attention_tree(
            @ptrFromInt(q32 + off * d.heads * hd * 4),
            @ptrFromInt(kv.k),
            @ptrFromInt(kv.v),
            kind,
            @ptrFromInt(list),
            @intCast(key_stride),
            @ptrFromInt(counts),
            @ptrFromInt(flags),
            @ptrFromInt(po),
            @ptrFromInt(pm),
            @ptrFromInt(att + off * d.heads * hd * 4),
            @intCast(n),
            @intCast(d.heads),
            @intCast(d.kv_heads),
            @intCast(hd),
            @intCast(cap),
            scale,
            parts,
            @ptrFromInt(at_tree),
            @ptrFromInt(at_pos),
            o.stream,
        );
        off += n;
    }
    const gated = try take(o, m.act, rows * d.heads * hd);
    try o.attnGate(att, qg, gated, rows, d.heads, hd, true);
    return o.project(gated, s.o, rows, s.o.partial);
}

/// Keeps an arbitrary tree `path` of rows: compacts linear snapshots, sparse KV/raw, pooled blocks, and PLE tail.
pub fn keepTree(e: anytype, c: *cache.Caches, tokens: []const u32, path: []const u32, is_prefix: bool) !void {
    const l = c.layout;
    const m = &e.weights.model;
    const d = m.dims;
    const s = e.stream.handle;
    const tp = try hip.Launcher.FnTreePath.from(path);
    const last: c_int = @intCast(path[path.len - 1]);
    // 1. Linear layers: copy conv tail from `last`, and replay GDN along `path` (or snapshot copy fallback).
    const sparse_total = l.sparse * (2 * l.kv_bytes + l.raw_bytes + l.pooled_bytes);
    const plan = if (m.gdn) |slots| slots.planFor(c.id) else null;
    try e.lib.fn_tree_linear_keep(
        @ptrFromInt(c.mem.base() + sparse_total),
        @ptrFromInt(c.window.base()),
        @intCast(l.linear),
        @intCast(cache.max_window),
        @intCast(l.conv_bytes / 4),
        @intCast(l.state_bytes / 4),
        last,
        if (plan != null) 0 else 1,
        s,
    );
    if (plan) |p| {
        try e.lib.fn_gdn_replay_tree(
            @ptrFromInt(c.mem.base() + sparse_total),
            @ptrFromInt(p.kept.base()),
            @intCast(p.kept_stride),
            @intCast(l.conv_bytes),
            @intCast(l.state_bytes),
            @intCast(p.room),
            @intCast(d.key_heads),
            @intCast(d.value_heads),
            @intCast(d.key_dim),
            @intCast(d.value_dim),
            @intCast(l.linear),
            tp,
            s,
        );
    }
    // 2. Sparse layers: compact k/v/raw along non-prefix paths, then pool any newly completed blocks.
    if (!is_prefix and path.len > 1) {
        const sparse_bytes = 2 * l.kv_bytes + l.raw_bytes + l.pooled_bytes;
        try e.lib.fn_tree_kv_keep(
            @ptrFromInt(c.mem.base()),
            @intCast(l.sparse),
            @intCast(sparse_bytes),
            @intCast(l.kv_bytes),
            @intCast(l.kv_heads),
            @intCast(l.head_dim),
            @intCast(l.index_dim),
            @intCast(l.cap),
            @intCast(c.len),
            tp,
            s,
        );
    }
    const old_blocks = c.len / d.index_ratio;
    const new_blocks = (c.len + path.len) / d.index_ratio;
    if (new_blocks > old_blocks) {
        const kind = @backingInt(m.act);
        for (m.layers, 0..) |layer, i| switch (layer.mixer) {
            .sparse => |sp| {
                const kv = c.sparse(i);
                try e.lib.fn_idx_pool(
                    @ptrFromInt(kv.raw),
                    @ptrFromInt(kv.pooled + old_blocks * d.index_dim * m.act.size()),
                    @ptrFromInt(sp.ik_norm),
                    kind,
                    @intCast(old_blocks),
                    @intCast(new_blocks - old_blocks),
                    @intCast(d.index_dim),
                    @intCast(d.index_ratio),
                    @intCast(d.rotary),
                    d.theta,
                    d.eps,
                    s,
                );
            },
            .linear => {},
        };
    }
    // 3. PLE n-gram conv tail compacted from `cin` along `path`.
    try e.lib.fn_tree_tail_keep(
        @ptrFromInt(c.cin.base()),
        @ptrFromInt(c.tail()),
        @intCast(l.tail_rows),
        @intCast(d.wide()),
        tp,
        s,
    );
    c.history = ngram.afterPath(c.history, tokens, path);
    c.len += path.len;
    c.pooled = new_blocks;
}

test "buildTable encodes parent, depth, and ancestor path for branched trees and rejects invalid parents" {
    var tab: [8][stride]i32 = undefined;
    // Tree: 0 -> 1 -> 2, 0 -> 3 -> 4, 1 -> 5
    const parents = [_]i32{ -1, 0, 1, 0, 3, 1 };
    try buildTable(&parents, 6, &tab);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, 0 }, tab[0][0..4]);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 0, 0, 1, 2 }, tab[2][0..6]);
    try std.testing.expectEqualSlices(i32, &.{ 3, 2, 0, 0, 3, 4 }, tab[4][0..6]);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 0, 0, 1, 5 }, tab[5][0..6]);
    try std.testing.expectEqual(@as(i32, 1), tab[1][2]); // row 5 has parent 1 (>= 1 + 2)
    try std.testing.expectEqual(@as(i32, 0), tab[3][2]); // only child of 3 is row 4 (consecutive)
    try std.testing.expectError(error.BadTree, buildTable(&.{ 0, 0 }, 2, &tab));
    try std.testing.expectError(error.BadTree, buildTable(&.{ -1, 1 }, 2, &tab));
}

test "validatePath enforces root-anchored parent-following strictly ascending paths" {
    const parents = [_]i32{ -1, 0, 1, 0, 3, 1 };
    try std.testing.expect(try validatePath(&parents, 6, &.{ 0, 1, 2 }));
    try std.testing.expect(!try validatePath(&parents, 6, &.{ 0, 3, 4 }));
    try std.testing.expect(!try validatePath(&parents, 6, &.{ 0, 1, 5 }));
    try std.testing.expectError(error.BadKeep, validatePath(&parents, 6, &.{ 0, 4 }));
    try std.testing.expectError(error.BadKeep, validatePath(&parents, 6, &.{1}));
    try std.testing.expectError(error.BadKeep, validatePath(&parents, 6, &.{}));
}

test "ngram.idsTree matches linear ids along every tree branch and afterPath updates history" {
    const config = @import("../config.zig");
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const h = try ngram.Hasher.init(&c);
    const history = [2]i64{ 11, 248044 };
    const tokens = [_]u32{ 5, 77, 90000, 248044, 3, 12 };
    const parents = [_]i32{ -1, 0, 1, 0, 3, 1 };
    var tree_ids: [6][ngram.heads]u32 = undefined;
    h.idsTree(history, &tokens, &parents, &tree_ids);

    // Branch 0 -> 3 -> 4 must match linear hashing of [5, 248044, 3].
    var b1: [3][ngram.heads]u32 = undefined;
    h.ids(history, &.{ 5, 248044, 3 }, &b1);
    try std.testing.expectEqualSlices(u32, &b1[0], &tree_ids[0]);
    try std.testing.expectEqualSlices(u32, &b1[1], &tree_ids[3]);
    try std.testing.expectEqualSlices(u32, &b1[2], &tree_ids[4]);

    // Branch 0 -> 1 -> 5 must match linear hashing of [5, 77, 12].
    var b2: [3][ngram.heads]u32 = undefined;
    h.ids(history, &.{ 5, 77, 12 }, &b2);
    try std.testing.expectEqualSlices(u32, &b2[2], &tree_ids[5]);

    try std.testing.expectEqual([2]i64{ 248044, 3 }, ngram.afterPath(history, &tokens, &.{ 0, 3, 4 }));
    try std.testing.expectEqual([2]i64{ 77, 12 }, ngram.afterPath(history, &tokens, &.{ 0, 1, 5 }));
}

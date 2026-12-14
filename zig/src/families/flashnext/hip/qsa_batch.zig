//! Batched multi-stream (C=2..64) and fused single-stream gfx12 QSA decode/verify (2 launches/layer).
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const forward = @import("forward.zig");
const mixers = @import("mixers.zig");

const fnx_dec = hip.launches.flashnext_decode;
const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;
const receiving_main_qualified = false;

/// Adaptive split-K parts across concurrent rows and KV heads (keeps ~64 WGs across R9700 CUs).
pub fn adaptiveParts(rows: usize, kv_heads: usize) usize {
    return @max(1, @min(16, 64 / @max(1, rows * kv_heads)));
}

/// True when all segments are non-tree decode streams eligible for gfx12 batched QSA.
pub fn canBatch(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    segs: []const forward.Seg,
    rows: usize,
    staged: ?mixers.Rows,
) bool {
    const st = staged orelse return false;
    if (st.sparse_slots == 0 or !o.window or !o.l.fuse or !o.l.dense.wmma12) return false;
    if (segs.len < 2 or rows > mixers.slice_rows) return false;
    if (m.act != .bf16) return false;
    if (d.head_dim != 256 or d.index_dim != 128 or d.rotary != 64 or d.index_heads != 4) return false;
    if (d.heads != d.kv_heads * 8 or o.l.fnx_dec.flags == 0) return false;
    if (rows * d.kv_heads > fnx_dec.Fns.flags_cap) return false;
    for (segs) |g| if (!forward.qsaBatchSeg(d, g)) return false;
    return true;
}

/// Fused prep + indexer scores + select, then gated VREG1 attention: 2 launches for all `rows`; false if not its shape.
fn runFused(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    qg: Tensor,
    keys: Tensor,
    values: Tensor,
    idx: Tensor,
    rows: usize,
    dev_pos: u64,
    staged: mixers.Rows,
    q32: u64,
    gated: Tensor,
) !bool {
    if (m.idx_work == 0 or staged.bound <= d.index_top or d.index_top != 512 or d.index_ratio != 4) return false;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const hd = d.head_dim;
    const nb = staged.bound;
    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const parts = adaptiveParts(rows, d.kv_heads);
    const scores = try o.arena.of(f32, rows * nb);
    const list = try o.arena.of(i32, rows * key_stride);
    const counts = try o.arena.of(i32, rows);
    const flags = try o.arena.of(i32, rows);
    const po = try o.arena.of(f32, rows * d.heads * parts * hd);
    const pm = try o.arena.of(f32, rows * d.heads * parts * 2);
    try fnx_dec.sparsePrepIdxSelBf16(o.l, .{
        .qg = qg.ptr,
        .keys = keys.ptr,
        .values = values.ptr,
        .idx = idx.ptr,
        .q_norm = s.q_norm,
        .k_norm = s.k_norm,
        .iq_norm = s.iq_norm,
        .ik_norm = s.ik_norm,
        .pos = dev_pos,
        .complete = staged.complete,
        .ends = staged.ends,
        .q32 = q32,
        .scores = scores,
        .work = m.idx_work,
        .keys_out = list,
        .count_out = counts,
        .sparse_out = flags,
        .score_stride = @intCast(nb),
        .key_stride = @intCast(key_stride),
        .rows = @intCast(rows),
        .heads = @intCast(d.heads),
        .kv_heads = @intCast(d.kv_heads),
        .do_qkv = 1,
        .theta = d.theta,
        .eps = d.eps,
        .slots = staged.sparse_slots,
    }, nb, o.stream);
    try fnx_dec.sparseAttentionGatedBatch(
        o.l,
        @ptrFromInt(q32),
        staged.sparse_slots,
        @backingInt(m.act),
        @ptrFromInt(list),
        @intCast(key_stride),
        @ptrFromInt(counts),
        @ptrFromInt(flags),
        @ptrFromInt(po),
        @ptrFromInt(pm),
        @ptrFromInt(qg.ptr),
        @ptrFromInt(gated.ptr),
        @intCast(rows),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd)))),
        @intCast(parts),
        o.stream,
    );
    return true;
}

/// Runs prep, indexer scores, indexer select, and gated VREG1 attention across all `rows` in 2 launches, or 4-6.
pub fn runBatch(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    qg: Tensor,
    keys: Tensor,
    values: Tensor,
    idx: Tensor,
    rows: usize,
    dev_pos: u64,
    staged: mixers.Rows,
) !Tensor {
    const hd = d.head_dim;
    const di = d.index_dim;
    const q32 = try o.arena.of(f32, rows * d.heads * hd);
    const iq = try o.arena.of(f32, rows * d.index_heads * di);
    const gated = try take(o, m.act, rows * d.heads * hd);
    if (try runFused(o, m, d, s, qg, keys, values, idx, rows, dev_pos, staged, q32, gated)) return gated;

    try fnx_dec.sparsePrepBatch(
        o.l,
        @ptrFromInt(qg.ptr),
        @ptrFromInt(keys.ptr),
        @ptrFromInt(values.ptr),
        @ptrFromInt(idx.ptr),
        @ptrFromInt(s.q_norm),
        @ptrFromInt(s.k_norm),
        @ptrFromInt(s.iq_norm),
        @ptrFromInt(s.ik_norm),
        @ptrFromInt(dev_pos),
        @ptrFromInt(q32),
        @ptrFromInt(iq),
        staged.sparse_slots,
        @backingInt(m.act),
        @intCast(rows),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @intCast(d.index_heads),
        @intCast(d.index_ratio),
        d.theta,
        d.eps,
        o.stream,
    );

    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    var ids: ?u64 = null;
    var sparse_flags: ?u64 = null;
    var count = staged.ends;
    if (staged.bound > d.index_top) {
        const nb = staged.bound;
        const scores = try o.arena.of(f32, rows * nb);
        try fnx_dec.idxScoresBatchBf16(
            o.l,
            @ptrFromInt(iq),
            staged.sparse_slots,
            @ptrFromInt(staged.complete),
            @ptrFromInt(scores),
            @intCast(rows),
            @intCast(nb),
            @intCast(nb),
            @intCast(d.index_top),
            o.stream,
        );
        const list = try o.arena.of(i32, rows * key_stride);
        const counts = try o.arena.of(i32, rows);
        const flags = try o.arena.of(i32, rows);
        try fnx_dec.idxSelectWork(
            o.l,
            @ptrFromInt(scores),
            @intCast(nb),
            @ptrFromInt(staged.complete),
            @ptrFromInt(staged.ends),
            @ptrFromInt(list),
            @intCast(key_stride),
            @ptrFromInt(counts),
            @ptrFromInt(flags),
            @intCast(rows),
            @intCast(d.index_top),
            @intCast(d.index_ratio),
            if (m.idx_work != 0) @ptrFromInt(m.idx_work) else null,
            @intCast(nb),
            o.stream,
        );
        ids = list;
        sparse_flags = flags;
        count = counts;
    }

    const parts = adaptiveParts(rows, d.kv_heads);
    const po = try o.arena.of(f32, rows * d.heads * parts * hd);
    const pm = try o.arena.of(f32, rows * d.heads * parts * 2);
    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
    try fnx_dec.sparseAttentionGatedBatch(
        o.l,
        @ptrFromInt(q32),
        staged.sparse_slots,
        @backingInt(m.act),
        if (ids) |i| @ptrFromInt(i) else null,
        @intCast(key_stride),
        @ptrFromInt(count),
        if (sparse_flags) |f| @ptrFromInt(f) else null,
        @ptrFromInt(po),
        @ptrFromInt(pm),
        @ptrFromInt(qg.ptr),
        @ptrFromInt(gated.ptr),
        @intCast(rows),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        scale,
        @intCast(parts),
        o.stream,
    );
    return gated;
}

/// True when a single-stream window qualifies for 2-launch fused QSA prep+indexer+gated VREG1 attention.
pub fn canSingleFused(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    segs: []const forward.Seg,
    rows: usize,
    staged: ?mixers.Rows,
) bool {
    const st = staged orelse return false;
    if (segs.len != 1 or !o.window or !o.l.fuse or !o.l.dense.wmma12) return false;
    if (rows == 0 or rows > mixers.slice_rows or m.act != .bf16) return false;
    if (d.head_dim != 256 or d.index_dim != 128 or d.rotary != 64 or d.index_heads != 4) return false;
    if (d.heads != d.kv_heads * 8 or o.l.fnx_dec.flags == 0 or m.idx_work == 0) return false;
    if (st.bound <= d.index_top or d.index_top != 512 or d.index_ratio != 4) return false;
    if (rows * d.kv_heads > fnx_dec.Fns.flags_cap) return false;
    return forward.qsaBatchSeg(d, segs[0]);
}

/// Single-stream 2-launch fused QSA decode/verify: `sparsePrepIdxSelBf16` + `sparseAttentionGated`.
pub fn runSingleFused(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    g: forward.Seg,
    layer: usize,
    qg: Tensor,
    keys: Tensor,
    values: Tensor,
    idx: Tensor,
    rows: usize,
    dev_pos: u64,
    staged: mixers.Rows,
) !Tensor {
    const hd = d.head_dim;
    const kv = g.c.sparse(layer);
    const cap = g.c.layout.cap;
    const nb = staged.bound;
    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const q32 = try o.arena.of(f32, rows * d.heads * hd);
    const gated = try take(o, m.act, rows * d.heads * hd);
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const parts = adaptiveParts(rows, d.kv_heads);
    const scores = try o.arena.of(f32, rows * nb);
    const list = try o.arena.of(i32, rows * key_stride);
    const counts = try o.arena.of(i32, rows);
    const flags = try o.arena.of(i32, rows);
    const po = try o.arena.of(f32, rows * d.heads * parts * hd);
    const pm = try o.arena.of(f32, rows * d.heads * parts * 2);
    try fnx_dec.sparsePrepIdxSelBf16(o.l, .{
        .qg = qg.ptr,
        .keys = keys.ptr,
        .values = values.ptr,
        .idx = idx.ptr,
        .q_norm = s.q_norm,
        .k_norm = s.k_norm,
        .iq_norm = s.iq_norm,
        .ik_norm = s.ik_norm,
        .pos = dev_pos,
        .complete = staged.complete,
        .ends = staged.ends,
        .q32 = q32,
        .kv_k = kv.k,
        .kv_v = kv.v,
        .raw = kv.raw,
        .pooled = kv.pooled,
        .scores = scores,
        .work = m.idx_work,
        .keys_out = list,
        .count_out = counts,
        .sparse_out = flags,
        .score_stride = @intCast(nb),
        .key_stride = @intCast(key_stride),
        .rows = @intCast(rows),
        .heads = @intCast(d.heads),
        .kv_heads = @intCast(d.kv_heads),
        .cap = @intCast(cap),
        .raw_cap = @intCast(cap),
        .do_qkv = 1,
        .theta = d.theta,
        .eps = d.eps,
    }, nb, o.stream);
    const ok = try fnx_dec.sparseAttentionGated(
        o.l,
        @ptrFromInt(q32),
        @ptrFromInt(kv.k),
        @ptrFromInt(kv.v),
        @backingInt(m.act),
        @ptrFromInt(list),
        @intCast(key_stride),
        @ptrFromInt(counts),
        @ptrFromInt(flags),
        @ptrFromInt(po),
        @ptrFromInt(pm),
        @ptrFromInt(qg.ptr),
        @ptrFromInt(gated.ptr),
        @intCast(rows),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @intCast(hd),
        @intCast(cap),
        @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd)))),
        @intCast(parts),
        o.stream,
    );
    if (!ok) return error.BadShape;
    return gated;
}

/// Dispatches batched (C=2..64) or fused single-stream QSA decode; returns null to fall back to scalar/reference.
pub fn trySparse(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    segs: []const forward.Seg,
    layer: usize,
    qg: Tensor,
    keys: Tensor,
    values: Tensor,
    idx: Tensor,
    rows: usize,
    dev_pos: u64,
    staged: ?mixers.Rows,
) !?Tensor {
    if (!receiving_main_qualified) return null;
    if (canBatch(o, m, d, segs, rows, staged)) {
        const gated = try runBatch(o, m, d, s, qg, keys, values, idx, rows, dev_pos, staged.?);
        return try o.project(gated, s.o, rows, s.o.partial);
    }
    if (canSingleFused(o, m, d, segs, rows, staged)) {
        const gated = try runSingleFused(o, m, d, s, segs[0], layer, qg, keys, values, idx, rows, dev_pos, staged.?);
        return try o.project(gated, s.o, rows, s.o.partial);
    }
    return null;
}

/// True when multi-stream window segments qualify for bit-exact batched QSA via `sparse_lanes8_batch_bf16`.
pub fn canBatchExact(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    segs: []const forward.Seg,
    rows: usize,
    staged: ?mixers.Rows,
) bool {
    const st = staged orelse return false;
    if (st.sparse_slots == 0 or !o.window or segs.len < 2 or rows == 0 or rows > mixers.slice_rows) return false;
    if (m.act != .bf16) return false;
    if (d.head_dim != 256 or d.index_dim != 128 or d.rotary != 64 or d.index_heads != 4 or d.heads != d.kv_heads * 8) return false;
    for (segs) |g| if (!forward.qsaBatchSeg(d, g) or (g.c.mem.base() & 15) != 0) return false;
    return true;
}

/// Bit-exact batched multi-stream QSA matching receiving main `mixers.sparse` (`sparse_lanes8` + `fn_sparse_merge`).
pub fn runBatchExact(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    qg: Tensor,
    keys: Tensor,
    values: Tensor,
    idx: Tensor,
    rows: usize,
    dev_pos: u64,
    staged: mixers.Rows,
) !Tensor {
    const hd = d.head_dim;
    const di = d.index_dim;
    const q32 = try o.arena.of(f32, rows * d.heads * hd);
    const iq = try o.arena.of(f32, rows * d.index_heads * di);
    const att = try o.arena.of(f32, rows * d.heads * hd);
    try fnx_dec.sparsePrepBatch(
        o.l,
        @ptrFromInt(qg.ptr),
        @ptrFromInt(keys.ptr),
        @ptrFromInt(values.ptr),
        @ptrFromInt(idx.ptr),
        @ptrFromInt(s.q_norm),
        @ptrFromInt(s.k_norm),
        @ptrFromInt(s.iq_norm),
        @ptrFromInt(s.ik_norm),
        @ptrFromInt(dev_pos),
        @ptrFromInt(q32),
        @ptrFromInt(iq),
        staged.sparse_slots,
        @backingInt(m.act),
        @intCast(rows),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @intCast(d.index_heads),
        @intCast(d.index_ratio),
        d.theta,
        d.eps,
        o.stream,
    );
    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    var ids: ?u64 = null;
    var sparse_flags: ?u64 = null;
    var count = staged.ends;
    if (staged.bound > d.index_top) {
        const nb = staged.bound;
        const scores = try o.arena.of(f32, rows * nb);
        try fnx_dec.idxScoresBatchBf16(
            o.l,
            @ptrFromInt(iq),
            staged.sparse_slots,
            @ptrFromInt(staged.complete),
            @ptrFromInt(scores),
            @intCast(rows),
            @intCast(nb),
            @intCast(nb),
            @intCast(d.index_top),
            o.stream,
        );
        const list = try o.arena.of(i32, rows * key_stride);
        const counts = try o.arena.of(i32, rows);
        const flags = try o.arena.of(i32, rows);
        try o.l.fn_idx_select(
            @ptrFromInt(scores),
            @intCast(nb),
            @ptrFromInt(staged.complete),
            @ptrFromInt(staged.ends),
            @ptrFromInt(list),
            @intCast(key_stride),
            @ptrFromInt(counts),
            @ptrFromInt(flags),
            @intCast(rows),
            @intCast(d.index_top),
            @intCast(d.index_ratio),
            o.stream,
        );
        ids = list;
        sparse_flags = flags;
        count = counts;
    }
    const parts: usize = 16;
    const po = try o.arena.of(f32, rows * d.heads * parts * hd);
    const pm = try o.arena.of(f32, rows * d.heads * parts * 2);
    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
    try fnx_dec.sparseAttentionLanesBatchBf16(
        o.l,
        @ptrFromInt(q32),
        staged.sparse_slots,
        if (ids) |i| @ptrFromInt(i) else null,
        @intCast(key_stride),
        @ptrFromInt(count),
        if (sparse_flags) |f| @ptrFromInt(f) else null,
        @ptrFromInt(po),
        @ptrFromInt(pm),
        @ptrFromInt(att),
        @intCast(rows),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @intCast(hd),
        scale,
        @intCast(parts),
        o.stream,
    );
    const gated = try take(o, m.act, rows * d.heads * hd);
    try o.attnGate(att, qg, gated, rows, d.heads, hd, true);
    return gated;
}

/// Dispatches bit-exact slot-agnostic batched QSA (`sparse_lanes8_batch_bf16`) for multi-stream windows.
pub fn trySparseExact(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    segs: []const forward.Seg,
    qg: Tensor,
    keys: Tensor,
    values: Tensor,
    idx: Tensor,
    rows: usize,
    dev_pos: u64,
    staged: ?mixers.Rows,
) !?Tensor {
    if (!canBatchExact(o, m, d, segs, rows, staged)) return null;
    const gated = try runBatchExact(o, m, d, s, qg, keys, values, idx, rows, dev_pos, staged.?);
    return try o.project(gated, s.o, rows, s.o.partial);
}

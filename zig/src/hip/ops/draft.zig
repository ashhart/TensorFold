//! The DFlash2 drafter's ops between projections; its q, k heads go through `qkRope` into fp32 rows these read.

const t = @import("types.zig");
const Ops = @import("ops.zig").Ops;
const launches = @import("../launches/draft.zig");
const Error = t.Error;
const Tensor = t.Tensor;

pub const head = launches.head;
pub const chunk = launches.chunk;
pub const chunks = launches.chunks;
pub const most_rows = launches.most_rows;
pub const batch_max = launches.batch_max;
pub const Segment = launches.Segment;
pub const GatherBatch = launches.GatherBatch;
pub const RingPutBatch = launches.RingPutBatch;
pub const Partials = launches.Partials;
pub const Attention = launches.Attention;

fn half(x: Tensor) Error!void {
    if (x.kind.size() != 2) return error.BadShape;
}

/// out (n, width) 16-bit = a tap ring's rows (start + i) % ring_rows, each `width` 16-bit values (taps * hidden).
pub fn gatherTaps(o: Ops, ring: u64, ring_rows: usize, start: u64, n: usize, width: usize, out: u64) Error!void {
    if (width % 2 != 0) return error.BadShape;
    try launches.gather(o.l, ring, ring_rows, start, null, n, width / 2, out, o.stream);
}

/// gatherTaps of ring rows (start + rows[i]) % ring_rows: a kept path's rows in order, at most `most_rows`.
pub fn gatherRows(o: Ops, ring: u64, ring_rows: usize, start: u64, rows: []const u32, width: usize, out: u64) Error!void {
    if (width % 2 != 0 or rows.len > most_rows) return error.BadShape;
    try launches.gather(o.l, ring, ring_rows, start, rows, rows.len, width / 2, out, o.stream);
}

/// Batched contiguous tap gather of up to `batch_max` stream slices into `out` in one launch.
pub fn gatherTapsBatch(o: Ops, batch: GatherBatch, total_rows: usize, width: usize, out: u64) Error!void {
    if (width % 2 != 0) return error.BadShape;
    try launches.gatherBatch(o.l, batch, total_rows, width / 2, out, o.stream);
}

/// Batched ringPut of up to `batch_max` stream slices for one layer in one launch.
pub fn ringPutBatch(o: Ops, keys: u64, values: Tensor, batch: RingPutBatch, total_rows: usize, width: usize, ring_rows: usize) Error!void {
    try half(values);
    try launches.ringPutBatch(o.l, keys, values.ptr, @backingInt(values.kind), batch, total_rows, width, ring_rows, o.stream);
}

/// keys (fp32, from qkRope) and values of `rows` rows of `width` into a layer's rings at (pos0 + i) % ring_rows.
pub fn ringPut(o: Ops, keys: u64, values: Tensor, k_ring: u64, v_ring: u64, rows: usize, width: usize, pos0: u64, ring_rows: usize) Error!void {
    try half(values);
    try launches.ringPut(o.l, keys, values.ptr, @backingInt(values.kind), k_ring, v_ring, rows, width, pos0, ring_rows, o.stream);
}

/// out = the dynamic conv's `branch` of x with the coefficients `dyn` and fp32 `base` kernel, plus `res` when given.
pub fn dynConv(o: Ops, x: Tensor, dyn: Tensor, base: u64, res: ?Tensor, out: Tensor, rows: usize, hidden: usize, group: usize, branch: usize, block_rows: usize) Error!void {
    try half(x);
    if (dyn.kind != x.kind or out.kind != x.kind) return error.BadShape;
    if (res) |r| if (r.kind != x.kind) return error.BadShape;
    const r = if (res) |v| v.ptr else 0;
    try launches.dynConv(o.l, x.ptr, dyn.ptr, base, r, out.ptr, @backingInt(x.kind), rows, hidden, group, branch, block_rows, o.stream);
}

/// out = every stream's block rows but the first (its pending token), packed: streams * (block_rows - 1) rows.
pub fn maskRows(o: Ops, x: Tensor, out: Tensor, streams: usize, hidden: usize, block_rows: usize) Error!void {
    try half(x);
    if (out.kind != x.kind) return error.BadShape;
    try launches.maskRows(o.l, x.ptr, out.ptr, streams, hidden, block_rows, o.stream);
}

/// Whether `hidden` fits the 8-wave vectorized BF16 drafter norm and fused dyn-conv kernels.
pub const fastBf16Fits = launches.fastBf16Fits;

/// 8-wave vectorized BF16 RMSNorm for drafter rows (`hidden <= 8192, hidden % 8 == 0`).
pub fn rms(o: Ops, x: Tensor, w: u64, out: Tensor, rows: usize, hidden: usize, eps: f32) Error!void {
    if (x.kind != .bf16 or out.kind != .bf16) return error.BadShape;
    try launches.rms(o.l, x.ptr, w, out.ptr, rows, hidden, eps, o.stream);
}

/// Fused branch-1 BF16 dyn_conv (+ res -> h_out) + 8-wave RMSNorm (w -> x_out).
pub fn dynConvRms(o: Ops, x: Tensor, dyn: Tensor, base: u64, res: Tensor, w: u64, h_out: Tensor, x_out: Tensor, rows: usize, hidden: usize, group: usize, block_rows: usize, eps: f32) Error!void {
    if (x.kind != .bf16 or dyn.kind != .bf16 or res.kind != .bf16 or h_out.kind != .bf16 or x_out.kind != .bf16) return error.BadShape;
    try launches.dynConvRms(o.l, x.ptr, dyn.ptr, base, res.ptr, w, h_out.ptr, x_out.ptr, rows, hidden, group, block_rows, eps, o.stream);
}

/// Fused last-layer branch-1 dyn_conv + mask_rows + final RMSNorm (-> x_out).
pub fn dynConvMaskRms(o: Ops, x: Tensor, dyn: Tensor, base: u64, res: Tensor, w: u64, x_out: Tensor, streams: usize, hidden: usize, group: usize, block_rows: usize, eps: f32) Error!void {
    if (x.kind != .bf16 or dyn.kind != .bf16 or res.kind != .bf16 or x_out.kind != .bf16) return error.BadShape;
    try launches.dynConvMaskRms(o.l, x.ptr, dyn.ptr, base, res.ptr, w, x_out.ptr, streams, hidden, group, block_rows, eps, o.stream);
}

/// Fused Q + K head-128 RMSNorm + RoPE (BF16 -> FP32) in one launch.
pub fn qkRope(o: Ops, q: Tensor, k: Tensor, qw: u64, kw: u64, eps: f32, rows: usize, q_heads: usize, kv_heads: usize, theta: f32, pos: u64, q_out: u64, k_out: u64) Error!void {
    if (q.kind != .bf16 or k.kind != .bf16) return error.BadShape;
    try launches.qkRope(o.l, q.ptr, k.ptr, qw, kw, eps, rows, q_heads, kv_heads, theta, pos, q_out, k_out, o.stream);
}

/// out (rows, heads, 128) = q (fp32) over each row's ring window and block (kb fp32, vb); `mask` bits: block rows seen.
pub fn attention(o: Ops, q: u64, kb: u64, vb: Tensor, mask: ?u64, segments: u64, at: Attention, p: Partials, out: Tensor) Error!void {
    try half(vb);
    if (out.kind != vb.kind or !at.check(mask != null)) return error.BadShape;
    const kind = @backingInt(vb.kind);
    try launches.attention(o.l, q, kb, vb.ptr, mask orelse 0, segments, kind, at, p, out.ptr, o.stream);
}

/// In-graph DFlash2 greedy chain selector over BF16 codebooks (`topk <= 20`).
pub fn chainProbs(
    o: Ops,
    frame_ids: u64,
    top_ids: u64,
    top_vals: u64,
    hp: u64,
    pred_book: u64,
    succ_book: u64,
    streams: usize,
    block_rows: usize,
    per: usize,
    topk: usize,
    rank: usize,
    vocab: usize,
    out_ids: u64,
    out_probs: u64,
    status: u64,
) Error!void {
    try launches.chainProbs(o.l, frame_ids, top_ids, top_vals, hp, pred_book, succ_book, streams, block_rows, per, topk, rank, vocab, out_ids, out_probs, status, o.stream);
}

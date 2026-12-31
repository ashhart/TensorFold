//! The DFlash2 drafter's launches: tap gathers, key ring, dynamic conv, block attention and BF16 WMMA GEMMs.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const caps = @import("../caps.zig");
const kernels = @import("../kernels.zig");
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

/// Whether the compiled kernel image targets wave32 RDNA (false on wave64 CDNA such as gfx942).
pub const is_wave32 = if (caps.Caps.of(kernels.arch)) |c| c.wave == 32 else true;

/// The drafter's head width, keys a partial scores, partials a row (2048 window + block), and queries a partial block.
pub const head = 128;
pub const chunk = 256;
pub const chunks = 9;
pub const q_tile = 16;
/// The most rows a gather takes by value, the most block rows a mask's bits reach, and parts a batch takes at once.
pub const most_rows = 64;
pub const mask_rows = 32;
pub const batch_max = 16;

/// draft.hip's DraftRows: rows of a window by value (n 0: in order).
pub const Rows = extern struct { n: c_int = 0, rows: [most_rows]c_int = @splat(0) };

/// draft.hip's DraftSegment: a stream's drafter ring, its context's first position and the block's first position.
pub const Segment = extern struct { ring: u64, begin: i64, position: i64 };

/// draft.hip's DraftGatherItem / DraftGatherBatch.
pub const GatherItem = extern struct { ring: u64 = 0, start: i64 = 0, r: c_int = 0, out_row: c_int = 0, n: c_int = 0, pad: c_int = 0 };
pub const GatherBatch = extern struct { count: c_int = 0, pad: c_int = 0, items: [batch_max]GatherItem = @splat(.{}) };

/// draft.hip's DraftRingPutItem / DraftRingPutBatch.
pub const RingPutItem = extern struct { rk: u64 = 0, rv: u64 = 0, pos0: i64 = 0, in_row: c_int = 0, n: c_int = 0 };
pub const RingPutBatch = extern struct { count: c_int = 0, pad: c_int = 0, items: [batch_max]RingPutItem = @splat(.{}) };

/// attn_wmma.hip's DraftBf16Args: batch-invariant gfx12 BF16 WMMA GEMM arguments.
pub const Bf16GemmArgs = extern struct {
    x: u64,
    words: u64,
    out16: u64,
    m: c_int,
    n: c_int,
    k: c_int,
    pad: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(GatherItem) == 32 and @sizeOf(GatherBatch) == 8 + batch_max * 32);
    std.debug.assert(@sizeOf(RingPutItem) == 32 and @sizeOf(RingPutBatch) == 8 + batch_max * 32);
    std.debug.assert(@sizeOf(Bf16GemmArgs) == 40);
}

/// The fp32 partials of `rows` rows of `heads` heads: max and sum `chunks` a head, then the unnormalized outputs.
pub const Partials = struct {
    m: u64,
    l: u64,
    o: u64,

    pub fn bytes(rows: usize, heads: usize) usize {
        return rows * heads * chunks * (2 + head) * 4;
    }

    /// The three arrays packed in one buffer of `bytes(rows, heads)`.
    pub fn at(base: u64, rows: usize, heads: usize) Partials {
        const n = rows * heads * chunks * 4;
        return .{ .m = base, .l = base + n, .o = base + 2 * n };
    }
};

pub const Fns = struct {
    gather: Function,
    gather_batch: Function,
    ring_put: Function,
    ring_put_batch: Function,
    dyn_conv: Function,
    mask_rows: Function,
    rms: Function,
    dyn_conv_rms: Function,
    dyn_conv_mask_rms: Function,
    qk_rope: Function,
    attn_partial: Function,
    attn_merge: Function,
    bf16_gemm_16x64: Function,
    bf16_gemm_32x32_k128: Function,
    bf16_gemm_32x32_k256: Function,
    bf16_gemm_64x64: Function,
    bf16_gemm_64x64_k128: Function,
    bf16_gemm_128x64: Function,
    bf16_gemm_128x64_k128: Function,
    bf16_gemm_128x128: Function,
    bf16_gemm_16x16_wk8: Function,
    bf16_gemm_32x16_wk8: Function,
    chain_probs: Function,

    pub fn load(m: Module, wmma: Module) Error!Fns {
        return .{
            .gather = try m.function("tf_draft_gather"),
            .gather_batch = try m.function("tf_draft_gather_batch"),
            .ring_put = try m.function("tf_draft_ring_put"),
            .ring_put_batch = try m.function("tf_draft_ring_put_batch"),
            .dyn_conv = try m.function("tf_draft_dyn_conv"),
            .mask_rows = try m.function("tf_draft_mask_rows"),
            .rms = try m.function("tf_draft_rms"),
            .dyn_conv_rms = try m.function("tf_draft_dyn_conv_rms"),
            .dyn_conv_mask_rms = try m.function("tf_draft_dyn_conv_mask_rms"),
            .qk_rope = try m.function("tf_draft_qk_rope"),
            .attn_partial = try m.function("tf_draft_attn_partial"),
            .attn_merge = try m.function("tf_draft_attn_merge"),
            .bf16_gemm_16x64 = try wmma.function("tf_draft_bf16_gemm_16x64"),
            .bf16_gemm_32x32_k128 = try wmma.function("tf_draft_bf16_gemm_32x32_k128"),
            .bf16_gemm_32x32_k256 = try wmma.function("tf_draft_bf16_gemm_32x32_k256"),
            .bf16_gemm_64x64 = try wmma.function("tf_draft_bf16_gemm_64x64"),
            .bf16_gemm_64x64_k128 = try wmma.function("tf_draft_bf16_gemm_64x64_k128"),
            .bf16_gemm_128x64 = try wmma.function("tf_draft_bf16_gemm_128x64"),
            .bf16_gemm_128x64_k128 = try wmma.function("tf_draft_bf16_gemm_128x64_k128"),
            .bf16_gemm_128x128 = try wmma.function("tf_draft_bf16_gemm_128x128"),
            .bf16_gemm_16x16_wk8 = try wmma.function("tf_draft_bf16_gemm_16x16_wk8"),
            .bf16_gemm_32x16_wk8 = try wmma.function("tf_draft_bf16_gemm_32x16_wk8"),
            .chain_probs = try m.function("tf_draft_chain_probs"),
        };
    }
};

/// out rows i = ring rows (start + i) % ring_rows, or (start + rows[i]) % ring_rows; `words` 32-bit words a row.
pub fn gather(l: *const Launcher, ring: u64, ring_rows: usize, start: u64, rows: ?[]const u32, n: usize, words: usize, out: u64, s: S) Error!void {
    if (n == 0) return;
    if (ring_rows == 0 or words == 0 or start > std.math.maxInt(i64)) return invalid("draft gather");
    var picked: Rows = .{};
    if (rows) |rs| {
        if (rs.len != n or n > most_rows) return invalid("draft gather rows");
        picked.n = @intCast(n);
        for (rs, 0..) |r, i| picked.rows[i] = @intCast(r);
    }
    var a: Args = .{};
    try a.add(ring);
    try a.add(@as(c_int, @intCast(ring_rows)));
    try a.add(@as(c_longlong, @intCast(start)));
    try a.add(picked);
    try a.add(@as(c_int, @intCast(words)));
    try a.add(out);
    try l.go(l.draft.gather, dim(n, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Whether `batch` has valid slice bounds for `gatherBatch`.
pub fn gatherBatchFits(batch: GatherBatch, total_rows: usize, words: usize) bool {
    if (batch.count < 0 or batch.count > batch_max or words == 0) return false;
    for (batch.items[0..@intCast(batch.count)]) |it| {
        if (it.n < 0) return false;
        if (it.n == 0) continue;
        if (it.r <= 0 or it.start < 0 or it.out_row < 0) return false;
        const end = std.math.add(usize, @intCast(it.out_row), @intCast(it.n)) catch return false;
        if (end > total_rows) return false;
    }
    return true;
}

/// Batched contiguous tap gather over up to `batch_max` slices in one launch.
pub fn gatherBatch(l: *const Launcher, batch: GatherBatch, total_rows: usize, words: usize, out: u64, s: S) Error!void {
    if (batch.count == 0) return;
    if (!gatherBatchFits(batch, total_rows, words)) return invalid("draft gather batch");
    if (total_rows == 0) return;
    if (!is_wave32) {
        for (batch.items[0..@intCast(batch.count)]) |it| {
            if (it.n == 0) continue;
            const off = @as(u64, @intCast(it.out_row)) * @as(u64, words) * 4;
            try gather(l, it.ring, @intCast(it.r), @intCast(it.start), null, @intCast(it.n), words, out + off, s);
        }
        return;
    }
    var a: Args = .{};
    try a.add(batch);
    try a.add(@as(c_int, @intCast(words)));
    try a.add(out);
    try l.go(l.draft.gather_batch, dim(total_rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Whether `batch` has valid slice bounds for `ringPutBatch`.
pub fn ringPutBatchFits(batch: RingPutBatch, total_rows: usize, width: usize, ring_rows: usize) bool {
    if (batch.count < 0 or batch.count > batch_max or width == 0 or ring_rows == 0) return false;
    for (batch.items[0..@intCast(batch.count)]) |it| {
        if (it.n < 0) return false;
        if (it.n == 0) continue;
        if (it.pos0 < 0 or it.in_row < 0 or @as(usize, @intCast(it.n)) > ring_rows) return false;
        const end = std.math.add(usize, @intCast(it.in_row), @intCast(it.n)) catch return false;
        if (end > total_rows) return false;
    }
    return true;
}

/// Batched ring put over up to `batch_max` slices for one layer in one launch.
pub fn ringPutBatch(l: *const Launcher, keys: u64, values: u64, kind: c_int, batch: RingPutBatch, total_rows: usize, width: usize, ring_rows: usize, s: S) Error!void {
    if (batch.count == 0) return;
    if (!ringPutBatchFits(batch, total_rows, width, ring_rows)) return invalid("draft ring put batch");
    if (total_rows == 0) return;
    if (!is_wave32) {
        for (batch.items[0..@intCast(batch.count)]) |it| {
            if (it.n == 0) continue;
            const k_off = @as(u64, @intCast(it.in_row)) * @as(u64, width) * 4;
            const v_off = @as(u64, @intCast(it.in_row)) * @as(u64, width) * 2;
            try ringPut(l, keys + k_off, values + v_off, kind, it.rk, it.rv, @intCast(it.n), width, @intCast(it.pos0), ring_rows, s);
        }
        return;
    }
    var a: Args = .{};
    try a.add(keys);
    try a.add(values);
    try a.add(kind);
    try a.add(batch);
    try a.add(@as(c_int, @intCast(width)));
    try a.add(@as(c_int, @intCast(ring_rows)));
    try l.go(l.draft.ring_put_batch, dim(total_rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// ringPut's shapes: no more rows than ring slots, a nonzero width, and a first position within i64.
pub fn ringPutFits(rows: usize, width: usize, pos0: u64, ring_rows: usize) bool {
    return ring_rows >= rows and width != 0 and pos0 <= std.math.maxInt(i64);
}

/// keys (fp32) and values (`kind`) of `rows` rows of `width` into a layer's rings at slots (pos0 + i) % ring_rows.
pub fn ringPut(l: *const Launcher, keys: u64, values: u64, kind: c_int, k_ring: u64, v_ring: u64, rows: usize, width: usize, pos0: u64, ring_rows: usize, s: S) Error!void {
    if (rows == 0) return;
    if (!ringPutFits(rows, width, pos0, ring_rows)) return invalid("draft ring put");
    var a: Args = .{};
    try a.add(keys);
    try a.add(values);
    try a.add(kind);
    try a.add(k_ring);
    try a.add(v_ring);
    try a.add(@as(c_int, @intCast(width)));
    try a.add(@as(c_longlong, @intCast(pos0)));
    try a.add(@as(c_int, @intCast(ring_rows)));
    try l.go(l.draft.ring_put, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// dynConv's shapes: a width in whole groups, branch 0 or 1, and blocks of at least one row.
pub fn dynConvFits(d: usize, group: usize, branch: usize, block_rows: usize) bool {
    return group != 0 and d % group == 0 and branch <= 1 and block_rows != 0;
}

/// The dynamic conv's `branch` over `rows` rows of width `d`, rows grouped by `block_rows` a stream; `res` 0: none.
pub fn dynConv(l: *const Launcher, x: u64, dyn: u64, base: u64, res: u64, out: u64, kind: c_int, rows: usize, d: usize, group: usize, branch: usize, block_rows: usize, s: S) Error!void {
    if (rows == 0) return;
    if (!dynConvFits(d, group, branch, block_rows)) return invalid("draft dyn conv");
    var a: Args = .{};
    try a.add(x);
    try a.add(dyn);
    try a.add(base);
    try a.add(res);
    try a.add(out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(group)));
    try a.add(@as(c_int, @intCast(branch)));
    try a.add(@as(c_int, @intCast(block_rows)));
    try l.go(l.draft.dyn_conv, dim(rows, cdiv(d, 256), 1), dim(256, 1, 1), 0, s, &a);
}

/// maskRows' shapes: blocks of at least two rows, and a nonzero width.
pub fn maskRowsFits(d: usize, block_rows: usize) bool {
    return block_rows >= 2 and d != 0;
}

/// Each of `streams` streams' block rows but its first, packed: (streams * (block_rows - 1), d) 16-bit values.
pub fn maskRows(l: *const Launcher, x: u64, out: u64, streams: usize, d: usize, block_rows: usize, s: S) Error!void {
    if (streams == 0) return;
    if (!maskRowsFits(d, block_rows)) return invalid("draft mask rows");
    var a: Args = .{};
    try a.add(x);
    try a.add(out);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(block_rows)));
    try l.go(l.draft.mask_rows, dim(streams * (block_rows - 1), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Whether BF16 width `d` fits the 8-wave vectorized drafter norm / fused dyn-conv kernels for `wave32`.
pub fn fastBf16FitsFor(wave32: bool, d: usize) bool {
    return wave32 and d != 0 and d <= 8192 and d % 8 == 0;
}

/// Whether BF16 width `d` fits the 8-wave vectorized drafter norm / fused dyn-conv kernels.
pub fn fastBf16Fits(d: usize) bool {
    return fastBf16FitsFor(is_wave32, d);
}

/// 8-wave vectorized BF16 RMSNorm for drafter rows (`d <= 8192, d % 8 == 0`, 16-byte aligned).
pub fn rms(l: *const Launcher, x: u64, w: u64, out: u64, rows: usize, d: usize, eps: f32, s: S) Error!void {
    if (rows == 0) return;
    if (!fastBf16Fits(d) or (x | w | out) % 16 != 0) return invalid("draft rms");
    var a: Args = .{};
    try a.add(x);
    try a.add(w);
    try a.add(out);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(eps);
    try l.go(l.draft.rms, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Fused branch-1 BF16 dyn_conv (+ res -> h_out) + 8-wave RMSNorm (w -> x_out).
pub fn dynConvRms(l: *const Launcher, x: u64, dyn: u64, base: u64, res: u64, w: u64, h_out: u64, x_out: u64, rows: usize, d: usize, group: usize, block_rows: usize, eps: f32, s: S) Error!void {
    if (rows == 0) return;
    if (!fastBf16Fits(d) or !dynConvFits(d, group, 1, block_rows) or group % 8 != 0) return invalid("draft dyn conv rms");
    if ((x | base | res | w | h_out | x_out) % 16 != 0) return invalid("draft dyn conv rms align");
    var a: Args = .{};
    try a.add(x);
    try a.add(dyn);
    try a.add(base);
    try a.add(res);
    try a.add(w);
    try a.add(h_out);
    try a.add(x_out);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(group)));
    try a.add(@as(c_int, @intCast(block_rows)));
    try a.add(eps);
    try l.go(l.draft.dyn_conv_rms, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Fused last-layer branch-1 dyn_conv + mask_rows + final RMSNorm (-> x_out).
pub fn dynConvMaskRms(l: *const Launcher, x: u64, dyn: u64, base: u64, res: u64, w: u64, x_out: u64, streams: usize, d: usize, group: usize, block_rows: usize, eps: f32, s: S) Error!void {
    if (streams == 0) return;
    if (!fastBf16Fits(d) or !dynConvFits(d, group, 1, block_rows) or !maskRowsFits(d, block_rows) or group % 8 != 0) return invalid("draft dyn conv mask rms");
    if ((x | base | res | w | x_out) % 16 != 0) return invalid("draft dyn conv mask rms align");
    var a: Args = .{};
    try a.add(x);
    try a.add(dyn);
    try a.add(base);
    try a.add(res);
    try a.add(w);
    try a.add(x_out);
    try a.add(@as(c_int, @intCast(d)));
    try a.add(@as(c_int, @intCast(group)));
    try a.add(@as(c_int, @intCast(block_rows)));
    try a.add(eps);
    try l.go(l.draft.dyn_conv_mask_rms, dim(streams * (block_rows - 1), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Whether fused Q + K head-128 RMSNorm + RoPE fits the target wavefront and head counts.
pub fn qkRopeFits(wave32: bool, q_heads: usize, kv_heads: usize, theta: f32) bool {
    return wave32 and q_heads != 0 and kv_heads != 0 and theta > 0;
}

/// Fused Q + K head-128 RMSNorm + RoPE (BF16 -> FP32) in one launch.
pub fn qkRope(l: *const Launcher, q: u64, k: u64, qw: u64, kw: u64, eps: f32, rows: usize, q_heads: usize, kv_heads: usize, theta: f32, pos: u64, q_out: u64, k_out: u64, s: S) Error!void {
    if (rows == 0) return;
    if (!qkRopeFits(is_wave32, q_heads, kv_heads, theta)) return invalid("draft qk rope");
    var a: Args = .{};
    try a.add(q);
    try a.add(k);
    try a.add(qw);
    try a.add(kw);
    try a.add(eps);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(q_heads)));
    try a.add(@as(c_int, @intCast(kv_heads)));
    try a.add(theta);
    try a.add(pos);
    try a.add(q_out);
    try a.add(k_out);
    try l.go(l.draft.qk_rope, dim(cdiv(rows * (q_heads + kv_heads), 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// The block attention's shape: rows grouped by `block_rows` a stream, GQA heads, a ring of `ring_rows`, `window`.
pub const Attention = struct {
    rows: usize,
    block_rows: usize,
    heads: usize,
    kv_heads: usize,
    ring_rows: usize,
    window: usize,
    layer: usize,

    /// Whether the kernels take the shape: rows in whole blocks, GQA heads, keys within the partials, mask bits.
    pub fn check(at: Attention, masked: bool) bool {
        if (at.rows == 0 or at.block_rows == 0 or at.rows % at.block_rows != 0 or at.window == 0) return false;
        if (at.heads == 0 or at.kv_heads == 0 or at.heads % at.kv_heads != 0 or at.ring_rows < at.window) return false;
        if (masked and at.block_rows > mask_rows) return false;
        return at.window - 1 + at.block_rows <= chunk * chunks;
    }
};

/// Partials of every row's ring window and block rows, then their merge into out (rows, heads, 128) of `kind`.
pub fn attention(l: *const Launcher, q: u64, kb: u64, vb: u64, mask: u64, segments: u64, kind: c_int, at: Attention, p: Partials, out: u64, s: S) Error!void {
    if (!at.check(mask != 0)) return invalid("draft attention");
    var a: Args = .{};
    try a.add(q);
    try a.add(kb);
    try a.add(vb);
    try a.add(mask);
    try a.add(segments);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(at.block_rows)));
    try a.add(@as(c_int, @intCast(at.heads)));
    try a.add(@as(c_int, @intCast(at.kv_heads)));
    try a.add(@as(c_int, @intCast(at.ring_rows)));
    try a.add(@as(c_int, @intCast(at.window)));
    try a.add(@as(c_int, @intCast(at.layer)));
    try a.add(p.m);
    try a.add(p.l);
    try a.add(p.o);
    const streams = at.rows / at.block_rows;
    const gqa = at.heads / at.kv_heads;
    const q_tiles = cdiv(at.block_rows * gqa, q_tile);
    try l.go(l.draft.attn_partial, dim(streams * q_tiles, at.kv_heads, chunks), dim(128, 1, 1), 0, s, &a);
    var b: Args = .{};
    try b.add(p.m);
    try b.add(p.l);
    try b.add(p.o);
    try b.add(@as(c_int, @intCast(at.heads)));
    try b.add(kind);
    try b.add(out);
    try l.go(l.draft.attn_merge, dim(at.rows, at.heads, 1), dim(32, 1, 1), 0, s, &b);
}

/// Whether in-graph greedy chain selection fits the target wavefront and dimensions (`topk <= 20`).
pub fn chainProbsFits(wave32: bool, topk: usize, rank: usize, vocab: usize, block_rows: usize) bool {
    return wave32 and topk != 0 and topk <= 20 and rank != 0 and vocab != 0 and block_rows >= 2;
}

/// In-graph DFlash2 greedy chain selector over BF16 codebooks (`topk <= 20`).
pub fn chainProbs(
    l: *const Launcher,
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
    s: S,
) Error!void {
    if (streams == 0 or per == 0) return;
    if (!chainProbsFits(is_wave32, topk, rank, vocab, block_rows)) return invalid("draft chain probs");
    var a: Args = .{};
    try a.add(frame_ids);
    try a.add(top_ids);
    try a.add(top_vals);
    try a.add(hp);
    try a.add(pred_book);
    try a.add(succ_book);
    try a.add(@as(c_int, @intCast(block_rows)));
    try a.add(@as(c_int, @intCast(per)));
    try a.add(@as(c_int, @intCast(topk)));
    try a.add(@as(c_int, @intCast(rank)));
    try a.add(@as(c_int, @intCast(vocab)));
    try a.add(out_ids);
    try a.add(out_probs);
    try a.add(status);
    try l.go(l.draft.chain_probs, dim(streams, 1, 1), dim(640, 1, 1), 0, s, &a);
}

/// Whether gfx12 batch-invariant BF16 WMMA GEMM takes `(m, n, k)` and pointers.
pub fn bf16GemmFits(l: *const Launcher, x: u64, w: u64, out: u64, m: usize, n: usize, k: usize) bool {
    return l.dense.wmma12 and m != 0 and n != 0 and k != 0 and k % 64 == 0 and (x | w | out) % 16 == 0 and
        m <= std.math.maxInt(c_int) and n <= std.math.maxInt(c_int) and k <= std.math.maxInt(c_int);
}

/// Batch-invariant gfx12 BF16 WMMA GEMM (`out = x @ w^T`, BF16 -> BF16) for narrow BF16 projections.
pub fn bf16Gemm(l: *const Launcher, x: u64, w: u64, out: u64, m: usize, n: usize, k: usize, s: S) Error!void {
    if (!bf16GemmFits(l, x, w, out, m, n, k)) return invalid("draft bf16 gemm");
    var a: Args = .{};
    try a.add(Bf16GemmArgs{
        .x = x,
        .words = w,
        .out16 = out,
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
    });
    // Keep K-reduction invariant across all m: n <= 512 uses 8-wave split-K; n > 512 uses linear single-wave K order.
    if (n <= 512 and m <= 128) {
        try l.go(l.draft.bf16_gemm_16x16_wk8, dim(cdiv(n, 16), cdiv(m, 16), 1), dim(256, 1, 1), 0, s, &a);
    } else if (n <= 512) {
        try l.go(l.draft.bf16_gemm_32x16_wk8, dim(cdiv(n, 16), cdiv(m, 32), 1), dim(256, 1, 1), 0, s, &a);
    } else if (k % 256 == 0 and m <= 32) {
        try l.go(l.draft.bf16_gemm_32x32_k256, dim(cdiv(n, 32), cdiv(m, 32), 1), dim(128, 1, 1), 0, s, &a);
    } else if (k % 128 == 0 and m <= 32) {
        try l.go(l.draft.bf16_gemm_32x32_k128, dim(cdiv(n, 32), cdiv(m, 32), 1), dim(128, 1, 1), 0, s, &a);
    } else if (k % 128 == 0 and m <= 128) {
        try l.go(l.draft.bf16_gemm_64x64_k128, dim(cdiv(n, 64), cdiv(m, 64), 1), dim(256, 1, 1), 0, s, &a);
    } else if (k % 128 == 0 and m > 128 and n < 4096) {
        try l.go(l.draft.bf16_gemm_128x64_k128, dim(cdiv(n, 64), cdiv(m, 128), 1), dim(256, 1, 1), 0, s, &a);
    } else if (m <= 32) {
        try l.go(l.draft.bf16_gemm_16x64, dim(cdiv(n, 64), cdiv(m, 16), 1), dim(128, 1, 1), 0, s, &a);
    } else if (m <= 96 or (m > 128 and m <= 192)) {
        try l.go(l.draft.bf16_gemm_64x64, dim(cdiv(n, 64), cdiv(m, 64), 1), dim(128, 1, 1), 0, s, &a);
    } else if (m > 192 and n >= 4096) {
        try l.go(l.draft.bf16_gemm_128x128, dim(cdiv(n, 128), cdiv(m, 128), 1), dim(256, 1, 1), 0, s, &a);
    } else {
        try l.go(l.draft.bf16_gemm_128x64, dim(cdiv(n, 64), cdiv(m, 128), 1), dim(256, 1, 1), 0, s, &a);
    }
}

test "the ring put refuses more rows than ring slots, a zero width and a first position past i64" {
    const top: u64 = std.math.maxInt(i64);
    try std.testing.expect(ringPutFits(16, 1024, 0, 2048));
    try std.testing.expect(ringPutFits(2048, 1024, top, 2048));
    try std.testing.expect(ringPutFits(1, 1, 0, 1));
    try std.testing.expect(!ringPutFits(2049, 1024, 0, 2048));
    try std.testing.expect(!ringPutFits(2, 1, 0, 1));
    try std.testing.expect(!ringPutFits(16, 0, 0, 2048));
    try std.testing.expect(!ringPutFits(16, 1024, top + 1, 2048));
}

test "the dyn conv refuses a width off its group, a zero group, a branch past 1 and zero block rows" {
    for ([_]usize{ 0, 1 }) |branch| try std.testing.expect(dynConvFits(512, 16, branch, 8));
    try std.testing.expect(dynConvFits(512, 512, 0, 1));
    for ([_]usize{ 511, 513, 512 + 8 }) |d| try std.testing.expect(!dynConvFits(d, 16, 0, 8));
    try std.testing.expect(!dynConvFits(512, 0, 0, 8));
    for ([_]usize{ 2, 3 }) |branch| try std.testing.expect(!dynConvFits(512, 16, branch, 8));
    try std.testing.expect(!dynConvFits(512, 16, 0, 0));
}

test "the mask rows refuse a block under 2 rows and a zero width" {
    for ([_]usize{ 2, 8, mask_rows }) |block| try std.testing.expect(maskRowsFits(256, block));
    try std.testing.expect(maskRowsFits(1, 2));
    for ([_]usize{ 0, 1 }) |block| try std.testing.expect(!maskRowsFits(256, block));
    try std.testing.expect(!maskRowsFits(0, 8));
}

test "gatherBatchFits and ringPutBatchFits reject invalid counts, zero ring rows, negative indices, and out-of-bounds slices" {
    var gb: GatherBatch = .{ .count = 1 };
    gb.items[0] = .{ .ring = 0x1000, .start = 0, .r = 16, .out_row = 0, .n = 4 };
    try std.testing.expect(gatherBatchFits(gb, 4, 8));
    gb.items[0].r = 0;
    try std.testing.expect(!gatherBatchFits(gb, 4, 8));
    gb.items[0] = .{ .ring = 0x1000, .start = -1, .r = 16, .out_row = 0, .n = 4 };
    try std.testing.expect(!gatherBatchFits(gb, 4, 8));
    gb.items[0] = .{ .ring = 0x1000, .start = 0, .r = 16, .out_row = -1, .n = 4 };
    try std.testing.expect(!gatherBatchFits(gb, 4, 8));
    gb.items[0] = .{ .ring = 0x1000, .start = 0, .r = 16, .out_row = 2, .n = 3 };
    try std.testing.expect(!gatherBatchFits(gb, 4, 8));
    gb.items[0] = .{ .ring = 0x1000, .start = 0, .r = 16, .out_row = 0, .n = -1 };
    try std.testing.expect(!gatherBatchFits(gb, 4, 8));
    gb.count = -1;
    try std.testing.expect(!gatherBatchFits(gb, 4, 8));

    var rb: RingPutBatch = .{ .count = 1 };
    rb.items[0] = .{ .rk = 0x1000, .rv = 0x2000, .pos0 = 0, .in_row = 0, .n = 4 };
    try std.testing.expect(ringPutBatchFits(rb, 4, 128, 16));
    rb.items[0].pos0 = -1;
    try std.testing.expect(!ringPutBatchFits(rb, 4, 128, 16));
    rb.items[0] = .{ .rk = 0x1000, .rv = 0x2000, .pos0 = 0, .in_row = -1, .n = 4 };
    try std.testing.expect(!ringPutBatchFits(rb, 4, 128, 16));
    rb.items[0] = .{ .rk = 0x1000, .rv = 0x2000, .pos0 = 0, .in_row = 2, .n = 3 };
    try std.testing.expect(!ringPutBatchFits(rb, 4, 128, 16));
    rb.items[0] = .{ .rk = 0x1000, .rv = 0x2000, .pos0 = 0, .in_row = 0, .n = 17 };
    try std.testing.expect(!ringPutBatchFits(rb, 17, 128, 16));
    rb.items[0] = .{ .rk = 0x1000, .rv = 0x2000, .pos0 = 0, .in_row = 0, .n = -1 };
    try std.testing.expect(!ringPutBatchFits(rb, 4, 128, 16));
    rb.count = batch_max + 1;
    try std.testing.expect(!ringPutBatchFits(rb, 4, 128, 16));
}

test "wave32-only draft launch guards refuse wave64 targets before kernel launch" {
    try std.testing.expect(fastBf16FitsFor(true, 5120));
    try std.testing.expect(!fastBf16FitsFor(false, 5120));
    try std.testing.expect(qkRopeFits(true, 32, 8, 1_000_000.0));
    try std.testing.expect(!qkRopeFits(false, 32, 8, 1_000_000.0));
    try std.testing.expect(!qkRopeFits(true, 0, 8, 1_000_000.0));
    try std.testing.expect(!qkRopeFits(true, 32, 8, 0.0));
    try std.testing.expect(chainProbsFits(true, 20, 256, 512, 16));
    try std.testing.expect(!chainProbsFits(false, 20, 256, 512, 16));
    try std.testing.expect(!chainProbsFits(true, 21, 256, 512, 16));
    try std.testing.expect(!chainProbsFits(true, 16, 0, 512, 16));
    try std.testing.expect(!chainProbsFits(true, 16, 256, 512, 1));
}

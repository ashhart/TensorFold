//! Flash Next gfx12 WMMA prefill QSA + indexer (opt-in via TF_HIP_PREFILL_WMMA=1; FP8 union8 via TF_HIP_QSA_FP8=1).
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const mixers = @import("mixers.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const qsa = hip.launches.flashnext_qsa;

/// Rows processed per prefill chunk: keeps arena scratch bounded while saturating 64 CUs on >=4K prefill steps.
const chunk_rows: usize = 4096;

/// Maximum unique 4-token blocks per 8-row union tile before falling back to per-row sparse WMMA12 (4x crossover).
const max_union_blocks: usize = 2048;

/// Arena bytes one indexer launch's block order keys may take; longer windows score fewer rows a launch.
const idx_score_bytes: usize = 128 << 20;

pub fn eligible(o: Ops, m: *const model.Model, d: model.Dims, rows: usize, staged: ?mixers.Rows) bool {
    return !o.window and staged != null and o.l.prefill_wmma and
        rows > 0 and d.rotary == 64 and d.index_ratio > 0 and qsa.qsaPrefillEligible(o.l, @backingInt(m.act), d.heads, d.kv_heads, d.head_dim, d.index_heads, d.index_dim, d.index_top);
}

/// End-to-end prefill QSA: zero-LDS RoPE (Q/IQ/K), KV write, indexer update, fused indexer + union8/dense + gate.
pub fn run(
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
    staged: mixers.Rows,
) !Tensor {
    const hd = d.head_dim;
    const di = d.index_dim;
    const width = (d.index_heads + 1) * di;
    const kind = @backingInt(m.act);
    const esize = m.act.size();

    // Q RoPE runs where Q is read: sparse_pair rotates in registers, the dense and fallback rows go through q16
    const q16 = try o.arena.take(rows * d.heads * hd * esize);
    const iq16 = try o.arena.take(rows * d.index_heads * di * esize);
    try qsa.qkRopeQ16(
        o.l,
        @ptrFromInt(idx.ptr),
        kind,
        @intCast(width),
        @intCast(di),
        @ptrFromInt(s.iq_norm),
        d.eps,
        @intCast(rows),
        @intCast(d.index_heads),
        @intCast(di),
        d.theta,
        @ptrFromInt(dev_pos),
        @ptrFromInt(iq16),
        0,
        o.stream,
    );
    const gated = try forward.take(o, m.act, rows * d.heads * hd);

    var off: usize = 0;
    for (segs) |g| {
        const n = g.tokens.len;
        const kv = g.c.sparse(layer);
        const cap = g.c.layout.cap;
        const pos = g.pos;
        const at_pos = dev_pos + off * 4;
        try qsa.qkRopeQ16(
            o.l,
            @ptrFromInt(forward.at(keys, off * d.kv_heads * hd).ptr),
            kind,
            @intCast(d.kv_heads * hd),
            @intCast(hd),
            @ptrFromInt(s.k_norm),
            d.eps,
            @intCast(n),
            @intCast(d.kv_heads),
            @intCast(hd),
            d.theta,
            @ptrFromInt(at_pos),
            @ptrFromInt(kv.k),
            @intCast(cap),
            o.stream,
        );
        try o.kvWrite(forward.at(values, off * d.kv_heads * hd), kv.v, n, d.kv_heads, hd, cap, pos);
        try o.copyCols(
            forward.at(idx, off * width),
            width,
            d.index_heads * di,
            kv.raw + pos * di * esize,
            n,
            di,
        );
        const blocks = (pos + n) / d.index_ratio;
        const pooled = g.c.pooled;
        if (blocks > pooled) try o.l.fn_idx_pool(
            @ptrFromInt(kv.raw),
            @ptrFromInt(kv.pooled + pooled * di * esize),
            @ptrFromInt(s.ik_norm),
            kind,
            @intCast(pooled),
            @intCast(blocks - pooled),
            @intCast(di),
            @intCast(d.index_ratio),
            @intCast(d.rotary),
            d.theta,
            d.eps,
            o.stream,
        );
        const r: mixers.Rows = .{
            .ends = staged.ends + off * 4,
            .complete = staged.complete + off * 4,
            .bound = staged.bound,
        };
        try attendGated(
            o,
            m,
            d,
            s,
            kv,
            cap,
            q16 + off * d.heads * hd * esize,
            iq16 + off * d.index_heads * di * esize,
            qg.ptr + off * d.heads * 2 * hd * esize,
            gated.ptr + off * d.heads * hd * esize,
            n,
            pos,
            at_pos,
            r,
        );
        off += n;
    }
    return o.project(gated, s.o, rows, s.o.partial);
}

/// Q RMS-norm + RoPE of `n` rows of interleaved (q, gate) `qg` at positions `qpos` into contiguous 16-bit `q16`.
fn ropeQ(o: Ops, m: *const model.Model, d: model.Dims, s: model.Sparse, qg: u64, qpos: u64, q16: u64, n: usize) !void {
    const hd = d.head_dim;
    try qsa.qkRopeQ16(
        o.l,
        @ptrFromInt(qg),
        @backingInt(m.act),
        @intCast(d.heads * 2 * hd),
        @intCast(2 * hd),
        @ptrFromInt(s.q_norm),
        d.eps,
        @intCast(n),
        @intCast(d.heads),
        @intCast(hd),
        d.theta,
        @ptrFromInt(qpos),
        @ptrFromInt(q16),
        0,
        o.stream,
    );
}

/// Temporary per-segment pre-quantized compact FP8 K/V buffers (`[kv_heads, n_kv, 256]` + `[kv_heads, n_kv]` scales).
const Fp8Kv = struct {
    k_fp8: u64 = 0,
    k_scale: u64 = 0,
    v_fp8: u64 = 0,
    v_scale: u64 = 0,
    n_kv: usize = 0,
};

/// Runs deterministic `build_union8` + `sparse_union8_wmma12` + overflow fallback over one phase-aligned sparse span.
fn runUnion8Span(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    kv: cache.SparseView,
    fp8_kv: ?Fp8Kv,
    cap: usize,
    ids: u64,
    counts: u64,
    flags: u64,
    key_stride: usize,
    q16_sp: u64,
    qg_sp: u64,
    out_sp: u64,
    span_n: usize,
    row_phase: usize,
    scale: f32,
) !void {
    const hd = d.head_dim;
    const kind = @backingInt(m.act);
    const mark = o.arena.mark();
    defer o.arena.release(mark);

    const n_tiles = (span_n + row_phase + 7) / 8;
    const u_blks = try o.arena.of(i32, n_tiles * max_union_blocks);
    const u_mask = try o.arena.of(u8, n_tiles * max_union_blocks);
    const u_len = try o.arena.of(i32, n_tiles);
    const t_toks = try o.arena.of(i32, n_tiles * 32);
    const t_mask = try o.arena.of(u8, n_tiles * 32);
    const t_len = try o.arena.of(i32, n_tiles);
    const fb = try o.arena.of(i32, span_n);

    try qsa.buildUnion8(
        o.l,
        @ptrFromInt(ids),
        @intCast(key_stride),
        @ptrFromInt(counts),
        @ptrFromInt(flags),
        null,
        @ptrFromInt(u_blks),
        @ptrFromInt(u_mask),
        @ptrFromInt(u_len),
        @ptrFromInt(t_toks),
        @ptrFromInt(t_mask),
        @ptrFromInt(t_len),
        @ptrFromInt(fb),
        @intCast(span_n),
        @intCast(d.index_top),
        @intCast(max_union_blocks),
        @intCast(row_phase),
        o.stream,
    );
    if (fp8_kv) |fkv| {
        const n_qvecs = span_n * d.heads;
        const q_fp8 = try o.arena.take(n_qvecs * hd);
        const q_sc = try o.arena.of(f32, n_qvecs);
        try qsa.quantQFp8(o.l, @ptrFromInt(q16_sp), @ptrFromInt(q_fp8), @ptrFromInt(q_sc), kind, @intCast(n_qvecs), o.stream);
        try qsa.sparseUnion8Wmma12Fp8(
            o.l,
            @ptrFromInt(q_fp8),
            @ptrFromInt(q_sc),
            @ptrFromInt(fkv.k_fp8),
            @ptrFromInt(fkv.k_scale),
            @ptrFromInt(fkv.v_fp8),
            @ptrFromInt(fkv.v_scale),
            kind,
            null,
            @ptrFromInt(u_blks),
            @ptrFromInt(u_mask),
            @ptrFromInt(u_len),
            @ptrFromInt(t_toks),
            @ptrFromInt(t_mask),
            @ptrFromInt(t_len),
            @ptrFromInt(qg_sp),
            null,
            @ptrFromInt(out_sp),
            @intCast(span_n),
            @intCast(d.heads),
            @intCast(d.kv_heads),
            @intCast(hd),
            @intCast(fkv.n_kv),
            scale,
            @intCast(max_union_blocks),
            @intCast(row_phase),
            o.stream,
        );
    } else {
        try qsa.sparseUnion8Wmma12(
            o.l,
            @ptrFromInt(q16_sp),
            @ptrFromInt(kv.k),
            @ptrFromInt(kv.v),
            kind,
            null,
            @ptrFromInt(u_blks),
            @ptrFromInt(u_mask),
            @ptrFromInt(u_len),
            @ptrFromInt(t_toks),
            @ptrFromInt(t_mask),
            @ptrFromInt(t_len),
            @ptrFromInt(qg_sp),
            null,
            @ptrFromInt(out_sp),
            @intCast(span_n),
            @intCast(d.heads),
            @intCast(d.kv_heads),
            @intCast(hd),
            @intCast(cap),
            scale,
            @intCast(max_union_blocks),
            @intCast(row_phase),
            o.stream,
        );
    }
    try qsa.sparseAttnWmma12(
        o.l,
        @ptrFromInt(q16_sp),
        @ptrFromInt(kv.k),
        @ptrFromInt(kv.v),
        kind,
        @ptrFromInt(ids),
        @intCast(key_stride),
        @ptrFromInt(counts),
        @ptrFromInt(fb),
        @ptrFromInt(qg_sp),
        null,
        @ptrFromInt(out_sp),
        @intCast(span_n),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @intCast(hd),
        @intCast(cap),
        scale,
        true,
        false,
        true,
        o.stream,
    );
}

/// Prefill QSA + indexer over one stream's `rows` rows writing 16-bit gated output directly.
fn attendGated(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    kv: cache.SparseView,
    cap: usize,
    q16: u64,
    iq16: u64,
    qg: u64,
    gated: u64,
    rows: usize,
    pos: usize,
    qpos: u64,
    staged: mixers.Rows,
) !void {
    const hd = d.head_dim;
    const di = d.index_dim;
    const kind = @backingInt(m.act);
    const esize = m.act.size();
    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
    const dense_lim = (d.index_top + 1) * d.index_ratio - 1;

    // When opt-in FP8 union8 is active and this segment has sparse rows, quantize KV once into compact arena buffers.
    const kv_mark = o.arena.mark();
    defer o.arena.release(kv_mark);
    var fp8_kv: ?Fp8Kv = null;
    if (o.l.qsa_fp8 and d.index_ratio == 4 and (pos + rows) > dense_lim) {
        const n_kv = pos + rows;
        const k_fp8 = try o.arena.take(d.kv_heads * n_kv * hd);
        const k_sc = try o.arena.of(f32, d.kv_heads * n_kv);
        const v_fp8 = try o.arena.take(d.kv_heads * n_kv * hd);
        const v_sc = try o.arena.of(f32, d.kv_heads * n_kv);
        try qsa.quantKvFp8(
            o.l,
            @ptrFromInt(kv.k),
            @ptrFromInt(kv.v),
            @ptrFromInt(k_fp8),
            @ptrFromInt(k_sc),
            @ptrFromInt(v_fp8),
            @ptrFromInt(v_sc),
            kind,
            @intCast(d.kv_heads),
            @intCast(cap),
            @intCast(n_kv),
            o.stream,
        );
        fp8_kv = .{ .k_fp8 = k_fp8, .k_scale = k_sc, .v_fp8 = v_fp8, .v_scale = v_sc, .n_kv = n_kv };
    }
    const use_pair = d.index_ratio == 4 and fp8_kv == null;

    var r0: usize = 0;
    while (r0 < rows) : (r0 += chunk_rows) {
        const n: usize = @min(chunk_rows, rows - r0);
        const mark = o.arena.mark();
        defer o.arena.release(mark);

        const p0 = pos + r0;
        const dense_n: usize = if (p0 >= dense_lim) 0 else @min(n, dense_lim - p0);
        const sp_n: usize = n - dense_n;
        const max_blk = (p0 + n) / d.index_ratio;
        const compact: qsa.IdCompact = if (!use_pair) .expanded else if (max_blk <= 65535) .u16 else .i32;
        const key_stride: usize = switch (compact) {
            .u16 => (d.index_top + 1) / 2 + d.index_ratio,
            .i32 => d.index_top + d.index_ratio,
            .expanded => d.index_top * d.index_ratio + d.index_ratio,
        };
        const dev_ends = staged.ends + r0 * 4;
        const dev_complete = staged.complete + r0 * 4;

        const q16_chunk = q16 + r0 * d.heads * hd * esize;
        const qg_chunk = qg + r0 * d.heads * 2 * hd * esize;
        const out_chunk = gated + r0 * d.heads * hd * esize;

        var ids: u64 = 0;
        var counts: u64 = 0;
        var flags: u64 = 0;
        if (sp_n > 0) {
            ids = try o.arena.of(i32, sp_n * key_stride);
            counts = try o.arena.of(i32, sp_n);
            flags = try o.arena.of(i32, sp_n);
            const stride = qsa.idxScoreStride(o.l, (p0 + n) / d.index_ratio);
            const row_bytes = stride * 2;
            const step = @max(64, idx_score_bytes / row_bytes / 64 * 64);
            const scores = try o.arena.take(qsa.idxScratchBytes(o.l, @min(step, sp_n), stride));
            var at: usize = 0;
            while (at < sp_n) : (at += step) {
                const row = dense_n + at;
                try qsa.idxPrefillWmma12(
                    o.l,
                    @ptrFromInt(iq16 + (r0 + row) * d.index_heads * di * esize),
                    @ptrFromInt(kv.pooled),
                    @ptrFromInt(dev_complete + row * 4),
                    @ptrFromInt(dev_ends + row * 4),
                    @ptrFromInt(ids + at * key_stride * 4),
                    @intCast(key_stride),
                    @ptrFromInt(counts + at * 4),
                    @ptrFromInt(flags + at * 4),
                    kind,
                    @intCast(@min(step, sp_n - at)),
                    @intCast(d.index_top),
                    @intCast(d.index_ratio),
                    true,
                    @ptrFromInt(scores),
                    @intCast(stride),
                    compact,
                    o.stream,
                );
            }
        }

        if (dense_n > 0) {
            try ropeQ(o, m, d, s, qg_chunk, qpos + r0 * 4, q16_chunk, dense_n);
            try qsa.denseAttnWmma12(
                o.l,
                @ptrFromInt(q16_chunk),
                @ptrFromInt(kv.k),
                @ptrFromInt(kv.v),
                kind,
                @ptrFromInt(dev_ends),
                null,
                @ptrFromInt(qg_chunk),
                null,
                @ptrFromInt(out_chunk),
                @intCast(dense_n),
                @intCast(d.heads),
                @intCast(d.kv_heads),
                @intCast(hd),
                @intCast(cap),
                scale,
                o.stream,
            );
        }

        if (sp_n > 0) {
            const q16_sp = q16_chunk + dense_n * d.heads * hd * esize;
            const qg_sp = qg_chunk + dense_n * d.heads * 2 * hd * esize;
            const out_sp = out_chunk + dense_n * d.heads * hd * esize;
            if (!use_pair) try ropeQ(o, m, d, s, qg_sp, qpos + (r0 + dense_n) * 4, q16_sp, sp_n);
            if (use_pair) {
                const row_phase: usize = (pos + r0 + dense_n) & 1;
                try qsa.sparsePairWmma12(o.l, .{
                    .q16 = @ptrFromInt(qg_sp),
                    .k = @ptrFromInt(kv.k),
                    .v = @ptrFromInt(kv.v),
                    .cache_kind = kind,
                    .ids = @ptrFromInt(ids),
                    .id_stride = @intCast(key_stride),
                    .count = @ptrFromInt(counts),
                    .sparse = @ptrFromInt(flags),
                    .qg = @ptrFromInt(qg_sp),
                    .suh = null,
                    .out = @ptrFromInt(out_sp),
                    .rows = @intCast(sp_n),
                    .heads = @intCast(d.heads),
                    .kv_heads = @intCast(d.kv_heads),
                    .dims = @intCast(hd),
                    .cap = @intCast(cap),
                    .scale = scale,
                    .top = @intCast(d.index_top),
                    .row_phase = @intCast(row_phase),
                    .compact = compact,
                    .q_norm = @ptrFromInt(s.q_norm),
                    .eps = d.eps,
                    .theta = d.theta,
                    .qpos = @ptrFromInt(qpos + (r0 + dense_n) * 4),
                }, o.stream);
            } else if (d.index_ratio == 4) {
                const row_phase: usize = (pos + r0 + dense_n) & 7;
                try runUnion8Span(o, m, d, kv, fp8_kv, cap, ids, counts, flags, key_stride, q16_sp, qg_sp, out_sp, sp_n, row_phase, scale);
            } else {
                try qsa.sparseAttnWmma12(
                    o.l,
                    @ptrFromInt(q16_sp),
                    @ptrFromInt(kv.k),
                    @ptrFromInt(kv.v),
                    kind,
                    @ptrFromInt(ids),
                    @intCast(key_stride),
                    @ptrFromInt(counts),
                    @ptrFromInt(flags),
                    @ptrFromInt(qg_sp),
                    null,
                    @ptrFromInt(out_sp),
                    @intCast(sp_n),
                    @intCast(d.heads),
                    @intCast(d.kv_heads),
                    @intCast(hd),
                    @intCast(cap),
                    scale,
                    true,
                    false,
                    true,
                    o.stream,
                );
            }
        }
    }
}

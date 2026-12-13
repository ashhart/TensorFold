//! Flash Next gfx12 WMMA prefill launchers: zero-LDS RoPE, fused indexer, MinHash cluster, dense, union8, and sparse.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const kernels = @import("../kernels.zig");
const util = @import("util.zig");
const S = util.S;
const P = util.P;
const C = util.C;
const CF = util.CF;
const I = util.I;
const CI = util.CI;
const Args = util.Args;
const Error = util.Error;
const ad = util.ad;
const dim = util.dim;
const cdiv = util.cdiv;

const wmma12_arch = std.mem.eql(u8, kernels.arch, "gfx1201");

/// Opt-in gfx12 FP8 WMMA sparse union8 QSA prefill mode (off by default; bound once at Launcher.load on gfx1201).
pub const QsaFp8Mode = enum { off, on };

/// Block-list storage layout written by `idxPrefillWmma12` and read by `sparsePairWmma12` / `fn_kv_mark`.
pub const IdCompact = enum(c_int) { expanded = 0, i32 = 1, u16 = 2 };

pub const Fns = struct {
    qk_rope_q16: [2]Function,
    idx_prefill_wmma12: [2]Function,
    idx_keys_wmma12: [2]Function,
    idx_keys_select: [2]Function,
    pack_q16: [2]Function,
    dense_attn_wmma12: [2]Function,
    cluster_rows: Function,
    build_union8: Function,
    sparse_union8_wmma12: [2]Function,
    quant_q_fp8: [2]Function,
    quant_kv_fp8: [2]Function,
    sparse_union8_wmma12_fp8: [2]Function,
    sparse_pair_wmma12: [2]Function,
    sparse_attn_wmma12: [2]Function,
    sparse_attn_wmma12_dual_bf16: Function,

    pub fn load(m: Module) Error!Fns {
        return .{
            .qk_rope_q16 = .{
                try m.function("tf_fn_qk_rope_q16_f16"),
                try m.function("tf_fn_qk_rope_q16_bf16"),
            },
            .idx_prefill_wmma12 = .{
                try m.function("tf_fn_idx_prefill_wmma12_f16"),
                try m.function("tf_fn_idx_prefill_wmma12_bf16"),
            },
            .idx_keys_wmma12 = .{
                try m.function("tf_fn_idx_keys_wmma12_f16"),
                try m.function("tf_fn_idx_keys_wmma12_bf16"),
            },
            .idx_keys_select = .{
                try m.function("tf_fn_idx_keys_select_f16"),
                try m.function("tf_fn_idx_keys_select_bf16"),
            },
            .pack_q16 = .{
                try m.function("tf_fn_pack_q16_f16"),
                try m.function("tf_fn_pack_q16_bf16"),
            },
            .dense_attn_wmma12 = .{
                try m.function("tf_fn_dense_attn_wmma12_f16"),
                try m.function("tf_fn_dense_attn_wmma12_bf16"),
            },
            .cluster_rows = try m.function("tf_fn_cluster_rows"),
            .build_union8 = try m.function("tf_fn_build_union8"),
            .sparse_union8_wmma12 = .{
                try m.function("tf_fn_sparse_union8_wmma12_f16"),
                try m.function("tf_fn_sparse_union8_wmma12_bf16"),
            },
            .quant_q_fp8 = .{
                try m.function("tf_fn_quant_q_fp8_f16"),
                try m.function("tf_fn_quant_q_fp8_bf16"),
            },
            .quant_kv_fp8 = .{
                try m.function("tf_fn_quant_kv_fp8_f16"),
                try m.function("tf_fn_quant_kv_fp8_bf16"),
            },
            .sparse_union8_wmma12_fp8 = .{
                try m.function("tf_fn_sparse_union8_wmma12_fp8_f16"),
                try m.function("tf_fn_sparse_union8_wmma12_fp8_bf16"),
            },
            .sparse_pair_wmma12 = .{
                try m.function("tf_fn_sparse_pair_wmma12_f16"),
                try m.function("tf_fn_sparse_pair_wmma12_bf16"),
            },
            .sparse_attn_wmma12 = .{
                try m.function("tf_fn_sparse_attn_wmma12_f16"),
                try m.function("tf_fn_sparse_attn_wmma12_bf16"),
            },
            .sparse_attn_wmma12_dual_bf16 = try m.function("tf_fn_sparse_attn_wmma12_dual_bf16"),
        };
    }
};

/// Whether the gfx12 WMMA prefill QSA + indexer kernels handle this shape and cache kind.
pub fn qsaPrefillEligible(
    l: *const Launcher,
    kind: c_int,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    index_heads: usize,
    index_dim: usize,
    index_top: usize,
) bool {
    return wmma12_arch and l.fuse and (kind == 1 or kind == 2) and
        head_dim == 256 and kv_heads > 0 and heads % kv_heads == 0 and
        index_heads == 4 and index_dim == 128 and index_top >= 1 and index_top <= 512;
}

/// Zero-LDS 128-bit-vectorized RMS-norm + RoPE (rotary=64, width in {128, 256}) writing 16-bit q16/iq16 or kv.k.
pub fn qkRopeQ16(
    l: *const Launcher,
    src: C,
    kind: c_int,
    s_row: i64,
    s_head: c_int,
    weight: CF,
    eps: f32,
    rows: c_int,
    heads: c_int,
    width: c_int,
    theta: f32,
    pos: CI,
    out16: P,
    cache_cap: i64,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (!wmma12_arch or (kind != 1 and kind != 2) or (width != 128 and width != 256)) return util.invalid("qkRopeQ16");
    var a: Args = .{};
    inline for (.{
        ad(src), s_row, s_head, ad(weight), eps, rows, heads, width, theta, ad(pos), ad(out16), cache_cap,
    }) |v| try a.add(v);
    const per_wave: usize = if (width == 256) 8 else 4;
    const groups: i64 = @intCast(cdiv(heads, per_wave));
    const k: usize = @intCast(kind - 1);
    try l.go(l.fnx_qsa.qk_rope_q16[k], dim(cdiv(@as(i64, rows) * groups, 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Whether `key_stride` ids a row hold `top` blocks of `ratio` tokens and the open block's tail.
pub fn validIdxKeyStride(top: c_int, ratio: c_int, key_stride: i64) bool {
    return top >= 1 and top <= 512 and ratio >= 1 and
        key_stride >= @as(i64, top) * ratio + ratio - 1 and (ratio != 4 or @rem(key_stride, 4) == 0);
}

/// The one-kernel WMMA12 indexer `idxPrefillWmma12` replaces: scores and LDS histogram top-K in every pass.
pub fn idxPrefillWmma12Fused(
    l: *const Launcher,
    q: C,
    pooled: C,
    complete: CI,
    ends: CI,
    keys: I,
    key_stride: i64,
    count: I,
    sparse: I,
    kind: c_int,
    rows: c_int,
    top: c_int,
    ratio: c_int,
    q_is_16: bool,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (!wmma12_arch or (kind != 1 and kind != 2) or !validIdxKeyStride(top, ratio, key_stride))
        return util.invalid("idxPrefillWmma12Fused");
    var a: Args = .{};
    inline for (.{
        ad(q),                             ad(pooled), ad(complete), ad(ends), ad(keys), key_stride, ad(count), ad(sparse), rows, top, ratio,
        @as(c_int, if (q_is_16) 1 else 0),
    }) |v| try a.add(v);
    const k: usize = @intCast(kind - 1);
    try l.go(l.fnx_qsa.idx_prefill_wmma12[k], dim(cdiv(rows, 16), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Order keys a row of `idxPrefillWmma12`'s scratch holds for rows of at most `blocks` complete blocks.
pub fn idxScoreStride(_: *const Launcher, blocks: usize) usize {
    return std.mem.alignForward(usize, @max(blocks, 1), 64);
}

/// Scratch bytes for `idxPrefillWmma12`: fp16 u16 order keys (`rows * stride * 2`).
pub fn idxScratchBytes(_: *const Launcher, rows: usize, stride: usize) usize {
    return rows * stride * 2;
}

/// WMMA12 indexer: fp16 u16 order keys into `scores`, then 16 KiB LDS top-K select with exact WMMA ties.
pub fn idxPrefillWmma12(
    l: *const Launcher,
    q: C,
    pooled: C,
    complete: CI,
    ends: CI,
    keys: I,
    key_stride: i64,
    count: I,
    sparse: I,
    kind: c_int,
    rows: c_int,
    top: c_int,
    ratio: c_int,
    q_is_16: bool,
    scores: P,
    stride: i64,
    compact: IdCompact,
    s: S,
) Error!void {
    if (rows == 0) return;
    const stride_ok = switch (compact) {
        .expanded => validIdxKeyStride(top, ratio, key_stride),
        .i32 => top >= 1 and top <= 512 and ratio >= 1 and key_stride >= @as(i64, top) + ratio - 1,
        .u16 => top >= 1 and top <= 512 and ratio >= 1 and key_stride >= @divTrunc(@as(i64, top) + 1, 2) + ratio - 1,
    };
    if (!wmma12_arch or (kind != 1 and kind != 2) or !stride_ok or
        scores == null or stride < 64 or @rem(stride, 64) != 0 or stride > std.math.maxInt(c_int))
        return util.invalid("idxPrefillWmma12");
    const blocks: usize = @intCast(stride);
    const tiles = cdiv(rows, 64);
    const segs = @min(@max(cdiv(256, tiles), cdiv(blocks, 32768)), blocks / 64);
    const seg_blocks: c_int = @intCast(std.mem.alignForward(usize, cdiv(blocks, segs), 64));
    const q16_i: c_int = if (q_is_16) 1 else 0;
    const cmp_i: c_int = @backingInt(compact);
    var a: Args = .{};
    inline for (.{ ad(q), ad(pooled), ad(complete), ad(scores), stride, rows, top, seg_blocks, q16_i }) |v|
        try a.add(v);
    const k: usize = @intCast(kind - 1);
    try l.go(l.fnx_qsa.idx_keys_wmma12[k], dim(tiles, segs, 1), dim(256, 1, 1), 0, s, &a);
    var b: Args = .{};
    inline for (.{
        ad(scores), ad(q), ad(pooled), stride, ad(complete), ad(ends), ad(keys), key_stride, ad(count),
        ad(sparse), rows,  top,        ratio,  q16_i,        cmp_i,
    }) |v| try b.add(v);
    try l.go(l.fnx_qsa.idx_keys_select[k], dim(cdiv(rows, 4), 1, 1), dim(128, 1, 1), 0, s, &b);
}

/// Pack fp32 query activations `q32` (`n_elems`, multiple of 8) into fp16/bf16 `q16`.
pub fn packQ16(l: *const Launcher, q32: CF, q16: P, kind: c_int, n_elems: i64, s: S) Error!void {
    if (n_elems == 0) return;
    if (!wmma12_arch or (kind != 1 and kind != 2) or @rem(n_elems, 8) != 0) return util.invalid("packQ16");
    const n_vec8 = @divExact(n_elems, 8);
    var a: Args = .{};
    inline for (.{ ad(q32), ad(q16), n_vec8 }) |v| try a.add(v);
    const k: usize = @intCast(kind - 1);
    try l.go(l.fnx_qsa.pack_q16[k], dim(cdiv(n_vec8, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Dense causal WMMA12 QSA prefill (D=256, pre-packed q16, optional fused gate `qg` and EXL3 `suh` rot_in).
pub fn denseAttnWmma12(
    l: *const Launcher,
    q16: C,
    k: C,
    v: C,
    cache_kind: c_int,
    count: CI,
    sparse: CI,
    qg: C,
    suh: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (!wmma12_arch or (cache_kind != 1 and cache_kind != 2) or dims != 256 or @rem(heads, kv_heads) != 0)
        return util.invalid("denseAttnWmma12");
    const gqa = @divExact(heads, kv_heads);
    var a: Args = .{};
    inline for (.{
        ad(q16), ad(k), ad(v), ad(count), ad(sparse), ad(qg), ad(suh), ad(out), rows, heads, kv_heads, cap, scale,
    }) |x| try a.add(x);
    const ki: usize = @intCast(cache_kind - 1);
    try l.go(
        l.fnx_qsa.dense_attn_wmma12[ki],
        dim(cdiv(rows, 16), kv_heads, cdiv(gqa, 8)),
        dim(256, 1, 1),
        0,
        s,
        &a,
    );
}

/// 1-WG MinHash row clustering (rows <= 2048) writing `row_perm[0..rows-1]` to maximize BQ=8 block overlap.
pub fn clusterRows(
    l: *const Launcher,
    ids: CI,
    id_stride: i64,
    sparse: CI,
    row_perm: I,
    rows: c_int,
    top: c_int,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (!wmma12_arch or rows > 2048 or top < 1) return util.invalid("clusterRows");
    var a: Args = .{};
    inline for (.{ ad(ids), id_stride, ad(sparse), ad(row_perm), rows, top }) |x| try a.add(x);
    try l.go(l.fnx_qsa.cluster_rows, dim(1, 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Merge 8-row tiles of selected 4-token blocks (optionally permuted by `row_perm`, aligned by `row_phase` in 0..7).
pub fn buildUnion8(
    l: *const Launcher,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    row_perm: CI,
    union_blks: I,
    union_mask: P,
    union_len: I,
    tail_toks: I,
    tail_mask: P,
    tail_len: I,
    fallback_sparse: I,
    rows: c_int,
    top: c_int,
    max_union: c_int,
    row_phase: c_int,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (!wmma12_arch or top < 1 or max_union < top or max_union > 2048 or @rem(max_union, 8) != 0 or
        row_phase < 0 or row_phase > 7)
        return util.invalid("buildUnion8");
    var a: Args = .{};
    inline for (.{
        ad(ids),       id_stride,     ad(count),    ad(sparse),          ad(row_perm), ad(union_blks), ad(union_mask), ad(union_len),
        ad(tail_toks), ad(tail_mask), ad(tail_len), ad(fallback_sparse), rows,         top,            max_union,      row_phase,
    }) |x| try a.add(x);
    try l.go(l.fnx_qsa.build_union8, dim(cdiv(rows + row_phase, 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Quantize pre-packed 16-bit Q `[n_vecs, 256]` into per-vector OCP FP8 E4M3FN `q_fp8` + `q_scale` (gfx1201).
pub fn quantQFp8(l: *const Launcher, q16: C, q_fp8: P, q_scale: P, kind: c_int, n_vecs: i64, s: S) Error!void {
    if (n_vecs == 0) return;
    if (!wmma12_arch or (kind != 1 and kind != 2) or n_vecs < 0) return util.invalid("quantQFp8");
    var a: Args = .{};
    inline for (.{ ad(q16), ad(q_fp8), ad(q_scale), n_vecs }) |v| try a.add(v);
    const ki: usize = @intCast(kind - 1);
    try l.go(l.fnx_qsa.quant_q_fp8[ki], dim(cdiv(n_vecs, 8), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Quantize 16-bit K/V `[kv_heads, src_cap, 256]` prefix `0..n_kv` into compact `[kv_heads, n_kv, 256]` FP8 + scales.
pub fn quantKvFp8(
    l: *const Launcher,
    k: C,
    v: C,
    k_fp8: P,
    k_scale: P,
    v_fp8: P,
    v_scale: P,
    kind: c_int,
    kv_heads: c_int,
    src_cap: i64,
    n_kv: c_int,
    s: S,
) Error!void {
    if (n_kv == 0) return;
    if (!wmma12_arch or (kind != 1 and kind != 2) or kv_heads <= 0 or kv_heads > 65535 or n_kv < 0 or src_cap < n_kv)
        return util.invalid("quantKvFp8");
    const gx = cdiv(n_kv, 8);
    if (gx > 65535) return util.invalid("quantKvFp8");
    var a: Args = .{};
    inline for (.{ ad(k), ad(v), ad(k_fp8), ad(k_scale), ad(v_fp8), ad(v_scale), kv_heads, src_cap, n_kv }) |x|
        try a.add(x);
    const ki: usize = @intCast(kind - 1);
    try l.go(l.fnx_qsa.quant_kv_fp8[ki], dim(gx, kv_heads, 2), dim(256, 1, 1), 0, s, &a);
}

/// Block-union 8-row sparse FlashAttention (BQ=8 x GQA=8, BK=32, optional `row_perm`, `qg` gate, `suh` rot_in).
pub fn sparseUnion8Wmma12(
    l: *const Launcher,
    q16: C,
    k: C,
    v: C,
    cache_kind: c_int,
    row_perm: CI,
    union_blks: CI,
    union_mask: C,
    union_len: CI,
    tail_toks: CI,
    tail_mask: C,
    tail_len: CI,
    qg: C,
    suh: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    max_union: c_int,
    row_phase: c_int,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (!wmma12_arch or (cache_kind != 1 and cache_kind != 2) or dims != 256 or @rem(heads, kv_heads) != 0 or
        @rem(max_union, 8) != 0 or row_phase < 0 or row_phase > 7)
        return util.invalid("sparseUnion8Wmma12");
    const gqa = @divExact(heads, kv_heads);
    var a: Args = .{};
    inline for (.{
        ad(q16),       ad(k),        ad(v),     ad(row_perm), ad(union_blks), ad(union_mask), ad(union_len), ad(tail_toks),
        ad(tail_mask), ad(tail_len), ad(qg),    ad(suh),      ad(out),        rows,           heads,         kv_heads,
        cap,           scale,        max_union, row_phase,
    }) |x| try a.add(x);
    const ki: usize = @intCast(cache_kind - 1);
    try l.go(
        l.fnx_qsa.sparse_union8_wmma12[ki],
        dim(cdiv(rows + row_phase, 8), kv_heads, cdiv(gqa, 8)),
        dim(128, 1, 1),
        0,
        s,
        &a,
    );
}

/// Opt-in FP8 E4M3FN WMMA block-union 8-row sparse FlashAttention (`qsa_fp8=on`, gfx1201, pre-quantized Q & KV).
pub fn sparseUnion8Wmma12Fp8(
    l: *const Launcher,
    q_fp8: C,
    q_scale: CF,
    k_fp8: C,
    k_scale: CF,
    v_fp8: C,
    v_scale: CF,
    cache_kind: c_int,
    row_perm: CI,
    union_blks: CI,
    union_mask: C,
    union_len: CI,
    tail_toks: CI,
    tail_mask: C,
    tail_len: CI,
    qg: C,
    suh: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    max_union: c_int,
    row_phase: c_int,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (!wmma12_arch or (cache_kind != 1 and cache_kind != 2) or dims != 256 or @rem(heads, kv_heads) != 0 or
        @rem(max_union, 8) != 0 or row_phase < 0 or row_phase > 7)
        return util.invalid("sparseUnion8Wmma12Fp8");
    const gqa = @divExact(heads, kv_heads);
    var a: Args = .{};
    inline for (.{
        ad(q_fp8),      ad(q_scale),   ad(k_fp8),     ad(k_scale),   ad(v_fp8),    ad(v_scale), ad(row_perm), ad(union_blks),
        ad(union_mask), ad(union_len), ad(tail_toks), ad(tail_mask), ad(tail_len), ad(qg),      ad(suh),      ad(out),
        rows,           heads,         kv_heads,      cap,           scale,        max_union,   row_phase,
    }) |x| try a.add(x);
    const ki: usize = @intCast(cache_kind - 1);
    try l.go(
        l.fnx_qsa.sparse_union8_wmma12_fp8[ki],
        dim(cdiv(rows + row_phase, 8), kv_heads, cdiv(gqa, 8)),
        dim(128, 1, 1),
        0,
        s,
        &a,
    );
}

/// Per-row sparse gathered WMMA12 QSA prefill (D=256, GQA 8:1, 4-wave LDS merge; optional 16-bit Q, gate, `suh`).
pub fn sparseAttnWmma12(
    l: *const Launcher,
    q: C,
    k: C,
    v: C,
    cache_kind: c_int,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    qg: C,
    suh: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    skip_dense: bool,
    dual: bool,
    q_is_16: bool,
    s: S,
) Error!void {
    if (rows == 0) return;
    if (!wmma12_arch or (cache_kind != 1 and cache_kind != 2) or dims != 256 or @rem(heads, kv_heads) != 0)
        return util.invalid("sparseAttnWmma12");
    if (dual and cache_kind != 2) return util.invalid("sparseAttnWmma12");
    const gqa = @divExact(heads, kv_heads);
    var a: Args = .{};
    inline for (.{
        ad(q), ad(k), ad(v),    ad(ids), id_stride, ad(count),                            ad(sparse),                        ad(qg), ad(suh), ad(out),
        rows,  heads, kv_heads, cap,     scale,     @as(c_int, if (skip_dense) 1 else 0), @as(c_int, if (q_is_16) 1 else 0),
    }) |x| try a.add(x);
    const func = if (dual) l.fnx_qsa.sparse_attn_wmma12_dual_bf16 else l.fnx_qsa.sparse_attn_wmma12[@intCast(cache_kind - 1)];
    try l.go(func, dim(rows, kv_heads, cdiv(gqa, 8)), dim(128, 1, 1), 0, s, &a);
}

pub const SparsePairArgs = struct {
    q16: C,
    k: C,
    v: C,
    cache_kind: c_int,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    qg: C,
    suh: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    top: c_int,
    row_phase: c_int,
    compact: IdCompact = .expanded,
    /// Non-null: `q16` is raw interleaved (q, gate) rows, normed + rotated in registers as `fn_qk_rope_q16` would.
    q_norm: CF = null,
    eps: f32 = 0,
    theta: f32 = 0,
    qpos: CI = null,
};

/// Zero-LDS paired-row (BQ=2) inline-merge sparse FlashAttention (D=256, ratio=4, aligned by `row_phase` in 0..1).
pub fn sparsePairWmma12(l: *const Launcher, p: SparsePairArgs, s: S) Error!void {
    if (p.rows == 0) return;
    if (!wmma12_arch or (p.cache_kind != 1 and p.cache_kind != 2) or p.dims != 256 or @rem(p.heads, p.kv_heads) != 0 or
        p.top < 1 or p.row_phase < 0 or p.row_phase > 1 or (p.q_norm != null and p.qpos == null))
        return util.invalid("sparsePairWmma12");
    const cmp_i: c_int = @backingInt(p.compact);
    var a: Args = .{};
    inline for (.{
        ad(p.q16),    ad(p.k), ad(p.v), ad(p.ids),  p.id_stride, ad(p.count), ad(p.sparse), ad(p.qg),    ad(p.suh),
        ad(p.out),    p.rows,  p.heads, p.kv_heads, p.cap,       p.scale,     p.top,        p.row_phase, cmp_i,
        ad(p.q_norm), p.eps,   p.theta, ad(p.qpos),
    }) |x| try a.add(x);
    const ki: usize = @intCast(p.cache_kind - 1);
    const gqa = @divExact(p.heads, p.kv_heads);
    try l.go(
        l.fnx_qsa.sparse_pair_wmma12[ki],
        dim(cdiv(p.rows + p.row_phase, 8), p.kv_heads, cdiv(gqa, 8)),
        dim(128, 1, 1),
        0,
        s,
        &a,
    );
}

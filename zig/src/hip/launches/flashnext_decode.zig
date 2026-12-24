//! Flash Next decode/verify QSA (gfx12 VREG1 WMMA + fused gate, fast indexer, batched prep/scores/PLE) launches.

const std = @import("std");
const runtime = @import("../runtime.zig");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const kernels = @import("../kernels.zig");
const util = @import("util.zig");
const S = util.S;
const P = util.P;
const C = util.C;
const F = util.F;
const CF = util.CF;
const I = util.I;
const CI = util.CI;
const Args = util.Args;
const Error = util.Error;
const ad = util.ad;
const dim = util.dim;
const cdiv = util.cdiv;

pub const gfx12_arch = std.mem.eql(u8, kernels.arch, "gfx1200") or std.mem.eql(u8, kernels.arch, "gfx1201");

/// Device bytes per row of FnSelWork in flashnext/indexer_fast.hpp.
pub const sel_work_bytes: usize = 43072;

pub const Fns = struct {
    idx_scores_bf16_128_h4: Function,
    idx_select_1wg: Function,
    idx_sel_k1: Function,
    idx_sel_k2: Function,
    idx_sel_k3: Function,
    sparse_prep_at: Function,
    sparse_vreg1_gate: [2]Function,
    sparse_prep_batch: Function,
    idx_scores_batch_bf16_128_h4: Function,
    sparse_vreg1_gate_batch: [2]Function,
    sparse_prep_idx_sel_bf16: Function,
    ple_shift: Function,
    ple_conv_batch_bf16: Function,
    ple_conv_anchor_batch_bf16: Function,
    sparse_lanes8_batch_bf16: Function,
    /// Zero-initialized arrival counters shared by fused GDN/QSA decode kernels.
    flags: u64 = 0,

    pub const flags_cap: usize = 2048;
    const flags_total: usize = 4096;

    pub fn load(m: Module) Error!Fns {
        return .{
            .idx_scores_bf16_128_h4 = try m.function("tf_fn_idx_scores_bf16_128_h4"),
            .idx_select_1wg = try m.function("tf_fn_idx_select_1wg"),
            .idx_sel_k1 = try m.function("tf_fn_idx_sel_k1_hist"),
            .idx_sel_k2 = try m.function("tf_fn_idx_sel_k2_gather"),
            .idx_sel_k3 = try m.function("tf_fn_idx_sel_k3_finish"),
            .sparse_prep_at = try m.function("tf_fn_sparse_prep_at"),
            .sparse_vreg1_gate = .{
                try m.function("tf_fn_sparse_vreg1_gate_f16"),
                try m.function("tf_fn_sparse_vreg1_gate_bf16"),
            },
            .sparse_prep_batch = try m.function("tf_fn_sparse_prep_batch"),
            .idx_scores_batch_bf16_128_h4 = try m.function("tf_fn_idx_scores_batch_bf16_128_h4"),
            .sparse_vreg1_gate_batch = .{
                try m.function("tf_fn_sparse_vreg1_gate_batch_f16"),
                try m.function("tf_fn_sparse_vreg1_gate_batch_bf16"),
            },
            .sparse_prep_idx_sel_bf16 = try m.function("tf_fn_sparse_prep_idx_sel_bf16"),
            .ple_shift = try m.function("tf_fn_ple_shift"),
            .ple_conv_batch_bf16 = try m.function("tf_fn_ple_conv_batch_bf16"),
            .ple_conv_anchor_batch_bf16 = try m.function("tf_fn_ple_conv_anchor_batch_bf16"),
            .sparse_lanes8_batch_bf16 = try m.function("tf_fn_sparse_lanes8_batch_bf16"),
        };
    }

    pub fn initFlags(f: *Fns, r: *const runtime.Runtime) Error!void {
        var ptr: ?*anyopaque = null;
        if (r.api.hipMalloc(&ptr, flags_total * @sizeOf(u32)) != 0) return error.HipFailed;
        errdefer _ = r.api.hipFree(ptr);
        if (r.api.hipMemset(ptr, 0, flags_total * @sizeOf(u32)) != 0) return error.HipFailed;
        f.flags = @intFromPtr(ptr);
    }

    pub fn deinitFlags(f: *Fns, r: *const runtime.Runtime) void {
        if (f.flags != 0) {
            _ = r.api.hipFree(@ptrFromInt(f.flags));
            f.flags = 0;
        }
    }
};

/// Matches FnSparseSlot in flashnext/sparse_prep.hpp.
pub const FnSparseSlot = extern struct {
    kv_k: u64 = 0,
    kv_v: u64 = 0,
    raw: u64 = 0,
    pooled: u64 = 0,
    cap: c_int = 0,
    raw_cap: c_int = 0,
};

comptime {
    if (@sizeOf(FnSparseSlot) != 40) @compileError("FnSparseSlot ABI mismatch");
}

const FnSparseVreg1GateArgs = extern struct {
    q: u64,
    k: u64,
    v: u64,
    ids: u64,
    id_stride: i64,
    count: u64,
    sparse: u64,
    parts_o: u64,
    parts_ms: u64,
    qg: u64,
    out: u64,
    flags: u64,
    heads: c_int,
    kv_heads: c_int,
    cap: i64,
    scale: f32,
    parts: c_int,
};

/// Matches FnSparsePrepIdxArgs in flashnext/sparse_prep_idx.hpp.
pub const FnSparsePrepIdxArgs = extern struct {
    qg: u64 = 0,
    keys: u64 = 0,
    values: u64 = 0,
    idx: u64 = 0,
    q_norm: u64 = 0,
    k_norm: u64 = 0,
    iq_norm: u64 = 0,
    ik_norm: u64 = 0,
    pos: u64 = 0,
    complete: u64 = 0,
    ends: u64 = 0,
    q32: u64 = 0,
    kv_k: u64 = 0,
    kv_v: u64 = 0,
    raw: u64 = 0,
    pooled: u64 = 0,
    scores: u64 = 0,
    work: u64 = 0,
    keys_out: u64 = 0,
    count_out: u64 = 0,
    sparse_out: u64 = 0,
    score_stride: i64 = 0,
    key_stride: i64 = 0,
    rows: c_int = 0,
    heads: c_int = 0,
    kv_heads: c_int = 0,
    cap: c_int = 0,
    raw_cap: c_int = 0,
    nwg: c_int = 0,
    q_wgs: c_int = 0,
    do_qkv: c_int = 0,
    theta: f32 = 0,
    eps: f32 = 0,
    slots: u64 = 0,
};

comptime {
    if (@sizeOf(FnSparsePrepIdxArgs) != 232) @compileError("FnSparsePrepIdxArgs ABI mismatch");
}

/// Fast bf16 indexer scores (dims=128, heads=4), bit-exact to tf_fn_idx_scores.
pub fn idxScoresFastBf16(
    l: *const Launcher,
    q: CF,
    pooled: C,
    complete: CI,
    scores: F,
    rows: c_int,
    blocks: c_int,
    stride: i64,
    top: c_int,
    s: S,
) Error!void {
    if (blocks == 0) return;
    var a: Args = .{};
    inline for (.{ ad(q), ad(pooled), ad(complete), ad(scores), rows, stride, blocks, top }) |v| try a.add(v);
    try l.go(l.fnx_dec.idx_scores_bf16_128_h4, dim(cdiv(blocks, 8), rows, 1), dim(64, 1, 1), 0, s, &a);
}

/// Fast 11-bit top-512 select (1-WG for bound <= 8192, multi-WG with zeroed `work` past 8192), else tf_fn_idx_select.
pub fn idxSelectWork(
    l: *const Launcher,
    scores: CF,
    stride: i64,
    complete: CI,
    ends: CI,
    keys: I,
    key_stride: i64,
    count: I,
    sparse: I,
    rows: c_int,
    top: c_int,
    ratio: c_int,
    work: P,
    bound: c_int,
    s: S,
) Error!void {
    if (top == 512 and ratio == 4 and work != null and bound > 8192) {
        const nwg: c_int = if (bound <= 16384) 16 else 32;
        var a1: Args = .{};
        inline for (.{ ad(scores), stride, ad(complete), ad(work), top }) |v| try a1.add(v);
        try l.go(l.fnx_dec.idx_sel_k1, dim(nwg, rows, 1), dim(256, 1, 1), 0, s, &a1);
        var a2: Args = .{};
        inline for (.{ ad(scores), stride, ad(complete), ad(work), top }) |v| try a2.add(v);
        try l.go(l.fnx_dec.idx_sel_k2, dim(nwg, rows, 1), dim(256, 1, 1), 0, s, &a2);
        var a3: Args = .{};
        inline for (.{
            ad(scores), stride, ad(complete), ad(ends), ad(work), ad(keys), key_stride, ad(count), ad(sparse), top,
            ratio,
        }) |v| try a3.add(v);
        return l.go(l.fnx_dec.idx_sel_k3, dim(rows, 1, 1), dim(512, 1, 1), 0, s, &a3);
    }
    var a: Args = .{};
    inline for (.{
        ad(scores), stride, ad(complete), ad(ends), ad(keys), key_stride, ad(count), ad(sparse), top, ratio,
    }) |v| try a.add(v);
    if (top == 512) return l.go(l.fnx_dec.idx_select_1wg, dim(rows, 1, 1), dim(512, 1, 1), 0, s, &a);
    try l.go(l.fnx.idx_select, dim(rows, 1, 1), dim(1024, 1, 1), 0, s, &a);
}

/// Fused single-stream QSA decode prep (5 launches -> 1 launch) for hd=256, di=128, rotary=64.
pub fn sparsePrepAt(
    l: *const Launcher,
    qg: C,
    keys: C,
    values: C,
    idx: C,
    q_norm: CF,
    k_norm: CF,
    iq_norm: CF,
    ik_norm: CF,
    pos: CI,
    q32: F,
    iq: F,
    kv_k: P,
    kv_v: P,
    raw: P,
    pooled: P,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    iheads: c_int,
    cap: c_int,
    raw_cap: c_int,
    ratio: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if ((kind != 1 and kind != 2) or rows <= 0 or heads <= 0 or kv_heads <= 0 or iheads <= 0 or cap <= 0 or raw_cap <= 0 or ratio <= 0)
        return util.invalid("sparsePrepAt");
    if (((ad(values) | ad(kv_v)) & 15) != 0) return util.invalid("sparsePrepAt align");
    var a: Args = .{};
    inline for (.{
        ad(qg),   ad(keys), ad(values), ad(idx),  ad(q_norm), ad(k_norm), ad(iq_norm), ad(ik_norm), ad(pos),
        ad(q32),  ad(iq),   ad(kv_k),   ad(kv_v), ad(raw),    ad(pooled), kind,        rows,        heads,
        kv_heads, iheads,   cap,        raw_cap,  ratio,      theta,      eps,
    }) |v| try a.add(v);
    const total_waves: usize = @intCast(heads + 2 * kv_heads + iheads + 1);
    try l.go(l.fnx_dec.sparse_prep_at, dim(total_waves, rows, 1), dim(32, 1, 1), 0, s, &a);
}

/// Returns true and launches 1-kernel gfx12 WMMA VREG1 sparse attention + fused sigmoid gate, else false.
pub fn sparseAttentionGated(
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
    qg: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    dims: c_int,
    cap: i64,
    scale: f32,
    parts: c_int,
    s: S,
) Error!bool {
    const half_cache = cache_kind == 1 or cache_kind == 2;
    if (!gfx12_arch or !l.fuse or !half_cache or dims != 256 or kv_heads <= 0 or heads != kv_heads * 8) return false;
    const row_kv: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(kv_heads));
    if (l.fnx_dec.flags == 0 or parts <= 0 or parts > 32 or row_kv > Fns.flags_cap) return false;
    if (((ad(q) | ad(parts_o) | ad(qg) | ad(out)) & 15) != 0) return false;
    var gargs: Args = .{};
    try gargs.add(FnSparseVreg1GateArgs{
        .q = ad(q),
        .k = ad(k),
        .v = ad(v),
        .ids = ad(ids),
        .id_stride = id_stride,
        .count = ad(count),
        .sparse = ad(sparse),
        .parts_o = ad(parts_o),
        .parts_ms = ad(parts_ms),
        .qg = ad(qg),
        .out = ad(out),
        .flags = l.fnx_dec.flags,
        .heads = heads,
        .kv_heads = kv_heads,
        .cap = cap,
        .scale = scale,
        .parts = parts,
    });
    const kind: usize = @intCast(cache_kind - 1);
    try l.go(l.fnx_dec.sparse_vreg1_gate[kind], dim(kv_heads, rows, parts), dim(256, 1, 1), 0, s, &gargs);
    return true;
}

/// Multi-stream batched QSA decode prep (1 launch across all rows of M streams).
pub fn sparsePrepBatch(
    l: *const Launcher,
    qg: C,
    keys: C,
    values: C,
    idx: C,
    q_norm: CF,
    k_norm: CF,
    iq_norm: CF,
    ik_norm: CF,
    pos: CI,
    q32: F,
    iq: F,
    slots: u64,
    kind: c_int,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    iheads: c_int,
    ratio: c_int,
    theta: f32,
    eps: f32,
    s: S,
) Error!void {
    if ((kind != 1 and kind != 2) or rows <= 0 or heads <= 0 or kv_heads <= 0 or iheads <= 0 or ratio <= 0 or slots == 0)
        return util.invalid("sparsePrepBatch");
    if ((ad(values) & 15) != 0) return util.invalid("sparsePrepBatch align");
    var a: Args = .{};
    inline for (.{
        ad(qg),  ad(keys), ad(values), ad(idx), ad(q_norm), ad(k_norm), ad(iq_norm), ad(ik_norm), ad(pos),
        ad(q32), ad(iq),   slots,      kind,    heads,      kv_heads,   iheads,      ratio,       theta,
        eps,
    }) |v| try a.add(v);
    const total_waves: usize = @intCast(heads + 2 * kv_heads + iheads + 1);
    try l.go(l.fnx_dec.sparse_prep_batch, dim(total_waves, rows, 1), dim(32, 1, 1), 0, s, &a);
}

/// Multi-stream batched bf16 indexer scores (dims=128, heads=4) across all rows' pooled caches.
pub fn idxScoresBatchBf16(
    l: *const Launcher,
    q: CF,
    slots: u64,
    complete: CI,
    scores: F,
    rows: c_int,
    blocks: c_int,
    stride: i64,
    top: c_int,
    s: S,
) Error!void {
    if (blocks <= 0 or rows <= 0 or slots == 0) return util.invalid("idxScoresBatchBf16");
    var a: Args = .{};
    inline for (.{ ad(q), slots, ad(complete), ad(scores), rows, stride, blocks, top }) |v| try a.add(v);
    try l.go(l.fnx_dec.idx_scores_batch_bf16_128_h4, dim(cdiv(blocks, 8), rows, 1), dim(64, 1, 1), 0, s, &a);
}

/// Multi-stream batched gfx12 VREG1 WMMA sparse attention + fused Last-Split gate.
pub fn sparseAttentionGatedBatch(
    l: *const Launcher,
    q: CF,
    slots: u64,
    cache_kind: c_int,
    ids: CI,
    id_stride: i64,
    count: CI,
    sparse: CI,
    parts_o: F,
    parts_ms: F,
    qg: C,
    out: P,
    rows: c_int,
    heads: c_int,
    kv_heads: c_int,
    scale: f32,
    parts: c_int,
    s: S,
) Error!void {
    const row_kv: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(kv_heads));
    if (!gfx12_arch or !l.fuse or (cache_kind != 1 and cache_kind != 2) or slots == 0 or
        l.fnx_dec.flags == 0 or parts <= 0 or parts > 32 or row_kv > Fns.flags_cap or
        ((ad(q) | ad(parts_o) | ad(qg) | ad(out)) & 15) != 0)
        return util.invalid("sparseAttentionGatedBatch");
    var gargs: Args = .{};
    try gargs.add(FnSparseVreg1GateArgs{
        .q = ad(q),
        .k = 0,
        .v = 0,
        .ids = ad(ids),
        .id_stride = id_stride,
        .count = ad(count),
        .sparse = ad(sparse),
        .parts_o = ad(parts_o),
        .parts_ms = ad(parts_ms),
        .qg = ad(qg),
        .out = ad(out),
        .flags = l.fnx_dec.flags,
        .heads = heads,
        .kv_heads = kv_heads,
        .cap = 0,
        .scale = scale,
        .parts = parts,
    });
    try gargs.add(slots);
    const kind: usize = @intCast(cache_kind - 1);
    try l.go(l.fnx_dec.sparse_vreg1_gate_batch[kind], dim(kv_heads, rows, parts), dim(256, 1, 1), 0, s, &gargs);
}

/// Fused 5-to-1 BF16 QSA prep + indexer scores + 11-bit top-512 select (single-stream or batched via `slots`).
pub fn sparsePrepIdxSelBf16(l: *const Launcher, arg: FnSparsePrepIdxArgs, bound: usize, s: S) Error!void {
    if (arg.rows <= 0 or arg.rows > 64) return util.invalid("sparsePrepIdxSelBf16");
    if (arg.slots == 0 and (arg.raw_cap < arg.rows + 3 or @rem(arg.raw_cap, 4) != 0)) return util.invalid("sparsePrepIdxSelBf16");
    if (arg.work == 0 or arg.scores == 0 or arg.idx == 0) return util.invalid("sparsePrepIdxSelBf16");
    if (arg.do_qkv != 0) {
        if (arg.heads <= 0 or arg.kv_heads <= 0 or (arg.slots == 0 and arg.cap <= 0)) return util.invalid("sparsePrepIdxSelBf16");
        if (((arg.values | arg.kv_v) & 15) != 0) return util.invalid("sparsePrepIdxSelBf16 align");
    }
    if (((arg.idx | arg.raw) & 7) != 0) return util.invalid("sparsePrepIdxSelBf16 align");
    const nwg: c_int = if (bound <= 4096) 8 else if (bound <= 16384) 16 else 32;
    const q_wgs: c_int = if (arg.do_qkv != 0) @intCast(cdiv(@as(usize, @intCast(arg.heads)), 8)) else 0;
    const kv_wgs: c_int = if (arg.do_qkv != 0) @intCast(cdiv(@as(usize, @intCast(2 * arg.kv_heads + 1)), 8)) else 1;
    var call = arg;
    call.nwg = nwg;
    call.q_wgs = q_wgs;
    var a: Args = .{};
    try a.add(call);
    const gx: usize = @intCast(nwg + q_wgs + kv_wgs);
    const gy: usize = @intCast(arg.rows);
    try l.go(l.fnx_dec.sparse_prep_idx_sel_bf16, dim(gx, gy, 1), dim(256, 1, 1), 0, s, &a);
}

/// In-graph PLE conv tail shift from deferred anchor `prev_n` / `prev_idx`.
pub fn pleShift(
    l: *const Launcher,
    cin: u64,
    tail_buf: u64,
    dev_prev_n: u64,
    dev_prev_idx: u64,
    slot: c_int,
    max_window: c_int,
    tail_rows: c_int,
    row_u32s: c_int,
    flush_to_tail: c_int,
    s: S,
) Error!void {
    if (row_u32s <= 0 or tail_rows <= 0 or tail_rows > 16) return util.invalid("pleShift");
    var a: Args = .{};
    inline for (.{ cin, tail_buf, dev_prev_n, dev_prev_idx, slot, max_window, tail_rows, row_u32s, flush_to_tail }) |v| try a.add(v);
    try l.go(l.fnx_dec.ple_shift, dim(cdiv(row_u32s, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

/// Batched single-token multi-stream BF16 PLE conv + in-place 1-row tail shift.
pub fn pleConvBatchBf16(
    l: *const Launcher,
    tails: u64,
    cur: C,
    weight: CF,
    gated: C,
    h: C,
    out: P,
    rows: c_int,
    width: c_int,
    taps: c_int,
    dilation: c_int,
    s: S,
) Error!void {
    if (rows <= 0 or rows > 65535 or width <= 0 or (width & 7) != 0 or taps <= 0 or dilation <= 0 or tails == 0)
        return util.invalid("pleConvBatchBf16");
    if (((ad(cur) | ad(gated) | ad(h) | ad(out)) & 15) != 0) return util.invalid("pleConvBatchBf16 align");
    var a: Args = .{};
    inline for (.{ tails, ad(cur), ad(weight), ad(gated), ad(h), ad(out), rows, width, taps, dilation }) |v| try a.add(v);
    try l.go(l.fnx_dec.ple_conv_batch_bf16, dim(cdiv(width >> 3, 256), rows, 1), dim(256, 1, 1), 0, s, &a);
}

/// Batched multi-row anchored BF16 PLE shift + scatter + conv + single-row tail commit.
pub fn pleConvAnchorBatchBf16(
    l: *const Launcher,
    cins: u64,
    tails: u64,
    first: u64,
    count: u64,
    dev_prev_n: u64,
    dev_prev_idx: u64,
    cur: C,
    weight: CF,
    gated: C,
    h: C,
    out: P,
    slots: c_int,
    max_window: c_int,
    width: c_int,
    taps: c_int,
    dilation: c_int,
    s: S,
) Error!void {
    if (slots <= 0 or slots > 65535 or max_window <= 0 or width <= 0 or (width & 7) != 0 or taps <= 0 or dilation <= 0 or cins == 0 or tails == 0)
        return util.invalid("pleConvAnchorBatchBf16");
    if (((ad(cur) | ad(gated) | ad(h) | ad(out)) & 15) != 0) return util.invalid("pleConvAnchorBatchBf16 align");
    var a: Args = .{};
    inline for (.{ cins, tails, first, count, dev_prev_n, dev_prev_idx, ad(cur), ad(weight), ad(gated), ad(h), ad(out), slots, max_window, width, taps, dilation }) |v| try a.add(v);
    try l.go(l.fnx_dec.ple_conv_anchor_batch_bf16, dim(cdiv(@as(usize, @intCast(width >> 3)), 256), slots, 1), dim(256, 1, 1), 0, s, &a);
}

/// Multi-stream batched group-8 BF16 sparse_lanes + sparse_merge (bit-exact to per-stream fn_sparse_attention).
pub fn sparseAttentionLanesBatchBf16(
    l: *const Launcher,
    q: CF,
    slots: u64,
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
    scale: f32,
    parts: c_int,
    s: S,
) Error!void {
    if (rows <= 0 or slots == 0 or dims <= 0 or dims > 256 or @rem(dims, 8) != 0 or @rem(heads, kv_heads) != 0 or @divExact(heads, kv_heads) != 8 or parts <= 0)
        return util.invalid("sparseAttentionLanesBatchBf16");
    if (((ad(q) | ad(parts_o)) & 15) != 0) return util.invalid("sparseAttentionLanesBatchBf16 align");
    var c: Args = .{};
    inline for (.{ ad(q), slots, ad(ids), id_stride, ad(count), ad(sparse), ad(parts_o), ad(parts_ms), heads, kv_heads, dims, scale, parts }) |v| try c.add(v);
    try l.go(l.fnx_dec.sparse_lanes8_batch_bf16, dim(kv_heads, rows, parts), dim(64, 1, 1), 0, s, &c);
    var b: Args = .{};
    inline for (.{ ad(parts_o), ad(parts_ms), ad(out), heads, dims, parts }) |v| try b.add(v);
    try l.go(l.fnx.sparse_merge, dim(heads, rows, 1), dim(256, 1, 1), 0, s, &b);
}

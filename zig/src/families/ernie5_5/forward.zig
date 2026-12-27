//! ERNIE 5.5's blocks on one GPU for one stream's rows p0 .. p0 + n - 1, in the layer gates' order, state by position.
const std = @import("std");
const cuda = @import("cuda");
const hca_cuda = @import("cuda_hca.zig");
const hca = @import("hca.zig");
const index_cuda = @import("cuda_index.zig");
const mhc_cuda = @import("cuda_mhc.zig");
const moe_cuda = @import("cuda_moe.zig");
const window = index_cuda.window;
const key = index_cuda.key;
const state = @import("state.zig");
const weights = @import("weights.zig");
const Config = @import("config.zig").Config;

/// The modules a block launches from, and the lane's split-K partials (partBytes of its widest call).
pub const Kernels = struct {
    d: *const cuda.Driver,
    lane: *const cuda.qmmf.Lane,
    bf16_prompt: ?*const cuda.qmmf.Lane = null,
    bulk: ?*const @import("qmmf_bulk.zig").Bulk = null,
    norms: *const cuda.norms.Norms,
    mla: *const cuda.mla.Mla,
    attn: ?*const hca_cuda.Attn = null, // the HCA attention, not loaded where only DSA runs
    act: ?*const cuda.act_rows.ActRows = null, // SiTU, for the feed-forward
    mhc: ?*const mhc_cuda.Mhc = null, // the hyper connections
    hca: *const hca_cuda.Hca,
    part: u64,

    pub fn mm(k: Kernels, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: cuda.qmmf.Weight, y: u64, out: cuda.qmmf.Out) !void {
        const lane = @import("qmmf_bf16.zig").laneFor(k.lane, k.bf16_prompt, m, w, out, ldx);
        if (k.bulk) |b| return b.matmulOut(lane, s, x, ldx, m, w, y, out, k.part);
        try lane.matmulOut(s, x, ldx, m, w, y, out, k.part);
    }

    /// Rows `height` of `width` bytes from src (pitch sp) to dst (pitch dp), on s.
    pub fn copy2d(k: Kernels, s: cuda.Stream, src: u64, sp: usize, dst: u64, dp: usize, width: usize, height: usize) !void {
        const p: cuda.abi.Memcpy2D = .{ .src = src, .src_pitch = sp, .dst = dst, .dst_pitch = dp, .width = width, .height = height };
        try k.d.check(k.d.api.cuMemcpy2DAsync_v2(&p, s.handle), "cuMemcpy2DAsync");
    }

    /// out (bf16 [n]) = two fp32 halves [2][n] added in order: the lane's reduce over 2 slices, scale 1.
    fn addHalves(k: Kernels, s: cuda.Stream, halves: u64, out: u64, n: usize) !void {
        var a: cuda.Args = .{};
        a.add(halves);
        a.add(out);
        a.add(@as(i64, @intCast(n)));
        a.add(@as(i32, 2));
        a.add(@as(f32, 1));
        try cuda.launch.launch(k.lane.reduce[0], .{ .grid = .{ .x = @intCast((n + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    }
};

/// An HCA call's device buffers: the stream's state, the positions and key lists, and work rows for n rows.
pub const HcaBufs = struct {
    store: u64, // bf16 [store.rows()][512]: the compressed rows, then the window keys' ring (state.Store.windowRow)
    st: u64, // fp32 [store.stRing()][2 x 512]: the compressor's kv and score, a ring row a position (state.Store.stRow)
    st_wrap: u64 = 0, // fp32 [n][2 x 512]: the compressor's rows of a call that wraps its ring, before they go there
    pos: u64, // i32: p0, the first row's position
    block_pos: u64, // i32: the first finished block's first position, 128 state.blocks(p0, n).first
    tok: u64, // i32 [n][w]: each row's keys (state.Store.lists), counts in cnt
    cnt: u64,
    freq: u64, // f32 [32]: YaRN's inverse frequencies
    qr: u64,
    kv: u64,
    qrn: u64,
    kvn: u64,
    q: u64,
    qn: u64,
    o: u64,
    ov: u64,
    oi: u64,
    zt: u64,
    z: u64,
    g: u64,
    y: u64,
    halves: u64, // fp32 [2][n][hidden]
    parts: cuda.mla.Partials,
};

/// The list width and chunks an HCA call over `n` rows from p0 takes.
pub const Lists = struct { w: usize, nch: usize };

/// What every rank of an HCA block runs alike: q's and kv's down projections and norms, window keys, the compressor.
pub fn hcaShared(k: Kernels, s: cuda.Stream, c: *const Config, w: *const weights.Hca, store: state.Store, b: HcaBufs, h: u64, p0: u64, n: usize) !void {
    const a = c.hca;
    const hidden: usize = c.hidden;
    const hd: usize = a.head_dim;
    const eps: f32 = @floatCast(c.eps);
    if (hd != hca.head_dim or p0 + n > store.positions or (store.chunk != 0 and n > store.chunk)) return error.HcaShape;
    try k.mm(s, h, hidden, n, w.q_down, b.qr, .bf16);
    try k.mm(s, h, hidden, n, w.kv, b.kv, .bf16);
    try k.norms.rms(s, b.qr, .bf16, w.q_norm, b.qrn, .bf16, n, a.q_lora, eps);
    try k.norms.rms(s, b.kv, .bf16, w.kv_norm, b.kvn, .bf16, n, hd, eps);
    // the window's keys: kvn's rows at their positions' ring rows, their rope dims turned
    for (state.pieces(p0, n, store.windowRing())) |pc| {
        if (pc.n == 0) continue;
        const win = b.store + (store.compressed() + pc.at) * hd * 2;
        try k.copy2d(s, b.kvn + pc.off * hd * 2, pc.n * hd * 2, win, pc.n * hd * 2, pc.n * hd * 2, 1);
        try k.mla.rope(s, .{ .x = win + hca.nope * 2, .x_row = hd, .x_head = 0, .out = win + hca.nope * 2, .o_row = hd, .o_head = 0 }, pc.n, 1, b.pos + pc.off * 4, b.freq, 1);
    }
    // the compressor: kv and score in fp32 at their positions' ring rows (one product, its rows moved if they wrap)
    const row = 2 * hd * 4;
    const sp = state.pieces(p0, n, store.stRing());
    if (sp[1].n == 0) {
        try k.mm(s, h, hidden, n, w.ckv, b.st + sp[0].at * row, .f32);
    } else {
        if (b.st_wrap == 0) return error.HcaShape;
        try k.mm(s, h, hidden, n, w.ckv, b.st_wrap, .f32);
        for (sp) |pc| try k.copy2d(s, b.st_wrap + pc.off * row, pc.n * row, b.st + pc.at * row, pc.n * row, pc.n * row, 1);
    }
    // each block the rows finish, from its 128 ring rows (whole blocks lie in a row: the ring is whole blocks)
    const done = state.blocks(p0, n);
    for (state.pieces(done.first * hca.ratio, done.count * hca.ratio, store.stRing())) |pc| {
        if (pc.n == 0) continue;
        const j = pc.off / hca.ratio;
        try k.hca.compress(s, b.st + pc.at * row, w.ape, w.c_norm, b.freq, b.block_pos + pc.off * 4, b.store + (done.first + j) * hd * 2, .{ .rows = pc.n / hca.ratio }, eps);
    }
}

/// An HCA block over h (bf16 [n][hidden]) into out (bf16 [n][hidden]), the stream's store and st updated by position.
pub fn hcaAttention(k: Kernels, s: cuda.Stream, c: *const Config, w: *const weights.Hca, store: state.Store, b: HcaBufs, h: u64, out: u64, p0: u64, n: usize, l: Lists) !void {
    try hcaShared(k, s, c, w, store, b, h, p0, n);
    try hcaAttend(k, s, c, w, b, out, n, l);
}

/// After the shared rows (qrn): q, the attention over each row's list of the store's keys, then the output side.
pub fn hcaAttend(k: Kernels, s: cuda.Stream, c: *const Config, w: *const weights.Hca, b: HcaBufs, out: u64, n: usize, l: Lists) !void {
    const a = c.hca;
    const hidden: usize = c.hidden;
    const hd: usize = a.head_dim;
    const ql: usize = a.q_lora;
    const heads: usize = a.heads;
    const groups: usize = a.o_groups;
    const ol: usize = a.o_lora;
    const eps: f32 = @floatCast(c.eps);
    try k.mm(s, b.qrn, ql, n, w.q_up, b.q, .bf16);
    // q: each head's weightless RMSNorm (bf16), then its dims 448 .. 511 turned at its position (bf16 again)
    try k.norms.rms(s, b.q, .bf16, null, b.qn, .bf16, n * heads, hd, eps);
    const qrope = b.qn + hca.nope * 2;
    try k.mla.rope(s, .{ .x = qrope, .x_row = heads * hd, .x_head = hd, .out = qrope, .o_row = heads * hd, .o_head = hd }, n, heads, b.pos, b.freq, 1);
    const scale: f32 = @floatCast(1 / @sqrt(@as(f64, @floatFromInt(hd))));
    const attn = k.attn orelse return error.NoHcaAttention;
    try attn.attend(k.mla, s, b.qn, b.store, b.tok, b.cnt, w.sinks, b.parts, b.o, .{ .rows = n, .heads = heads, .w = l.w, .nch = l.nch }, scale);
    try k.hca.vha(s, b.o, w.u, w.v, b.ov, n, hd);
    try k.hca.invRope(s, b.ov, b.freq, b.pos, b.oi, n);
    // wo_a: group g's heads into z's columns o_lora g .., then the gate and wo_b's halves added
    for (w.wa, 0..) |wg, g| {
        try k.mm(s, b.oi + g * (heads / groups) * hd * 2, heads * hd, n, wg, b.zt, .bf16);
        try k.copy2d(s, b.zt, ol * 2, b.z + g * ol * 2, groups * ol * 2, ol * 2, n);
    }
    try k.mm(s, b.qrn, ql, n, w.gate, b.g, .bf16);
    try k.hca.outGate(s, b.z, b.g, b.y, n * groups * ol);
    for (w.wb, 0..) |wh, part| try k.mm(s, b.y + part * (groups / 2) * ol * 2, groups * ol, n, wh, b.halves + part * n * hidden * 4, .f32);
    try k.addHalves(s, b.halves, out, n * hidden);
}

/// The DSA modules beyond the HCA block's: the indexer's q rows, its scores and top-k, and its keys and list merge.
pub const DsaKernels = struct {
    qk: *const cuda.qk_rows.QkRows,
    si: *const cuda.sparse_index.SparseIndex,
    topk: *const cuda.topk_rows.TopkRows,
    index: *const index_cuda.Index,
};

/// The indexer's scores and top-k a launch at most: a longer call takes them in turn through one such scores buffer.
pub const score_rows = 256;

/// A DSA call's device buffers: the stream's latent rows and index keys by position, positions, work rows for n rows.
pub const DsaBufs = struct {
    cache: u64, // bf16 [positions][kv_lora + rope] latent rows, rope dims turned (on pages: its layer's part of page 0)
    pages: window.Pages = .{}, // the stream's table when its latent rows are on pool pages
    ids: []const u32 = &.{}, // the table's page ids on the host, for the rows a call writes
    pool_pages: usize = 0, // the pool's pages (page ids below it)
    ixk: u64, // bf16 [positions][128]: a position's index key
    pos: u64, // i32 [n]: rows p0 .. p0 + n - 1's positions
    icnt: u64, // i32 [n]: each row's keys before its window, max(0, p + 1 - 128)
    inv: u64, // f32 [32]: the plain RoPE's inverse frequencies
    qr: u64,
    qrn: u64,
    kv: u64,
    kvc: u64,
    kvn: u64,
    q: u64,
    qa: u64,
    ixk_raw: u64,
    qi_raw: u64,
    qi: u64,
    wts: u64,
    scores: u64, // fp32 [min(n, score_rows)][p0 + n]
    score_rows: usize = score_rows, // the rows a scores launch takes (0: the call's n at once)
    picks: u64,
    picked: u64,
    tok: u64,
    cnt: u64,
    ol: u64,
    o: u64,
    ov: u64,
    g: u64,
    y: u64,
    halves: u64, // fp32 [2][n][hidden]
    parts: cuda.mla.Partials,
};

/// The rows [first, first + count) of a call whose indexer scores and picks a rank makes: all, or its share at world 2.
pub const Rows = struct { first: usize, count: usize };

/// The rows `rank` picks: a prompt chunk's ceil(n / 2), rank 0's first; alone or a verify window (n <= verify), all.
pub fn indexRows(n: usize, rank: ?usize, verify: usize) Rows {
    const r = rank orelse return .{ .first = 0, .count = n };
    if (n <= verify) return .{ .first = 0, .count = n };
    const half = (n + 1) / 2;
    return if (r == 0) .{ .first = 0, .count = half } else .{ .first = half, .count = n - half };
}

test "indexRows: a prompt chunk's rows in halves at world 2, rank 0's first; alone or a verify window, all of them" {
    const eq = std.testing.expectEqual;
    try eq(Rows{ .first = 0, .count = 1024 }, indexRows(1024, null, 8));
    try eq(Rows{ .first = 0, .count = 8 }, indexRows(8, 1, 8));
    try eq(Rows{ .first = 0, .count = 5 }, indexRows(9, 0, 8));
    try eq(Rows{ .first = 5, .count = 4 }, indexRows(9, 1, 8));
    try eq(Rows{ .first = 512, .count = 512 }, indexRows(1024, 1, 8));
}

/// What every rank of a DSA block runs alike: q_a and its norm, the latent rows, the indexer's keys, `own` rows' picks.
pub fn dsaShared(k: Kernels, x: DsaKernels, s: cuda.Stream, c: *const Config, w: *const weights.Dsa, positions: u64, b: DsaBufs, h: u64, p0: u64, n: usize, own: Rows) !void {
    const m = c.mla;
    const ix = c.index;
    const hidden: usize = c.hidden;
    const ql: usize = m.q_lora;
    const kl: usize = m.kv_lora;
    const row: usize = kl + m.rope;
    const eps: f32 = @floatCast(c.eps);
    if (p0 + n > positions or ix.dim != key.head_dim or own.first + own.count > n) return error.DsaShape;
    try k.mm(s, h, hidden, n, w.q_a, b.qr, .bf16);
    try k.mm(s, h, hidden, n, w.kv_a, b.kv, .bf16);
    try k.norms.rms(s, b.qr, .bf16, w.q_norm, b.qrn, .bf16, n, ql, eps);
    // the latent rows: kv_a's first kv_lora normed, its rope dims turned at the row's position, a page's run at a time
    try k.copy2d(s, b.kv, row * 2, b.kvc, kl * 2, kl * 2, n);
    try k.norms.rms(s, b.kvc, .bf16, w.kv_norm, b.kvn, .bf16, n, kl, eps);
    const pg = b.pages;
    if (pg.pt != 0 and (pg.rows == 0 or b.ids.len * pg.rows < p0 + n)) return error.DsaShape;
    var off: usize = 0;
    while (off < n) {
        const p = p0 + off;
        const run = if (pg.pt == 0) n else @min(n - off, pg.rows - p % pg.rows);
        const at = if (pg.pt == 0) p else b.ids[p / pg.rows] * pg.step + p % pg.rows;
        const crow = b.cache + at * row * 2;
        try k.copy2d(s, b.kvn + off * kl * 2, kl * 2, crow, row * 2, kl * 2, run);
        try k.mla.rope(s, .{ .x = b.kv + (off * row + kl) * 2, .x_row = row, .x_head = 0, .out = crow + kl * 2, .o_row = row, .o_head = 0 }, run, 1, b.pos + off * 4, b.inv, 1);
        off += run;
    }
    // the indexer: keys at their positions, q turned, fp32 weights, scores over every key so far, top-k, window
    try k.mm(s, h, hidden, n, w.ix_k, b.ixk_raw, .bf16);
    try x.index.keys(s, b.ixk_raw, w.k_w, w.k_b, b.ixk + p0 * ix.dim * 2, b.pos, b.inv, .{ .rows = n });
    try k.mm(s, b.qrn, ql, n, w.ix_q, b.qi_raw, .bf16);
    const src: cuda.qk_rows.Src = .{ .q = b.qi_raw, .q_ld = @intCast(ix.heads * ix.dim), .q_hs = @intCast(ix.dim), .k = 0, .k_ld = 0, .k_hs = 0 };
    try x.qk.rowsFrom(s, src, .{ .h = ix.heads, .hk = 0, .dim = ix.dim }, .{ .inv = b.inv, .rot = cuda.mla.rope_width }, b.pos, null, .{ .q = b.qi, .k = 0, .v = 0 }, n);
    try k.mm(s, h, hidden, n, w.ix_w, b.wts, .f32);
    const ix_scale: f32 = @floatCast(1 / @sqrt(@as(f64, @floatFromInt(@as(usize, ix.dim) * ix.heads))));
    // score_rows rows a turn, each over the keys its rows count (a row's scores and picks do not depend on the others)
    const step = if (b.score_rows == 0) n else b.score_rows;
    const end = own.first + own.count;
    var r0: usize = own.first;
    while (r0 < end) : (r0 += step) {
        const nr = @min(step, end - r0);
        const ln = p0 + r0 + nr;
        const sh: cuda.sparse_index.Scores = .{ .rows = nr, .n = ln, .h = ix.heads, .hk = 1, .ks = ix.dim, .ld = ln, .scale = ix_scale };
        const q = b.qi + r0 * ix.heads * ix.dim * 2;
        const wq = b.wts + r0 * ix.heads * 4;
        const cnt = b.icnt + r0 * 4;
        // A prompt chunk shares each key across heads and rows, a long conversation's verify window across heads.
        if (nr > cuda.sparse_index.r8_rows) {
            try x.si.runScoresR8(s, q, b.ixk, wq, cnt, b.scores, sh);
        } else {
            try if (ln < index_cuda.long_keys) x.si.runScores(s, q, b.ixk, wq, cnt, b.scores, sh) else x.si.runScoresR1(s, q, b.ixk, wq, cnt, b.scores, sh);
        }
        try x.topk.run(s, b.scores, cnt, b.picks + r0 * window.topk * 4, b.picked + r0 * 4, .{ .rows = nr, .ld = ln, .k = window.topk });
    }
}

/// The n rows' key lists from every row's picks (dsaShared's, gathered at world 2) and the window before each row.
pub fn dsaLists(x: DsaKernels, s: cuda.Stream, b: DsaBufs, n: usize) !void {
    const list = window.topk + window.window;
    try x.index.merge(s, b.picks, b.picked, b.pos, b.tok, b.cnt, .{ .rows = n, .k = window.topk, .w = list }, b.pages, b.pool_pages);
}

/// The sparse attention's chunks a full list takes.
fn dsaChunks() usize {
    return (window.topk + window.window + chunk - 1) / chunk;
}

/// A DSA block over h (bf16 [n][hidden]) into out, the stream's latent rows and index keys written by position.
pub fn dsaAttention(k: Kernels, x: DsaKernels, s: cuda.Stream, c: *const Config, w: *const weights.Dsa, positions: u64, b: DsaBufs, h: u64, out: u64, p0: u64, n: usize) !void {
    const m = c.mla;
    const hidden: usize = c.hidden;
    const ql: usize = m.q_lora;
    const kl: usize = m.kv_lora;
    const row: usize = kl + m.rope;
    const nope: usize = m.nope;
    const qh: usize = nope + m.rope;
    const vd: usize = m.value;
    const heads: usize = m.heads;
    const nch = dsaChunks();
    try dsaShared(k, x, s, c, w, positions, b, h, p0, n, .{ .first = 0, .count = n });
    try dsaLists(x, s, b, n);
    // q absorbed into the latent, its rope dims turned after it
    try k.mm(s, b.qrn, ql, n, w.q_b, b.q, .bf16);
    try k.mla.absorbQ(s, b.q, qh, w.wk, b.qa, row, n, heads, nope, kl);
    try k.mla.rope(s, .{ .x = b.q + nope * 2, .x_row = heads * qh, .x_head = qh, .out = b.qa + kl * 2, .o_row = heads * row, .o_head = row }, n, heads, b.pos, b.inv, 1);
    // the sparse attention over each row's list with the sinks, the expand, VHA, the gate, o_proj's halves added
    const scale: f32 = @floatCast(1 / @sqrt(@as(f64, @floatFromInt(qh))));
    try k.mla.chunksOn(s, b.qa, b.cache, b.pos, .{ .tokens = b.tok, .counts = b.cnt, .w = window.topk + window.window, .sparse = true }, b.parts, n, heads, nch, scale);
    try k.mla.mergeSink(s, b.parts, w.sinks, b.ol, n, heads, nch);
    try k.mla.expandV(s, b.ol, w.wv, b.o, n, heads, vd, kl);
    try k.hca.vha(s, b.o, w.u, w.v, b.ov, n, vd);
    try k.mm(s, b.qrn, ql, n, w.gate, b.g, .bf16);
    try k.hca.outGate(s, b.ov, b.g, b.y, n * heads * vd);
    for (w.wo, 0..) |wh, part| try k.mm(s, b.y + part * (heads / 2) * vd * 2, heads * vd, n, wh, b.halves + part * n * hidden * 4, .f32);
    try k.addHalves(s, b.halves, out, n * hidden);
}

/// A rank's DSA work rows for n rows of its heads.
pub const DsaRankBufs = struct { q: u64, qa: u64, ol: u64, o: u64, ov: u64, g: u64, y: u64, parts: cuda.mla.Partials };

/// Rank i's DSA from the shared rows (dsaShared): q absorbed, attention, expand, its z part (no `sp`: up to o).
pub fn dsaRankFront(k: Kernels, x: SplitKernels, s: cuda.Stream, c: *const Config, w: *const weights.Dsa, b: DsaBufs, r: DsaRankBufs, sp: ?SplitBufs, i: usize, n: usize) !void {
    const m = c.mla;
    const kl: usize = m.kv_lora;
    const row: usize = kl + m.rope;
    const nope: usize = m.nope;
    const qh: usize = nope + m.rope;
    const vd: usize = m.value;
    const rh: usize = m.heads / 2;
    const nch = dsaChunks();
    try k.mm(s, b.qrn, m.q_lora, n, w.q_b_ranks[i], r.q, .bf16);
    try k.mla.absorbQ(s, r.q, qh, w.wk + i * rh * nope * kl * 2, r.qa, row, n, rh, nope, kl);
    try k.mla.rope(s, .{ .x = r.q + nope * 2, .x_row = rh * qh, .x_head = qh, .out = r.qa + kl * 2, .o_row = rh * row, .o_head = row }, n, rh, b.pos, b.inv, 1);
    const scale: f32 = @floatCast(1 / @sqrt(@as(f64, @floatFromInt(qh))));
    try k.mla.chunksOn(s, r.qa, b.cache, b.pos, .{ .tokens = b.tok, .counts = b.cnt, .w = window.topk + window.window, .sparse = true }, r.parts, n, rh, nch, scale);
    try k.mla.mergeSink(s, r.parts, w.sinks + i * rh * 4, r.ol, n, rh, nch);
    try k.mla.expandV(s, r.ol, w.wv + i * rh * vd * kl * 2, r.o, n, rh, vd, kl);
    if (sp) |t| try hca_cuda.vhaZPartWith(x.z, s, r.o, w.u + i * rh * hca.vha_rank * 2, t.zparts + i * n * vd * hca.vha_rank * 4, n, vd, rh);
}

/// Rank i's DSA from z, or its rows mixed in ov, to its o_proj half in fp32.
pub fn dsaRankBack(k: Kernels, x: SplitKernels, s: cuda.Stream, c: *const Config, w: *const weights.Dsa, b: DsaBufs, r: DsaRankBufs, sp: SplitBufs, z: hca_cuda.Mixed, i: usize, n: usize) !void {
    const m = c.mla;
    const vd: usize = m.value;
    const rh: usize = m.heads / 2;
    const v = w.v + i * rh * hca.vha_rank * 2;
    switch (z) {
        .sum => |single| try hca_cuda.vhaOutPartWith(x.out, s, r.o, v, single, r.ov, n, vd, rh),
        .slots => try hca_cuda.gatheredWith(x.gathered, s, r.o, v, sp.zparts, r.ov, n, vd, rh, null),
        .done => {},
    }
    try k.mm(s, b.qrn, m.q_lora, n, w.gate_ranks[i], r.g, .bf16);
    try k.hca.outGate(s, r.ov, r.g, r.y, n * rh * vd);
    try k.mm(s, r.y, rh * vd, n, w.wo[i], sp.halves + i * n * @as(usize, c.hidden) * 4, .f32);
}

/// Keys a chunk of the sparse tiles (common/mla.cuh).
const chunk = 512;

/// A dense feed-forward call's work rows for n rows: gate, up, SiTU, the fp32 halves of down.
pub const DenseBufs = struct { g: u64, u: u64, a: u64, halves: u64 };

/// A dense layer's SiTU-GLU over h into out (bf16 [n][hidden]): down's inputs as the two ranks' halves, added in fp32.
pub fn denseFfn(k: Kernels, s: cuda.Stream, c: *const Config, w: *const weights.Dense, b: DenseBufs, h: u64, out: u64, n: usize) !void {
    const act = k.act orelse return error.NoSitu;
    const hidden: usize = c.hidden;
    const inter: usize = c.moe.dense_inter;
    try k.mm(s, h, hidden, n, w.gate, b.g, .bf16);
    try k.mm(s, h, hidden, n, w.up, b.u, .bf16);
    try act.situ(s, b.g, inter, b.u, inter, b.a, null, n, inter, @floatCast(c.situ_beta), @floatCast(c.situ_linear_beta));
    for (w.down, 0..) |wd, part| try k.mm(s, b.a + part * (inter / 2) * 2, inter, n, wd, b.halves + part * n * hidden * 4, .f32);
    try k.addHalves(s, b.halves, out, n * hidden);
}

/// mHC's constants from the config: rms_norm_eps for the mixes' and the sublayer's norms, hc_eps, the Sinkhorn steps.
pub fn mhcParams(c: *const Config) mhc_cuda.mhc.Params {
    const eps: f32 = @floatCast(c.eps);
    return .{ .rms_eps = eps, .hc_eps = @floatCast(c.hc.eps), .norm_eps = eps, .iters = c.hc.sinkhorn };
}

/// A side's mixes for n rows: post [n][4], comb [n][4][4] fp32; up to mix_rows rows, pre's mixes a block each (mixes).
pub const MhcBufs = struct { post: u64, comb: u64, mixes: u64 = 0, mix_rows: usize = 0 };

/// The sublayer's input h (bf16 [n][hidden], normed) from the streams res (bf16 [n][streams][hidden]), and the mixes.
pub fn mhcPre(k: Kernels, s: cuda.Stream, c: *const Config, hy: weights.Hyper, b: MhcBufs, res: u64, h: u64, n: usize) !void {
    const m = k.mhc orelse return error.NoMhc;
    if (c.hidden != mhc_cuda.mhc.width or c.hc.streams != mhc_cuda.mhc.streams) return error.MhcShape;
    if (n <= b.mix_rows) return m.preSplit(s, res, hy.fnw, hy.scale, hy.base, hy.norm, b.post, b.comb, h, b.mixes, .{ .rows = n }, mhcParams(c));
    try m.pre(s, res, hy.fnw, hy.scale, hy.base, hy.norm, b.post, b.comb, h, .{ .rows = n }, mhcParams(c));
}

/// Layer 0's entry (vLLM-ERNIE's broadcast): e (bf16 [n][hidden]) into the 4 streams, the mixes and h from e with fnb.
pub fn mhcBroadcast(k: Kernels, s: cuda.Stream, c: *const Config, hy: weights.Hyper, b: MhcBufs, e: u64, res_out: u64, h: u64, n: usize) !void {
    const m = k.mhc orelse return error.NoMhc;
    if (hy.fnb == 0) return error.NoBroadcastWeights;
    if (c.hidden != mhc_cuda.mhc.width or c.hc.streams != mhc_cuda.mhc.streams) return error.MhcShape;
    try m.broadcast(s, e, hy.fnb, hy.scale, hy.base, hy.norm, res_out, b.post, b.comb, h, .{ .rows = n }, mhcParams(c));
}

/// The streams after a sublayer: comb over res and post times its output x, into res_out (not res).
pub fn mhcPost(k: Kernels, s: cuda.Stream, b: MhcBufs, x: u64, res: u64, res_out: u64, n: usize) !void {
    const m = k.mhc orelse return error.NoMhc;
    if (res == res_out) return error.MhcInPlace;
    try m.postSide(s, x, res, b.post, b.comb, res_out, .{ .rows = n });
}

pub const SplitKernels = hca_cuda.SplitKernels;
pub const splitKernels = SplitKernels.load;

/// A rank's HCA work rows for n rows of its heads and groups.
pub const HcaRankBufs = struct { q: u64, qn: u64, o: u64, ov: u64, oi: u64, zt: u64, z: u64, g: u64, y: u64, parts: cuda.mla.Partials };

/// Where two ranks meet: each rank's VHA z part (fp32 [2][n x d][16], one after the other), their sum, o_proj's halves.
pub const SplitBufs = struct { zparts: u64, zsum: u64, halves: u64 };

/// Rank i's HCA from the shared rows (hcaShared): its heads' q, attention, VHA's z over them (no `sp`: up to o).
pub fn hcaRankFront(k: Kernels, x: SplitKernels, s: cuda.Stream, c: *const Config, w: *const weights.Hca, b: HcaBufs, r: HcaRankBufs, sp: ?SplitBufs, i: usize, n: usize, l: Lists) !void {
    const a = c.hca;
    const hd: usize = a.head_dim;
    const rh: usize = a.heads / 2;
    const eps: f32 = @floatCast(c.eps);
    try k.mm(s, b.qrn, a.q_lora, n, w.q_up_ranks[i], r.q, .bf16);
    try k.norms.rms(s, r.q, .bf16, null, r.qn, .bf16, n * rh, hd, eps);
    const qrope = r.qn + hca.nope * 2;
    try k.mla.rope(s, .{ .x = qrope, .x_row = rh * hd, .x_head = hd, .out = qrope, .o_row = rh * hd, .o_head = hd }, n, rh, b.pos, b.freq, 1);
    const attn = k.attn orelse return error.NoHcaAttention;
    const scale: f32 = @floatCast(1 / @sqrt(@as(f64, @floatFromInt(hd))));
    try attn.attend(k.mla, s, r.qn, b.store, b.tok, b.cnt, w.sinks + i * rh * 4, r.parts, r.o, .{ .rows = n, .heads = rh, .w = l.w, .nch = l.nch }, scale);
    if (sp) |t| try hca_cuda.vhaZPartWith(x.z, s, r.o, w.u + i * rh * hca.vha_rank * 2, t.zparts + i * n * hd * hca.vha_rank * 4, n, hd, rh);
}

/// The two ranks' z parts added in fp32 into zsum, each sum rounded once: the all-reduce at world 2.
pub fn sumZ(k: Kernels, s: cuda.Stream, sp: SplitBufs, count: usize) !void {
    var a: cuda.Args = .{};
    a.add(sp.zparts);
    a.add(sp.zsum);
    a.add(@as(i64, @intCast(count)));
    a.add(@as(i32, 2));
    a.add(@as(f32, 1));
    try cuda.launch.launch(k.lane.reduce[@backingInt(cuda.qmmf.Out.f32)], .{ .grid = .{ .x = @intCast((count + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
}

/// Rank i's HCA from z, or its rows mixed and turned back in oi, to its o_proj half in fp32.
pub fn hcaRankBack(k: Kernels, x: SplitKernels, s: cuda.Stream, c: *const Config, w: *const weights.Hca, b: HcaBufs, r: HcaRankBufs, sp: SplitBufs, z: hca_cuda.Mixed, i: usize, n: usize) !void {
    const a = c.hca;
    const hd: usize = a.head_dim;
    const rh: usize = a.heads / 2;
    const rg: usize = a.o_groups / 2;
    const ol: usize = a.o_lora;
    const v = w.v + i * rh * hca.vha_rank * 2;
    switch (z) {
        .sum => |single| {
            try hca_cuda.vhaOutPartWith(x.out, s, r.o, v, single, r.ov, n, hd, rh);
            try hca_cuda.invRopeHeadsWith(x.inv, s, r.ov, b.freq, b.pos, r.oi, n, rh);
        },
        .slots => try hca_cuda.gatheredWith(x.back, s, r.o, v, sp.zparts, r.oi, n, hd, rh, .{ .freq = b.freq, .pos = b.pos }),
        .done => {},
    }
    for (0..rg) |gl| {
        try k.mm(s, r.oi + gl * (a.heads / a.o_groups) * hd * 2, rh * hd, n, w.wa[i * rg + gl], r.zt, .bf16);
        try k.copy2d(s, r.zt, ol * 2, r.z + gl * ol * 2, rg * ol * 2, ol * 2, n);
    }
    try k.mm(s, b.qrn, a.q_lora, n, w.gate_ranks[i], r.g, .bf16);
    try k.hca.outGate(s, r.z, r.g, r.y, n * rg * ol);
    try k.mm(s, r.y, rg * ol, n, w.wb[i], sp.halves + i * n * @as(usize, c.hidden) * 4, .f32);
}

/// The ranks' o_proj halves added into out (bf16 [n][hidden]): the all-reduce at world 2.
pub fn addRanks(k: Kernels, s: cuda.Stream, c: *const Config, sp: SplitBufs, out: u64, n: usize) !void {
    try k.addHalves(s, sp.halves, out, n * @as(usize, c.hidden));
}

/// A rank's dense feed-forward rows for n rows of its half of the columns: gate, up, SiTU.
pub const DenseRankBufs = struct { g: u64, u: u64, a: u64 };

/// Rank i's dense feed-forward: its columns' gate, up and SiTU, then its half of down's inputs into o_proj's half i.
pub fn denseRank(k: Kernels, s: cuda.Stream, c: *const Config, w: *const weights.Dense, r: DenseRankBufs, sp: SplitBufs, h: u64, i: usize, n: usize) !void {
    const act = k.act orelse return error.NoSitu;
    const hidden: usize = c.hidden;
    const half: usize = c.moe.dense_inter / 2;
    try k.mm(s, h, hidden, n, w.gate_ranks[i], r.g, .bf16);
    try k.mm(s, h, hidden, n, w.up_ranks[i], r.u, .bf16);
    try act.situ(s, r.g, half, r.u, half, r.a, null, n, half, @floatCast(c.situ_beta), @floatCast(c.situ_linear_beta));
    try k.mm(s, r.a, half, n, w.down[i], sp.halves + i * n * hidden * 4, .f32);
}

/// The latent MoE's modules: the routers' picks, the experts' plan and MXFP4 kernels, moe_glue's combine, TFQ v6's.
pub const MoeKernels = struct { moe: *const moe_cuda.Moe, glue: *const cuda.moe_glue.MoeGlue, ex: cuda.experts.Grouped, plan: cuda.grouped.Router, tfq: ?*const cuda.tfq6.Kernels = null };

/// TFQ v6 routed act between gate+up and down on A8 uses batch_a8 with X ahead for bf16, a8_32 or smem for fp32.
pub const routed_act_fp32 = false;

/// An MoE call's device rows for n rows (n x topk pairs), and host room for the picks.
pub const MoeBufs = struct {
    logits: u64, // fp32 [n][2 x experts]
    ids: u64, // i32 [pairs]
    wts: u64, // fp32 [pairs]
    own: u64, // i32 [pairs]: a rank's picks as its experts' ids, the others -1
    wm: u64, // fp32 [2][pairs]: each owner's weights, the other's slots 0
    lat: u64, // bf16 [n][latent]
    up: u64, // [pairs][inter], bf16 for MXFP4 and for TFQ v6 unless routed_act_fp32
    y: u64, // fp32 [pairs][latent]
    halves: u64, // fp32 [2][n][latent]: the owners' partials
    rsum: u64, // bf16 [n][latent]
    ln: u64,
    pair: u64, // bf16 [2][n][hidden]: fc2's out, then the shared expert's
    sg: u64, // bf16 [n][inter]
    su: u64,
    sa: u64,
    shalves: u64, // fp32 [2][n][hidden]
    ones: u64, // fp32 {1, 1}
    plan: cuda.grouped.Plan,
};

/// The MoE head every rank runs alike: the routers' fp32 logits, the picks with their weights, fc1.
pub fn moeShared(k: Kernels, x: MoeKernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, h: u64, n: usize) !void {
    const hidden: usize = c.hidden;
    try k.mm(s, h, hidden, n, w.router, b.logits, .f32);
    try x.moe.picks(s, b.logits, w.bias, w.rscale, b.ids, b.wts, .{ .rows = n, .k = c.moe.topk, .ls = 2 * @as(usize, c.moe.experts) });
    try k.mm(s, h, hidden, n, w.fc1, b.lat, .bf16);
}

/// The pairs' experts [first, first + count) from `picks` (others skipped): SiTU's up and the fp32 down into b.y.
pub fn routed(x: MoeKernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, first: usize, count: usize, picks: u64, b: MoeBufs, n: usize) !void {
    const pairs = n * c.moe.topk;
    if (w.tfq6Part(first, count)) |l| {
        // TFQ v6's softcap mode applies SiTU to bf16 g and u, then writes the routed act to b.up.
        const t = x.tfq orelse return error.NoTfq6Kernels;
        const m = c.moe;
        return cuda.tfq6.moe_rt.launchMoe(t, s, l, b.lat, m.latent, picks, m.topk, b.y, m.topk, n, m.topk, .swiglu_softcap, @floatCast(c.situ_beta), @floatCast(c.situ_linear_beta), false, true, .{ .ptr = b.up, .elements = pairs * @as(usize, m.inter), .fp32 = routed_act_fp32, .prompt32 = t.moe_prompt32 });
    }
    const view = w.view(c, first, count);
    const tile = cuda.experts.promptTile(.mxfp4);
    const items = cuda.grouped.maxItems(pairs, view.experts, tile);
    try x.plan.route(s, picks, pairs, view.experts, tile, b.plan);
    try x.ex.prompt(s, .up, .{ .x = b.lat, .stride = c.moe.latent, .slots = c.moe.topk }, view, b.plan, b.up, items, pairs, tile, -1);
    try x.ex.prompt(s, .down_f32, .{ .x = b.up, .stride = c.moe.inter }, view, b.plan, b.y, items, pairs, tile, -1);
}

/// A latent MoE half over h into out: every expert in one plan, the owners' partials added, latent norm, fc2, shared.
pub fn moeFfn(k: Kernels, x: MoeKernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, h: u64, out: u64, n: usize) !void {
    const m = c.moe;
    const pairs = n * m.topk;
    const own = m.experts / 2;
    try moeShared(k, x, s, c, w, b, h, n);
    try routed(x, s, c, w, 0, m.experts, b.ids, b, n);
    // each owner's weights, the other's slots 0, so the two partials sum as the split's do
    for (0..2) |i| try x.moe.own(s, .{ .ids = b.ids, .wts = b.wts, .wts_out = b.wm + i * pairs * 4, .pairs = pairs, .first = i * own, .count = own });
    for (0..2) |i| try x.glue.combine(s, b.y, .f32, b.wm + i * pairs * 4, b.halves + i * n * m.latent * 4, .f32, n, m.topk, m.latent);
    try moeBack(k, s, c, w, b, n);
    const act = k.act orelse return error.NoSitu;
    const hidden: usize = c.hidden;
    const inter: usize = m.inter;
    try k.mm(s, h, hidden, n, w.s_gate, b.sg, .bf16);
    try k.mm(s, h, hidden, n, w.s_up, b.su, .bf16);
    try act.situ(s, b.sg, inter, b.su, inter, b.sa, null, n, inter, @floatCast(c.situ_beta), @floatCast(c.situ_linear_beta));
    for (w.s_down, 0..) |wd, i| try k.mm(s, b.sa + i * (inter / 2) * 2, inter, n, wd, b.shalves + i * n * hidden * 4, .f32);
    try moeFinish(k, x, s, c, b, out, n);
}

/// Rank i's routed experts at world 2: its picks as its experts' ids (the others -1), its slots into its fp32 partial.
pub fn moeRank(_: Kernels, x: MoeKernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, i: usize, n: usize) !void {
    const m = c.moe;
    const pairs = n * m.topk;
    const own = m.experts / 2;
    try x.moe.own(s, .{ .ids = b.ids, .ids_out = b.own, .pairs = pairs, .first = i * own, .count = own });
    try routed(x, s, c, w, i * (m.experts / 2), m.experts / 2, b.own, b, n);
    try x.moe.combine(s, .{ .y = b.y, .wts = b.wts, .own = b.own, .out = b.halves + i * n * m.latent * 4, .rows = n, .slots = m.topk, .dims = m.latent });
}

/// The owners' partials added (the all-reduce at world 2), the latent norm and fc2 into the pair's first slot.
pub fn moeBack(k: Kernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, n: usize) !void {
    const lat: usize = c.moe.latent;
    try k.addHalves(s, b.halves, b.rsum, n * lat);
    try k.norms.rms(s, b.rsum, .bf16, w.latent_norm, b.ln, .bf16, n, lat, @floatCast(c.eps));
    try k.mm(s, b.ln, lat, n, w.fc2, b.pair, .bf16);
}

/// Rank i's shared-expert columns: its gate and up, SiTU, its half of down's inputs into shalves' half i.
pub fn moeSharedRank(k: Kernels, s: cuda.Stream, c: *const Config, w: *const weights.Moe, b: MoeBufs, h: u64, i: usize, n: usize) !void {
    const act = k.act orelse return error.NoSitu;
    const hidden: usize = c.hidden;
    const half: usize = c.moe.inter / 2;
    try k.mm(s, h, hidden, n, w.s_gate_ranks[i], b.sg, .bf16);
    try k.mm(s, h, hidden, n, w.s_up_ranks[i], b.su, .bf16);
    try act.situ(s, b.sg, half, b.su, half, b.sa, null, n, half, @floatCast(c.situ_beta), @floatCast(c.situ_linear_beta));
    try k.mm(s, b.sa, half, n, w.s_down[i], b.shalves + i * n * hidden * 4, .f32);
}

/// The shared halves into the pair's second slot, both slots weighted 1 in fp32 and rounded once: torch's bf16 add.
pub fn moeFinish(k: Kernels, x: MoeKernels, s: cuda.Stream, c: *const Config, b: MoeBufs, out: u64, n: usize) !void {
    const hidden: usize = c.hidden;
    try k.addHalves(s, b.shalves, b.pair + n * hidden * 2, n * hidden);
    try x.glue.combine(s, b.pair, .bf16, b.ones, out, .bf16, 1, 2, n * hidden);
}

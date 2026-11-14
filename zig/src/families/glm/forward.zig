//! A 1-16 row window through GLM-5.3-Flash, each op in the Python family's decode arithmetic.
const std = @import("std");
const mtl = @import("metal");
const Pass = @import("pass.zig").Pass;
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const st = @import("state.zig");
const Kernels = @import("kernels.zig").Kernels;
const Ep = @import("ep.zig").Ep;
const moe_route = @import("../../core/moe_route.zig");
const hc_shape = @import("kernels.zig").hc_shape;
const hc_core = @import("../../core/hc.zig");
const wide = @import("wide.zig");
const Ref = wts.Ref;
const Taps = @import("metal_dflash_taps.zig").Taps;
/// The MoE block (moe.zig).
pub const moe = @import("moe.zig").moe;
const moeBlock = @import("moe.zig").block;

pub const Ctx = struct {
    k: *const Kernels,
    c: *const cfg.Config,
    w: *const wts.Weights,
    s: *st.State,
    sc: *const st.Scratch,
    xi: u1 = 0, // which stream buffer holds the streams now
    dump: ?Ref = null, // a capture: each sublayer's input and output appended here (glm_ref.py's order)
    dump_at: usize = 0,
    dump_row: ?u32 = null, // a one-row trace: each capture point appends only this row
    ep: ?*Ep = null, // expert parallel: this Mac computes its routed experts' picks and swaps them with the peer's
    skip: u32 = 0, // a profile's knock-outs: launch classes left out (Class bits)
    pskip: u32 = 0, // a profile's knock-outs by launch (Part bits)
    fused_route: bool = true, // the core route (two launches); false: the Python family's cast, router and top-k
    taps: ?*const Taps = null, // the DFlash2 drafter's tap capture (null: no drafter)
    draft_vocab: u32 = 154880, // the MTP head's tokens: the vocabulary's first this many
    m_row: u32 = 0, // the MTP head's logits row in m_logits (a rank log keeps each depth's in its own row)
    segs: []const Seg = &.{}, // a shared window's streams in row order (empty: every row is `s`'s)
    inject: ?*const Inject = null, // a prompt pass's image rows over its placeholder embeddings
    draws: ?*const Draws = null, // the rows' draw rules in row order (null: every row draws greedily)
    masks: ?@import("slot_masks.zig").MaskRows = null, // structured output: disallowed tokens masked before draw
    moe_branch: bool = false, // the pending branch is the last MoE block's ye and wts: the next expand combines them
    q_normed: bool = false, // mlaKeys normed the rows' queries into qr (with the cache writes): mlaAttend's projection next
    keep_logits: bool = false, // GLM_RANKS=1 keeps full m_logits for draft rank inspection
    draft_draws: ?*const Draws = null, // the MTP head's rows' rules, each keyed where its draft lands (null: argmax)
};
pub const Inject = struct { rows: Ref, spans: []const Span }; // tower rows: [at,at+n) -> [row,row+n)
pub const Span = struct { at: u32, n: u32, row: u32 };
/// The image rows among `rows` embedding rows (positions pos..) written over `out`; nothing without an injection.
pub fn inject(x: *const Ctx, e: mtl.ComputeEncoder, out: Ref, rows: u32, pos: u32) void {
    const inj = x.inject orelse return;
    const D: usize = x.c.hidden;
    for (inj.spans) |sp| {
        const lo = @max(sp.at, pos);
        const hi = @min(sp.at + sp.n, pos + rows);
        if (lo >= hi) continue;
        const n: usize = hi - lo;
        e.setPipeline(x.k.copy_u32);
        bind(e, 0, .{ inj.rows.at((sp.row + lo - sp.at) * D * 2), out.at((lo - pos) * D * 2) });
        e.setValue(@as(u32, @intCast(n * D / 2)), 2);
        e.dispatchThreads(size(n * D / 2, 1, 1), size(256, 1, 1));
    }
}

// The draw rules live in draw_rule.zig (Metal-free: the host references and the tests use them uncoupled).
pub const Draws = @import("draw_rule.zig").Draws;
pub const Rule = @import("draw_rule.zig").Rule;
pub const ruleOf = @import("draw_rule.zig").ruleOf;
pub const rulesFor = @import("draw_rule.zig").rulesFor;
pub const parseSampling = @import("draw_rule.zig").parseSampling;
pub const envSampling = @import("draw_rule.zig").envSampling;
pub const SamplingError = @import("draw_rule.zig").SamplingError;
/// One stream's rows in a shared window: its caches, its first row, its rows and the position of the first.
pub const Seg = struct { s: *st.State, row0: u32, rows: u32, pos: u32 };

/// The window's streams: the context's segments, or every row as `s`'s from `pos`.
fn segments(x: *const Ctx, rows: u32, pos: u32, one: *[1]Seg) []const Seg {
    if (x.segs.len > 0) return x.segs;
    one[0] = .{ .s = x.s, .row0 = 0, .rows = rows, .pos = pos };
    return one;
}

/// The context reading segment `g`'s caches.
fn withState(x: *const Ctx, g: Seg) Ctx {
    var y = x.*;
    y.s = g.s;
    y.segs = &.{};
    return y;
}

/// Single launches (or tight groups) for a profile that times each alone.
pub const Part = struct {
    pub const names = [_][]const u8{ "hc_expand", "hc_mix", "kda_in", "kda_step", "kda_out", "mla_proj", "mla_cache", "mla_absorb", "mla_select", "mla_attn", "mla_unabs", "mla_out", "r_cast", "r_router", "r_topk", "x_locpost", "x_pack", "x_unpack", "e_gateup", "e_down", "s_gateup", "s_down", "combine", "dense", "head_qmv", "head_argmax", "kda_pre", "kda_scan", "kda_post" };
    pub fn bit(comptime name: []const u8) u32 {
        inline for (names, 0..) |n, i| if (comptime std.mem.eql(u8, n, name)) return @as(u32, 1) << i;
        @compileError("no part " ++ name);
    }
};

pub fn on(x: *const Ctx, comptime part: []const u8) bool {
    return x.pskip & Part.bit(part) == 0;
}

/// Launch classes for a profile's knock-outs.
pub const Class = struct {
    pub const hc: u32 = 1 << 0;
    pub const kda: u32 = 1 << 1;
    pub const mla: u32 = 1 << 2;
    pub const dense: u32 = 1 << 3;
    pub const route: u32 = 1 << 4;
    pub const routed: u32 = 1 << 5;
    pub const shared: u32 = 1 << 6;
    pub const exchange: u32 = 1 << 7;
    pub const combine: u32 = 1 << 8;
    pub const head: u32 = 1 << 9;
    pub const mtp: u32 = 1 << 10;
    pub const ends: u32 = 1 << 11; // embedding, final mean and norm
    pub const names = [_][]const u8{ "hc", "kda", "mla", "dense", "route", "routed", "shared", "exchange", "combine", "head", "mtp", "ends" };
};

/// Append `bytes` of `src` to the capture (a u32 copy).
pub fn snap(x: *Ctx, e: mtl.ComputeEncoder, src: Ref, plane: usize) void {
    const d = x.dump orelse return;
    const row_bytes = @as(usize, x.c.hidden) * 2; // every capture point is a [rows, hidden] bf16 plane
    const from = if (x.dump_row) |r| src.at(r * row_bytes) else src;
    const bytes = if (x.dump_row != null) row_bytes else plane;
    const n: u32 = @intCast(bytes / 4);
    e.setPipeline(x.k.copy_u32);
    bind(e, 0, .{ from, d.at(x.dump_at) });
    e.setValue(n, 2);
    e.dispatchThreads(size(n, 1, 1), size(256, 1, 1));
    x.dump_at += bytes;
}

pub const Rows = extern struct { rows: i32, width: i32, x_stride: i32, y_stride: i32, eps: f32 };
/// glm_mla_norms' arguments: an x_proj row's offsets and widths of the three parts, their eps and the weights' scale.
const MlaNorms = extern struct { x_stride: u32, kv_at: u32, ik_at: u32, iw_at: u32, kv_width: u32, ik_width: u32, iw_width: u32, q_width: u32, kv_eps: f32, ik_eps: f32, iw_scale: f32, q_eps: f32 };
/// The indexer weights' scale (exact: a power of two).
const index_weight_scale: f32 = 1.0 / 64.0;
const ScoreArgs = extern struct { p0: u32, q_stride: u32, w_stride: u32, s_stride: u32, rows: u32 };
const SelectArgs = extern struct { p0: u32, top: u32, width: u32, s_stride: u32, i_stride: u32 };
pub fn bind(e: mtl.ComputeEncoder, first: usize, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, first + i);
}

pub fn shape(e: mtl.ComputeEncoder, index: usize, dims: anytype) void {
    var v: [dims.len]i32 = undefined;
    inline for (dims, 0..) |d, i| v[i] = @intCast(d);
    e.setBytes(std.mem.asBytes(&v), index);
}

pub fn size(w: usize, h: usize, d: usize) mtl.Size {
    return mtl.Size.of(w, h, d);
}

/// x [rows, K] through a 4-bit/64 matrix (qmv_rows, MLX's one-row qmv_fast sums), else each member at its width (wide).
pub fn qmv(x: *const Ctx, e: mtl.ComputeEncoder, pipe: mtl.Pipeline, in: Ref, q: wts.Affine, out: Ref, rows: u32) void {
    if (!wide.native(q)) return wide.dense(&x.k.wide.?, e, q, .{ .in = in, .ldx = q.k, .out = out, .ldo = q.n, .rows = rows });
    e.setPipeline(pipe);
    bind(e, 0, .{ in, q.w, q.s, q.b, out });
    e.dispatchThreads(size(32 * rows, q.n / 4, 1), size(32 * rows, 1, 1));
}

/// MLX's RMSNorm on rows of `width` (its threadgroup: 4 values a thread, whole simdgroups).
pub fn rms(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: Ref, out: Ref, rows: u32, width: u32, x_stride: u32, y_stride: u32, eps: f32) void {
    e.setPipeline(x.k.rms);
    bind(e, 0, .{ in, w, out });
    e.setValue(Rows{ .rows = @intCast(rows), .width = @intCast(width), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .eps = eps }, 3);
    e.dispatchGroups(size(rows, 1, 1), size(((width + 3) / 4 + 31) / 32 * 32, 1, 1));
}

pub fn scale(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, out: Ref, rows: u32, width: u32, x_stride: u32, y_stride: u32, factor: f32) void {
    e.setPipeline(x.k.scale);
    bind(e, 0, .{ in, out });
    e.setValue(Rows{ .rows = @intCast(rows), .width = @intCast(width), .x_stride = @intCast(x_stride), .y_stride = @intCast(y_stride), .eps = factor }, 2);
    e.dispatchThreads(size(width, rows, 1), size(@min(width, 256), 1, 1));
}

/// The window's tokens (`ids`, u32, at positions pos..) as embedding rows in all four streams, image rows injected.
pub fn embed(x: *Ctx, e: mtl.ComputeEncoder, ids: Ref, rows: u32, pos: u32) void {
    const sc = x.sc;
    const D = x.c.hidden;
    embedRows(x, e, ids, sc.h, rows);
    inject(x, e, sc.h, rows, pos);
    e.setPipeline(x.k.streams);
    bind(e, 0, .{ sc.h, sc.x[0] });
    e.setValue([2]u32{ D, rows }, 2);
    e.dispatchThreads(size(D, rows, 1), size(256, 1, 1));
    x.xi = 0;
}

pub fn embedRows(x: *const Ctx, e: mtl.ComputeEncoder, ids: Ref, out: Ref, rows: u32) void {
    const q = x.w.embed;
    const per: u32 = switch (q.bits) { // values a thread: two codes a byte at 4 bits, four in three bytes at 6, one at 8
        4 => 2,
        6 => 4,
        else => 1,
    };
    e.setPipeline(if (q.bits == 4) x.k.embed else x.k.wide.?.embed[if (q.bits == 6) 0 else 1]);
    bind(e, 0, .{ ids, q.w, q.s, q.b });
    shape(e, 4, .{x.c.hidden});
    bind(e, 5, .{out});
    e.dispatchThreads(size(x.c.hidden / per, rows, 1), size(256, 1, 1));
}

/// Block boundary: the pending branch into streams, then with `hc` the next block's mix, split and norm (core/hc.zig).
pub fn boundary(x: *Ctx, e: mtl.ComputeEncoder, rows: u32, pending: bool, hc: ?wts.Hc, norm: ?Ref) void {
    const sc = x.sc;
    const k = x.k;
    const moe_branch = x.moe_branch; // the MoE block's combine in the expand (glm's combine kernel's bits)
    x.moe_branch = false;
    std.debug.assert(!moe_branch or (pending and hc != null and !hc_core.inPlace(sc.x[0], sc.x[1])));
    const h = hc orelse { // the last boundary: the pending branch written into the streams alone
        if (pending and on(x, "hc_expand") and hc_core.inPlace(sc.x[0], sc.x[1])) {
            hc_core.expandInPlace(e, k.hc_core, hc_shape, rows, sc.x[0], sc.branch, sc.post, sc.comb);
        } else if (pending and on(x, "hc_expand")) {
            e.setPipeline(k.hc_expand_10);
            bind(e, 0, .{ sc.x[x.xi], sc.branch, sc.post, sc.comb });
            e.setValue(x.c.eps, 4);
            bind(e, 5, .{ sc.x[1 - x.xi], sc.inv, sc.z });
            e.dispatchThreads(size(1024 * rows, 1, 1), size(1024, 1, 1));
        }
        if (pending) x.xi = 1 - x.xi;
        return;
    };
    if (on(x, "hc_mix")) hc_core.boundary(e, k.hc_core, hc_shape, pending, rows, x.c.eps, .{ .x_old = sc.x[x.xi], .branch = if (moe_branch) sc.ye else sc.branch, .post = sc.post, .comb = sc.comb, .fn_packed = h.fnp, .x_new = sc.x[1 - x.xi], .part = sc.mixes, .scale = h.scale, .base = h.base, .norm = norm.?, .normed = sc.normed, .wts = if (moe_branch) sc.wts else null });
    if (pending) x.xi = 1 - x.xi;
}

/// KDA layer `ki` on `normed`: the stacked projection (kept for replay), each stream's fused step, the out-projection.
fn kda(x: *Ctx, pass: *Pass, ki: usize, w: *const wts.Kda, rows: u32) void {
    const e = pass.enc;
    const sc = x.sc;
    const tp = x.c.tp > 1; // TP2: this Mac's heads, their out-projection partial summed with the peer's
    const proj = x.s.kda[ki].proj; // every stream's state shares it: the window's rows
    if (on(x, "kda_in")) qmv(x, e, if (tp) x.k.qmv_kda_in_tp else x.k.qmv_kda_in, sc.normed, w.in_proj, proj, rows);
    if (on(x, "kda_step")) {
        var one: [1]Seg = undefined;
        for (segments(x, rows, 0, &one)) |g| {
            std.debug.assert(g.s.kda[ki].proj.addr() == proj.addr());
            var y = withState(x, g);
            kdaStep(&y, e, ki, w, proj.at(@as(usize, g.row0) * x.c.kdaProj() * 2), g.rows, sc.y.at(@as(usize, g.row0) * x.c.kdaWidth() * 2));
        }
    }
    if (!on(x, "kda_out")) return;
    if (!tp) return qmv(x, e, x.k.qmv_kda_out, sc.y, w.o_proj, sc.branch, rows);
    qmv(x, e, x.k.qmvp_kda_out, sc.y, w.o_proj, sc.yp, rows);
    x.ep.?.reduce(pass, sc.yp, sc.branch, rows);
}

/// The fused KDA step over `rows` of stacked projections `proj`: state and conv window from slot cur to the other.
pub fn kdaStep(x: *const Ctx, e: mtl.ComputeEncoder, ki: usize, w: *const wts.Kda, proj: Ref, rows: u32, y: Ref) void {
    const c = x.c;
    const L = &x.s.kda[ki];
    const cur = L.cur;
    const gate = wide.kdaGate(if (x.k.wide) |*p| p else null, w.f_b, w.g_b);
    var fb = [3]Ref{ w.f_b.w, w.f_b.s, w.f_b.b };
    var gb = [3]Ref{ w.g_b.w, w.g_b.s, w.g_b.b };
    if (gate == .pre) { // f_b and g_b at their widths on f_a and g_a first, [rows, width] each (in gu: no MLP runs yet)
        const W = c.kdaWidth();
        const f = x.sc.gu;
        const g = f.at(@as(usize, st.max_rows) * W * 2);
        wide.dense(&x.k.wide.?, e, w.f_b, .{ .in = proj.at(3 * W * 2), .ldx = c.kdaProj(), .out = f, .ldo = W, .rows = rows });
        wide.dense(&x.k.wide.?, e, w.g_b, .{ .in = proj.at((3 * W + c.kda_dim) * 2), .ldx = c.kdaProj(), .out = g, .ldo = W, .rows = rows });
        fb = .{ f, f, f };
        gb = .{ g, g, g };
    }
    // An Ultra's GPU, 2+ rows: each head on two threadgroups (raw outputs, gates in gu), then each row's head normed
    const sel = x.k.kdaSelect(gate, wide.tfq3.q8Kda(w.in_proj, w.f_b, w.g_b), c.tp, rows);
    const parts = sel.parts;
    e.setPipeline(sel.pipe);
    bind(e, 0, .{proj});
    shape(e, 1, .{ rows, c.kdaProj() });
    bind(e, 2, .{ L.cs[cur], w.conv_w, fb[0], fb[1], fb[2], gb[0], gb[1], gb[2], w.a, w.dt_bias, L.st[cur], if (parts) x.sc.gu else w.o_norm });
    e.setValue(c.lower_bound, 14);
    e.setValue(c.eps, 15);
    bind(e, 16, .{ y, L.st[1 - cur], L.cs[1 - cur] });
    e.dispatchThreads(size(32, 32, c.kda_heads), size(32, if (parts) 16 else 32, 1));
    if (!parts) return;
    std.debug.assert(c.kda_heads == 64);
    e.setPipeline(x.k.kda_norm);
    bind(e, 0, .{ y, x.sc.gu, w.o_norm });
    e.setValue(c.eps, 3);
    e.dispatchGroups(size(c.kda_heads / 8, rows, 1), size(256, 1, 1));
}

/// MLA layer `mi` (its index among MLA caches) for rows at positions pos.. on `x_in`, into `branch`.
pub fn mla(x: *Ctx, pass: *Pass, mi: usize, w: *const wts.Mla, x_in: Ref, rows: u32, pos: u32) void {
    mlaKeys(x, pass.enc, mi, w, x_in, rows, pos);
    mlaAttend(x, pass, mi, w, rows, pos);
}

/// The rows' x_proj into `xp` and each segment's key, indexer and pool writes into its cache (and `iw`).
pub fn mlaKeys(x: *Ctx, e: mtl.ComputeEncoder, mi: usize, w: *const wts.Mla, x_in: Ref, rows: u32, pos: u32) void {
    const c = x.c;
    const sc = x.sc;
    var one: [1]Seg = undefined;
    if (on(x, "mla_proj")) qmv(x, e, x.k.qmv_x, x_in, w.x_proj, sc.xp, rows);
    x.q_normed = on(x, "mla_proj") and on(x, "mla_cache"); // the queries' norm in the cache writes' launch
    if (on(x, "mla_cache")) for (segments(x, rows, pos, &one)) |g| {
        const y = withState(x, g);
        const qr = if (x.q_normed) sc.qr.at(@as(usize, g.row0) * c.q_lora * 2) else null;
        mlaCache(&y, e, mi, w, x_in.at(@as(usize, g.row0) * c.hidden * 2), sc.xp.at(@as(usize, g.row0) * c.xProj() * 2), c.xProj(), sc.iw.at(@as(usize, g.row0) * c.i_heads * 2), qr, g.rows, g.pos);
    };
}

/// The rows' queries (from `xp`), attention over each segment's cache as written, unabsorb and o_proj into `branch`.
pub fn mlaAttend(x: *Ctx, pass: *Pass, mi: usize, w: *const wts.Mla, rows: u32, pos: u32) void {
    const e = pass.enc;
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    var one: [1]Seg = undefined;
    if (on(x, "mla_proj")) {
        if (!x.q_normed) rms(x, e, sc.xp, w.q_norm, sc.qr, rows, c.q_lora, c.xProj(), c.q_lora, c.eps);
        qmv(x, e, if (c.tp > 1) k.qmv_qr_tp else k.qmv_qr, sc.qr, w.qr_proj, sc.qp, rows);
    }
    x.q_normed = false;
    if (on(x, "mla_absorb")) absorb(x, e, w, sc.qp, sc.ql, rows);
    for (segments(x, rows, pos, &one)) |g| attend(&withState(x, g), e, mi, g);
    if (on(x, "mla_unabs")) unabsorb(x, e, w, sc.att, sc.vals, rows);
    if (!on(x, "mla_out")) return;
    if (c.tp == 1) return qmv(x, e, k.qmv_mla_out, sc.vals, w.o_proj, sc.branch, rows);
    qmv(x, e, k.qmvp_mla_out, sc.vals, w.o_proj, sc.yp, rows); // TP2: this Mac's heads' partial, summed with the peer's
    x.ep.?.reduce(pass, sc.yp, sc.branch, rows);
}

/// Rows' indexer weights from their x_proj outputs (a row `xp_stride` apart), into `iw`.
pub fn indexWeights(x: *const Ctx, e: mtl.ComputeEncoder, xp: Ref, xp_stride: u32, iw: Ref, rows: u32) void {
    const c = x.c;
    scale(x, e, xp.at((c.q_lora + c.kv_lora + c.i_dim) * 2), iw, rows, c.i_heads, xp_stride, c.i_heads, index_weight_scale);
}

/// One stream's rows over its own cache: rows whose keys all fit index_topk attend every key (MLX's unfused attention).
fn attend(x: *const Ctx, e: mtl.ComputeEncoder, mi: usize, g: Seg) void {
    const c = x.c;
    const sc = x.sc;
    const H = c.mla_heads;
    const RANK = c.kv_lora;
    const lat = @as(usize, H) * RANK * 2; // a row's latent queries
    var dense: u32 = 0;
    while (dense < g.rows and g.pos + dense + 1 <= c.i_topk) dense += 1;
    if (!on(x, "mla_attn")) return;
    const plane = @as(usize, H) * c.i_topk * 2;
    const r: usize = g.row0;
    if (dense > 0) attendRows(x, e, x.s.mla[mi].keys, sc.ql.at(r * lat), 1.0 / 16.0, sc.scores.at(r * plane), sc.probs.at(r * plane), sc.att.at(r * lat), g.pos + 1, dense);
    if (dense < g.rows) attendSparse(x, e, mi, g, dense);
}

/// Rows' latent keys and indexer keys and gates to cache `mi` at pos.., weights to `iw` (`qr`: queries), the pools.
pub fn mlaCache(x: *const Ctx, e: mtl.ComputeEncoder, mi: usize, w: *const wts.Mla, x_in: Ref, xp: Ref, xp_stride: u32, iw: Ref, qr: ?Ref, rows: u32, pos: u32) void {
    const c = x.c;
    const k = x.k;
    const C = &x.s.mla[mi];
    const RANK = c.kv_lora;
    mlaNorms(k, c, e, w, xp, xp_stride, C.keys.at(@as(usize, pos) * RANK * 2), C.ik.at(@as(usize, pos) * c.i_dim * 2), iw, qr, rows);
    const ig = if (rows == 1) k.igate_logits_one else k.igate_logits; // MLX's gemv_t sums, more threadgroups
    moe_route.logits(e, ig, @import("kernels.zig").igate_shape, x_in, w.igate, C.ig.at(@as(usize, pos) * c.i_dim * 2), rows);
    const first = pos / c.kpool;
    const last = (pos + rows) / c.kpool;
    if (last > first) {
        e.setPipeline(k.pool);
        bind(e, 0, .{ C.ik, C.ig, w.ape, C.pool });
        e.setValue([2]u32{ first, last - first }, 4);
        e.dispatchThreads(size(c.i_dim, last - first, 1), size(c.i_dim, 1, 1));
    }
}

/// Rows' kv norm, key norm, index weights (and `qr`: query norm) from x_proj in one launch (glm_mla_norms), same bits.
pub fn mlaNorms(k: *const Kernels, c: *const cfg.Config, e: mtl.ComputeEncoder, w: *const wts.Mla, xp: Ref, xp_stride: u32, keys: Ref, ik: Ref, iw: Ref, qr: ?Ref, rows: u32) void {
    const R = c.kv_lora;
    e.setPipeline(k.mla_norms);
    bind(e, 0, .{ xp, w.kv_norm, keys, w.k_norm_w, w.k_norm_b, ik, iw });
    e.setValue(MlaNorms{ .x_stride = xp_stride, .kv_at = c.q_lora, .ik_at = c.q_lora + R, .iw_at = c.q_lora + R + c.i_dim, .kv_width = R, .ik_width = c.i_dim, .iw_width = c.i_heads, .q_width = c.q_lora, .kv_eps = c.eps, .ik_eps = 1e-6, .iw_scale = index_weight_scale, .q_eps = c.eps }, 7);
    if (qr) |q| bind(e, 8, .{ w.q_norm, q });
    const widest = if (qr != null) @max(R, c.q_lora) else R; // rms' threads for the widest row (all parts fit)
    e.dispatchGroups(size(rows, if (qr != null) 4 else 3, 1), size(((widest + 3) / 4 + 31) / 32 * 32, 1, 1));
}

/// Every row's 64 heads of q_nope (`qp`, rows qrProj apart) into the latent: qvm on kv_b's key half, or embed_q's qmv.
pub fn absorb(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Mla, qp: Ref, ql: Ref, rows: u32) void {
    const c = x.c;
    if (w.absorbed) |pair| return wide.perHead(&x.k.wide.?, e, pair[0], c.mla_heads, .{ .in = qp, .ldx = c.qrProj(), .out = ql, .ldo = c.mla_heads * c.kv_lora, .rows = rows }, c.nope, c.kv_lora);
    e.setPipeline(x.k.absorb);
    bind(e, 0, .{ w.kv_b.w, w.kv_b.s, w.kv_b.b, qp, ql });
    e.setValue(c.qrProj(), 5);
    e.setValue(c.mla_heads, 6);
    e.dispatchGroups(size(1, c.kv_lora / 64, rows * c.mla_heads), size(64, 1, 1));
}

/// Every row's 64 heads' latent outputs to values [rows, heads * v]: qmv_fast on kv_b's value half, or unembed_out's.
pub fn unabsorb(x: *const Ctx, e: mtl.ComputeEncoder, w: *const wts.Mla, att: Ref, vals: Ref, rows: u32) void {
    const c = x.c;
    if (w.absorbed) |pair| return wide.perHead(&x.k.wide.?, e, pair[1], c.mla_heads, .{ .in = att, .ldx = c.mla_heads * c.kv_lora, .out = vals, .ldo = c.mla_heads * c.v_dim, .rows = rows }, c.kv_lora, c.v_dim);
    e.setPipeline(x.k.unabsorb);
    bind(e, 0, .{ w.kv_b.w, w.kv_b.s, w.kv_b.b, att, vals });
    e.setValue(c.mla_heads, 5);
    e.dispatchGroups(size(1, c.v_dim / 4, rows * c.mla_heads), size(32, 1, 1));
}

/// Dense latent attention (dense_attn.zig): one row's launches, and a window's rows in three launches.
pub const attendDense = @import("dense_attn.zig").attendDense;
pub const attendRows = @import("dense_attn.zig").attendRows;

/// A stream's rows [first, rows) past index_topk keys: fp32 block scores, top blocks in order, the tail, sparse kernel.
fn attendSparse(x: *const Ctx, e: mtl.ComputeEncoder, mi: usize, g: Seg, first: u32) void {
    const c = x.c;
    const sc = x.sc;
    const n = g.rows - first;
    const r: usize = g.row0 + first; // the first sparse row's place in the window
    if (on(x, "mla_select")) selectKeys(x, e, mi, sc.qp.at((r * c.qrProj() + c.mla_heads * c.nope) * 2), c.qrProj(), sc.iw.at(r * c.i_heads * 2), sc.sscore, sc.indices, n, g.pos + first);
    const ql = sc.ql.at(r * c.mla_heads * c.kv_lora * 2);
    const att = sc.att.at(r * c.mla_heads * c.kv_lora * 2);
    if (c.tp > 1) return attendIndexed(x, e, mi, ql, sc.indices, att, n, g.pos + g.rows);
    attendBlocks(x, e, mi, ql, sc.indices, att, n, g.pos + g.rows);
}

/// `n` rows' 64 heads over their keys on tensor units: a softmax per block of attn_span entries, then blocks in order.
fn attendBlocks(x: *const Ctx, e: mtl.ComputeEncoder, mi: usize, ql: Ref, indices: Ref, out: Ref, n: u32, key_length: u32) void {
    const c = x.c;
    const k = x.k;
    const blocks = c.attnBlocks();
    const vals = @as(usize, n) * blocks * c.mla_heads * c.kv_lora * 4;
    const marks = @as(usize, n) * blocks * c.mla_heads * 4;
    const part = x.sc.apart;
    e.setPipeline(k.sparse_split);
    bind(e, 0, .{ ql, x.s.mla[mi].keys, indices });
    e.setValue(@as(f32, 1.0 / 16.0), 3);
    e.setValue([4]i32{ @intCast(c.keyWidth()), @intCast(key_length), cfg.attn_span, 0 }, 4);
    bind(e, 5, .{ part, part.at(vals), part.at(vals + marks) });
    e.dispatchGroups(size(c.mla_heads / 16, blocks, n), size(128, 1, 1));
    e.setPipeline(k.sparse_combine);
    bind(e, 0, .{ part, part.at(vals), part.at(vals + marks) });
    e.setValue(@as(i32, @intCast(blocks)), 3);
    bind(e, 4, .{out});
    e.dispatchGroups(size(c.mla_heads, n, 1), size(128, 1, 1));
}

/// Key lists for `n` rows at positions p0.. past index_topk keys (indexer queries `iq` a row `q_stride` apart).
pub fn selectKeys(x: *const Ctx, e: mtl.ComputeEncoder, mi: usize, iq: Ref, q_stride: u32, iw: Ref, scores: Ref, indices: Ref, n: u32, p0: u32) void {
    const c = x.c;
    const k = x.k;
    const s_stride = x.s.cap / c.kpool + 1;
    const most = (p0 + n) / c.kpool; // the last row's blocks
    e.setPipeline(k.index_decode); // a row's heads as the tensor op's rows (glm_index_nax.metal)
    bind(e, 0, .{ iq, iw, x.s.mla[mi].pool, scores });
    e.setValue(ScoreArgs{ .p0 = p0, .q_stride = q_stride, .w_stride = c.i_heads, .s_stride = s_stride, .rows = n }, 4);
    e.dispatchGroups(size(std.math.divCeil(u32, most, if (k.m3_fast) 64 else 128) catch unreachable, n, 1), size(128, 1, 1));
    const sel = SelectArgs{ .p0 = p0, .top = c.i_topk / c.kpool, .width = c.keyWidth(), .s_stride = s_stride, .i_stride = c.keyWidth() };
    if (most > select_cap and most <= select_marks) { // between them glm_index_select's one group a row is quicker
        e.setPipeline(k.index_select);
        bind(e, 0, .{ scores, indices });
        e.setValue(sel, 2);
        return e.dispatchGroups(size(n, 1, 1), size(1024, 1, 1));
    }
    const words = st.selectWords(x.s.cap, c.kpool);
    if (most > select_cap) { // past `select_marks` blocks: each span's blocks at or above the row's sampled floor
        e.setPipeline(k.select_mark);
        bind(e, 0, .{ scores, x.sc.bits });
        e.setValue(sel, 2);
        e.setValue(words, 3);
        e.dispatchGroups(size((most + select_span - 1) / select_span, n, 1), size(256, 1, 1));
    }
    e.setPipeline(k.select_merge); // the selection among them, glm_index_select's bytes
    bind(e, 0, .{ scores, indices });
    e.setValue(sel, 2);
    e.setValue(words, 3);
    bind(e, 4, .{x.sc.bits});
    e.dispatchGroups(size(n, 1, 1), size(select_threads, 1, 1));
}

/// glm_select.metal's CAP (the merge's candidates; shorter rows select whole) and SPAN (a mark group's blocks).
const select_cap = 3072;
const select_marks = 8192; // blocks (32,768 tokens) past which marking and merging beat one group a row (M5 Ultra)
const select_span = 4096;
const select_threads = 512; // a merge group's threads (T2)

/// The sparse kernel for `n` rows' 64 heads over their listed keys (`key_length` keys written so far).
pub fn attendIndexed(x: *const Ctx, e: mtl.ComputeEncoder, mi: usize, ql: Ref, indices: Ref, out: Ref, n: u32, key_length: u32) void {
    const c = x.c;
    e.setPipeline(if (c.tp > 1) x.k.sparse_attention_tp else x.k.sparse_attention);
    bind(e, 0, .{ ql, x.s.mla[mi].keys, indices });
    e.setValue(@as(f32, 1.0 / 16.0), 3);
    e.setValue(@as(i32, @intCast(key_length)), 4);
    bind(e, 5, .{out});
    e.dispatchThreads(size(1024, n * c.mla_heads, 1), size(1024, 1, 1));
}

fn denseMlp(x: *const Ctx, pass: *Pass, w: *const wts.Dense, x_in: Ref, rows: u32) void {
    const e = pass.enc;
    if (!on(x, "dense")) return;
    const c = x.c;
    const sc = x.sc;
    if (c.tp == 1 and wide.tfq3.dispatch.tryDenseGlu(if (x.k.wide) |*w_p| if (w_p.tfq3) |*t| t else null else null, e, w.gate_up, x_in, sc.actd, c.dense_inter, rows, c.swiglu_limit)) return qmv(x, e, x.k.qmv_dense_down, sc.actd, w.down, sc.branch, rows);
    qmv(x, e, if (c.tp > 1) x.k.qmv_dense_gu_tp else x.k.qmv_dense_gu, x_in, w.gate_up, sc.gu, rows);
    e.setPipeline(x.k.swiglu);
    bind(e, 0, .{ sc.gu, sc.actd });
    e.setValue(Rows{ .rows = @intCast(rows), .width = @intCast(c.dense_inter), .x_stride = @intCast(2 * c.dense_inter), .y_stride = @intCast(c.dense_inter), .eps = c.swiglu_limit }, 2);
    e.dispatchThreads(size(c.dense_inter, rows, 1), size(256, 1, 1));
    if (c.tp == 1) return qmv(x, e, x.k.qmv_dense_down, sc.actd, w.down, sc.branch, rows);
    qmv(x, e, x.k.qmvp_dense_down, sc.actd, w.down, sc.yp, rows); // TP2: this Mac's half, summed with the peer's
    x.ep.?.reduce(pass, sc.yp, sc.branch, rows);
}

/// The backbone over the window (its tokens in `ids`) at positions pos..: final-normed rows into `hidden`.
pub fn backbone(x: *Ctx, pass: *Pass, ids: Ref, rows: u32, pos: u32) void {
    const c = x.c;
    const sc = x.sc;
    const k = x.skip;
    if (k & Class.ends == 0) embed(x, pass.enc, ids, rows, pos);
    const plane = @as(usize, rows) * c.hidden * 2;
    snap(x, pass.enc, sc.h, plane);
    var pending = false;
    var ki: usize = 0;
    var mi: usize = 0;
    for (0..c.run) |li| {
        const L = &x.w.layers[li];
        const hcs = L.hc.?;
        if (k & Class.hc == 0) boundary(x, pass.enc, rows, pending, hcs[0], L.in_norm);
        if (x.taps) |t| if (li > 0) t.after(x, pass.enc, li - 1, rows, pos);
        snap(x, pass.enc, sc.normed, plane);
        switch (L.attn) {
            .kda => |*a| {
                if (k & Class.kda == 0) kda(x, pass, ki, a, rows);
                ki += 1;
            },
            .mla => |*a| {
                if (k & Class.mla == 0) mla(x, pass, mi, a, sc.normed, rows, pos);
                mi += 1;
            },
        }
        snap(x, pass.enc, sc.branch, plane);
        if (k & Class.hc == 0) boundary(x, pass.enc, rows, true, hcs[1], L.post_norm);
        snap(x, pass.enc, sc.normed, plane);
        switch (L.mlp) {
            .dense => |*d| if (k & Class.dense == 0) denseMlp(x, pass, d, sc.normed, rows),
            .moe => |*m| x.moe_branch = moeBlock(x, pass, m, sc.normed, rows, x.dump == null and li + 1 < c.run and k & Class.hc == 0 and on(x, "hc_mix")),
        }
        snap(x, pass.enc, sc.branch, plane);
        pending = true;
    }
    if (k & Class.hc == 0) boundary(x, pass.enc, rows, true, null, null);
    if (k & Class.ends == 0) {
        pass.enc.setPipeline(x.k.stream_mean);
        bind(pass.enc, 0, .{ sc.x[x.xi], sc.raw });
        pass.enc.setValue([2]u32{ c.hidden, rows }, 2);
        pass.enc.dispatchThreads(size(c.hidden, rows, 1), size(256, 1, 1));
        rms(x, pass.enc, sc.raw, x.w.norm, sc.hidden, rows, c.hidden, c.hidden, c.hidden, c.eps);
    }
    snap(x, pass.enc, sc.hidden, plane);
}

/// LM head logits and draws for `rows` rows of `in` into `logits` and `picks` (u32): each row its rule's draw.
pub fn head(x: *const Ctx, pass: *Pass, in: Ref, logits: Ref, picks: Ref, rows: u32) void {
    headOver(x, pass, in, logits, picks, rows, x.c.vocab, false);
}

/// `head` over the first `vocab` tokens; `greedy` forces the MTP draft head's argmax draws.
pub fn headOver(x: *const Ctx, pass: *Pass, in: Ref, logits: Ref, picks: Ref, rows: u32, vocab: u32, greedy: bool) void {
    headWith(x, pass, x.w.head, in, logits, picks, rows, vocab, greedy);
}

/// headOver through the LM head `hw` (the MTP drafts' own when one is loaded).
pub fn headWith(x: *const Ctx, pass: *Pass, hw: wts.Affine, in: Ref, logits: Ref, picks: Ref, rows: u32, vocab: u32, greedy: bool) void {
    const e = pass.enc;
    if (x.skip & Class.head != 0) return;
    const part = x.c.vocabPart(); // TP2: this Mac's half, its picks merged with the peer's
    const n: u32 = if (vocab > part[0]) @min(vocab, part[1]) - part[0] else 0;
    if (n > 0) {
        if (@import("kernels.zig").tryHeadTop1(x.k, e, in, hw, logits, picks, rows, n, x.c.tp, x.m_row, greedy and !x.keep_logits and on(x, "head_qmv") and on(x, "head_argmax"))) return;
        var q = hw;
        q.n = n;
        if (on(x, "head_qmv")) qmv(x, e, if (x.c.tp > 1) x.k.qmv_head_tp else x.k.qmv_head, in, q, logits, rows);
        if (!on(x, "head_argmax")) return;
        if (!greedy and x.masks != null) std.debug.assert(x.c.tp == 1 and n == x.c.vocab);
        @import("draw_dispatch.zig").maskAndDraw(e, x.k.sample, x.k.argmax, if (greedy) null else x.masks, logits.buf, logits.off, picks.buf, picks.off, if (greedy) null else x.draws, rows, vocab, n);
    }
    if (x.c.tp > 1) x.ep.?.argmax(pass, logits, picks, n, part[0], rows);
}
/// A judged window's first `keep` of `rows` in each KDA layer, replayed from the round's entry state on a rejection.
pub fn keepKda(x: *Ctx, e: mtl.ComputeEncoder, rows: u32, keep: u32) void {
    keepKdaAt(x, e, 0, rows, keep);
}

/// keepKda for the stream of `x.s` whose rows began at row `row0` of the shared window.
pub fn keepKdaAt(x: *Ctx, e: mtl.ComputeEncoder, row0: u32, rows: u32, keep: u32) void {
    if (keep >= rows) return;
    var ki: usize = 0;
    for (0..x.c.run) |li| {
        const a = switch (x.w.layers[li].attn) {
            .kda => |*a| a,
            .mla => continue,
        };
        kdaStep(x, e, ki, a, x.s.kda[ki].proj.at(@as(usize, row0) * x.c.kdaProj() * 2), keep, x.sc.y);
        ki += 1;
    }
}

/// Flip every KDA layer's current slot (after keepKda's work is encoded).
pub fn flipKda(x: *Ctx) void {
    for (0..x.c.countKind(.kda)) |ki| x.s.kda[ki].cur = 1 - x.s.kda[ki].cur;
}

test {
    std.testing.refAllDecls(@This());
}

//! MiniMax-M3.1-Flash's TP forward on CUDA: the Metal family's layer loop with every rank's partials gathered.

const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const weights = @import("cuda_weights.zig");
const state = @import("cuda_state.zig");
const kern = @import("cuda_kernels.zig");
const sched = @import("forward_schedule.zig");

pub const State = state.State;
pub const Buffers = state.Buffers;

/// The EXL3 kernels: dense projections (their scratch grows with each weight's reserve), the grouped experts.
pub const Exl3 = struct {
    dense: cuda.exl3.Dense,
    experts: cuda.exl3_experts.Experts,
    grouped: cuda.exl3_grouped.Grouped,
};

/// A forward's kernels: EXL3 projections and experts, the lane (bf16 indexer, dspark/'s MXFP8), the router, our glue.
pub const Modules = struct {
    gpa: std.mem.Allocator,
    experts_mod: cuda.Module, // the grouped plan's router
    x3: *Exl3,
    lane: cuda.qmmf.Lane,
    router: cuda.grouped.Router,
    k: kern.Kernels,

    pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, ctx: *const cuda.Context) !Modules {
        var m: Modules = .{ .gpa = gpa, .experts_mod = try cuda.Module.load(d, cuda.kernels.experts), .x3 = undefined, .lane = undefined, .router = undefined, .k = undefined };
        errdefer m.experts_mod.unload();
        m.x3 = try gpa.create(Exl3);
        errdefer gpa.destroy(m.x3);
        m.x3.dense = try cuda.exl3.Dense.load(d);
        errdefer m.x3.dense.unload();
        m.x3.experts = try cuda.exl3_experts.Experts.load(d);
        errdefer m.x3.experts.unload();
        m.x3.grouped = .{ .d = d, .kernels = &m.x3.experts };
        m.lane = try cuda.qmmf.Lane.load(d, @intCast(try ctx.attribute(.compute_capability_major)));
        errdefer m.lane.unload();
        m.router = try cuda.grouped.Router.resolve(m.experts_mod);
        m.k = try kern.Kernels.load(d);
        return m;
    }

    pub fn deinit(m: *Modules) void {
        m.k.unload();
        m.lane.unload();
        m.x3.grouped.deinit();
        m.x3.experts.unload();
        m.x3.dense.unload();
        m.gpa.destroy(m.x3);
        m.experts_mod.unload();
        m.* = undefined;
    }

    /// What the loader uploads with.
    pub fn tools(m: *const Modules, d: *const cuda.Driver, s: cuda.Stream) weights.Tools {
        return .{ .d = d, .stream = s, .dense = &m.x3.dense };
    }

    /// The grouped experts' scratch for a window of `rows` (allocated before serving, never mid-forward).
    pub fn reserve(m: *const Modules, c: *const cfg.Config, share: anytype, rows: usize, prefill: bool) !void {
        const pairs = rows * c.served();
        const tile: usize = if (prefill) 64 else 16;
        const ni = share.moe.len();
        const up = try cuda.exl3_grouped.Grouped.bytes(c.hidden, ni, pairs, tile, try cuda.exl3_experts.plan(c.hidden, ni, true), 2);
        const down = try cuda.exl3_grouped.Grouped.bytes(ni, c.hidden, pairs, tile, try cuda.exl3_experts.plan(ni, c.hidden, false), 1);
        const need = @max(up, down);
        const g = &m.x3.grouped;
        if (g.storage != null and g.storage.?.len >= need) return;
        const replacement = try cuda.DeviceBuffer.alloc(g.d, need);
        if (g.storage) |*old| old.free();
        g.storage = replacement;
    }

    fn grouped(m: *const Modules) cuda.experts.Grouped {
        return .{ .exl3 = &m.x3.grouped };
    }
};

/// How the ranks' partials meet: one rank alone, or every rank's slot gathered over NCCL (RoCE for small ones).
pub const Exchange = union(enum) {
    local,
    nccl: struct { lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, group: ?*const cuda.tp_group.Group = null },
};

/// Called after each layer with the residual rows (a reference check's dumps).
pub const Watch = struct { ctx: *anyopaque, call: *const fn (*anyopaque, usize, u64, usize) anyerror!void };

/// The engine's image rows and the sequence the forward runs on (they splice into that sequence's rows only).
pub const ImageRows = struct { rows: u64, spans: []const @import("cuda_vision.zig").Span };

/// One stream's rows in a shared forward: rows [row0, row0 + rows) on its sequence.
pub const Seg = struct { st: *State, row0: usize, rows: usize };

pub const Forward = struct {
    d: *const cuda.Driver,
    m: *const Modules,
    w: *const weights.Weights,
    stream: cuda.Stream,
    b: *Buffers,
    exchange: Exchange = .local,
    watch: ?Watch = null,
    taps: ?u64 = null, // a drafter's feature rows [rows][taps][hidden] bf16
    tap_at: []const i32 = &.{}, // each layer's tap slot, or -1
    images: ?ImageRows = null, // a prompt pass's image rows over their positions (its sequence only)
    /// A prompt chunk's last-layer first row (cuda_prompt_tail.first): rows before it stop at their cache writes.
    tail: ?usize = null,

    fn c(f: *const Forward) *const cfg.Config {
        return &f.w.config;
    }

    /// Every rank's partial of `rows` rows (`slots` a row) into every rank's gathered buffer, rank order.
    pub fn gather(f: *const Forward, rows: usize, slots: usize) !void {
        const bytes = rows * slots * f.c().hidden * 4;
        switch (f.exchange) {
            .local => {},
            .nccl => |n| {
                const mine = f.b.gathered + f.w.share.rank * bytes;
                if (n.group) |g| return g.allGather(f.stream, mine, f.b.gathered, bytes);
                try n.lib.check(n.lib.api.ncclAllGather(mine, f.b.gathered, rows * slots * f.c().hidden, .f32, n.comm, f.stream.handle), "ncclAllGather");
            },
        }
    }

    /// This rank's slot of the gathered buffer for a site of `slots` a row.
    pub fn slot(f: *const Forward, rows: usize, slots: usize) u64 {
        return f.b.gathered + f.w.share.rank * rows * slots * f.c().hidden * 4;
    }

    /// y [rows][w.n] (bf16, or fp32 a TP rank's partial) = packed bf16 x [rows][w.k] through an EXL3 projection.
    pub fn x3(f: *const Forward, w: weights.Linear, x: u64, rows: usize, y: u64, out: cuda.qmmf.Out) !void {
        const dt: cuda.exl3.DType = if (out == .f32) .f32 else .bf16;
        const dense = &f.m.x3.dense;
        if (f.b.prefill) return dense.prompt(f.stream, w, x, .bf16, rows, y, dt);
        try dense.decode(f.stream, w, x, .bf16, rows, y, dt);
    }

    /// The same through a lane weight, x rows `ldx` apart.
    pub fn mx(f: *const Forward, w: weights.Mx, x: u64, ldx: usize, rows: usize, y: u64, out: cuda.qmmf.Out) !void {
        try f.m.lane.matmulOut(f.stream, x, ldx, rows, w, y, out, f.b.part);
    }

    /// `ids` at each segment's positions: the last row's logits (a prompt chunk) or every row's, the caches written.
    pub fn run(f: *const Forward, ids: []const i32, segs: []const Seg) !void {
        try f.upload(ids, segs);
        return f.launches(ids.len, segs);
    }

    /// The window's checks and its ids' upload, ahead of its launches.
    pub fn upload(f: *const Forward, ids: []const i32, segs: []const Seg) !void {
        const R = ids.len;
        const b = f.b;
        if (R == 0 or R > b.rows or segs.len == 0) return error.BadWindow;
        var total: usize = 0;
        for (segs) |g| {
            if (g.rows == 0 or g.st.pos + g.rows > g.st.capacity or g.st.capacity > b.context) return error.ContextFull;
            total += g.rows;
        }
        if (total != R) return error.BadWindow;
        for (ids) |id| if (id < 0 or id >= f.c().vocab) return error.InvalidMiniMaxToken; // embed reads row id unchecked
        try cuda.copy_source.enqueue(f.d, b.ids, std.mem.sliceAsBytes(ids), f.stream);
    }

    /// `run` past its ids' upload: every launch, with no host wait, read or upload (a graph records it whole).
    pub fn launches(f: *const Forward, R: usize, segs: []const Seg) !void {
        const t0: usize = if (f.tail) |x| x else 0;
        if (t0 > R or (t0 > 0 and (segs.len != 1 or !f.b.prefill))) return error.BadWindow;
        try sched.run(&Bind{ .f = f, .r = R, .segs = segs });
    }

    /// Where a window of `rows` keeps its projections in b.qkv: q, k, v and index q | index k, each [rows][width].
    pub fn projections(f: *const Forward, rows: usize) struct { q: u64, k: u64, v: u64, i: u64 } {
        const co = f.c();
        const s = f.w.share;
        const D: usize = co.head_dim;
        const q = f.b.qkv;
        const k = q + rows * s.queries(co).len() * D * 2;
        const v = k + rows * s.kv.len() * D * 2;
        return .{ .q = q, .k = k, .v = v, .i = v + rows * s.kv.len() * D * 2 };
    }

    /// gate and up of b.x, SwiGLU-OAI, down into `out` (fp32 partial rows).
    pub fn mlp(f: *const Forward, m: weights.Mlp, inter: usize, R: usize, out: u64, kind: cuda.qmmf.Out) !void {
        const b = f.b;
        const co = f.c();
        const up = b.gu + R * inter * 2;
        try f.x3(m.gate, b.x, R, b.gu, .bf16);
        try f.x3(m.up, b.x, R, up, .bf16);
        try kern.swigluOai(&f.m.k, f.stream, b.gu, up, b.act, R, inter, inter, co.swiglu_alpha, co.swiglu_limit);
        try f.x3(m.down, b.act, R, out, kind);
    }

    /// dspark/'s MLP: gate | up stacked on the lane, SwiGLU-OAI, down into `out`.
    pub fn mlpMx(f: *const Forward, m: weights.MxMlp, inter: usize, R: usize, out: u64, kind: cuda.qmmf.Out) !void {
        const b = f.b;
        const co = f.c();
        try f.mx(m.gu, b.x, co.hidden, R, b.gu, .bf16);
        try kern.swigluOai(&f.m.k, f.stream, b.gu, b.gu + inter * 2, b.act, R, inter, 2 * inter, co.swiglu_alpha, co.swiglu_limit);
        try f.mx(m.down, b.act, inter, R, out, kind);
    }

    /// The routed and shared experts on b.x: this rank's partial rows (routed weighted, shared) into its slot.
    fn moe(f: *const Forward, m: weights.Moe, R: usize) !void {
        const b = f.b;
        const co = f.c();
        const h: usize = co.hidden;
        const topk: usize = co.topk;
        const emit: usize = co.served();
        const pairs = R * emit;
        try kern.router(&f.m.k, f.stream, b.x, m.router, b.logits32, R, h, co.experts);
        try kern.route(&f.m.k, f.stream, b.logits32, m.bias, b.pick, b.wts, R, co.experts, topk, emit);
        const tile: usize = if (b.prefill) 64 else 16;
        try f.m.router.route(f.stream, b.pick, pairs, co.experts, tile, b.plan());
        const g = f.m.grouped();
        const in_up: cuda.experts.Rows = .{ .x = b.x, .stride = h, .slots = emit };
        const in_down: cuda.experts.Rows = .{ .x = b.eact, .stride = m.routed.width };
        // one path for a prompt chunk and a window: every pick's down rows in fp32, so a row's bits never depend on it
        try g.decode(f.stream, .up, in_up, m.routed, b.plan(), b.eact, b.max_items, pairs, tile, -1);
        try g.decode(f.stream, .down_f32, in_down, m.routed, b.plan(), b.ey, b.max_items, pairs, tile, -1);
        try f.mlp(m.shared, f.w.share.shared.len(), R, b.sy, .f32);
        try kern.moePartial(&f.m.k, f.stream, b.ey, b.wts, b.sy, f.slot(R, 2), R, emit, h);
    }

    /// Whether segment `g`'s attention scores and selects index blocks first (more blocks than it attends).
    pub fn sparse(f: *const Forward, g: Seg) bool {
        const co = f.c();
        return co.blocks(g.st.pos + g.rows) > co.topk_blocks;
    }

    /// One segment's rows prepared (q, k, v, index pair), its rows from `from` selected and attended into b.o.
    fn attention(f: *const Forward, a: weights.Attention, j: usize, g: Seg, window: usize, from: usize) !void {
        const b = f.b;
        const co = f.c();
        const s = f.w.share;
        const hq = s.queries(co).len();
        const hk = s.kv.len();
        const hi = hk;
        const D: usize = co.head_dim;
        const st = g.st;
        const R = g.rows;
        const pos = st.pos;
        const base = g.row0;
        const q = b.q + base * hq * D * 2;
        const iq = b.iq + base * hi * co.index_dim * 2;
        const o = b.o + base * hq * D * 2;
        const in = f.projections(window); // the window's parts, this segment's rows from row0
        const iw = (hi + 1) * co.index_dim;
        try kern.prep(&f.m.k, f.stream, .{
            .xq = kern.Rows.of(in.q + base * hq * D * 2, hq * D),
            .xk = kern.Rows.of(in.k + base * hk * D * 2, hk * D),
            .xv = kern.Rows.of(in.v + base * hk * D * 2, hk * D),
            .xi = kern.Rows.of(in.i + base * iw * 2, iw),
            .qw = a.q_norm,
            .kw = a.k_norm,
            .iqw = a.iq_norm,
            .ikw = a.ik_norm,
            .q = q,
            .iq = iq,
            .kc = st.keys(j),
            .vc = st.values(co, j),
            .ik = st.indexKeys(co, j),
            .rows = R,
            .pos = pos,
            .hq = hq,
            .hk = hk,
            .hi = hi,
            .rotary = co.rotary,
            .eps = co.eps,
            .theta = co.theta,
        });
        if (from == R) return; // its keys, values and index keys are in the caches; nothing reads its rows
        const nb = co.blocks(pos + R);
        const topk: usize = co.topk_blocks;
        const all = nb <= topk;
        const sel_at = base * hi;
        const scores = b.scores + sel_at * co.blocks(b.context) * 4;
        const sel = b.sel + sel_at * topk * 4;
        // every row on the tensor units, a prompt chunk's and a window's alike: a row's bits never depend on its window
        const words = b.selWords(co);
        const bits = b.bits + sel_at * words * 4;
        // the tail's rows from their own pointers and position; the selection's scratch is the call's own
        const n = R - from;
        const at = pos + from;
        const tq = q + from * hq * D * 2;
        const tiq = iq + from * hi * co.index_dim * 2;
        const to = o + from * hq * D * 2;
        if (!all) {
            try kern.indexScores(&f.m.k, f.stream, tiq, st.indexKeys(co, j), scores, n, at, hi, nb);
            try kern.indexSelect(&f.m.k, f.stream, scores, sel, bits, n, at, hi, nb, topk, words);
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        try kern.attnPrompt(&f.m.k, f.stream, tq, st.keys(j), st.values(co, j), bits, to, n, at, hq, hk, if (all) 0 else words, scale);
    }

    /// The first `keep` rows of the last forward committed on each segment's sequence.
    pub fn commit(segs: []const Seg, keep: []const usize) !void {
        for (segs, keep) |g, k| {
            if (k == 0 or k > g.st.pending) return error.BadCommit;
            g.st.pos += k;
            g.st.pending = 0;
        }
    }
};

/// The shared forward schedule's CUDA binding: a forward, its row window and its segments.
pub const Bind = struct {
    f: *const Forward,
    r: usize,
    segs: []const Seg,

    pub fn layers(bd: *const Bind) usize {
        return bd.f.w.layers.len;
    }

    pub fn rows(bd: *const Bind) usize {
        return bd.r;
    }

    pub fn tail(bd: *const Bind) usize {
        return bd.f.tail orelse 0;
    }

    pub fn embed(bd: *const Bind) !void {
        const f = bd.f;
        try kern.embed(&f.m.k, f.stream, f.b.ids, f.w.embed, f.b.resid, bd.r, f.c().hidden);
    }

    pub fn images(bd: *const Bind) !void {
        const f = bd.f;
        if (f.images) |im| if (bd.segs.len == 1) try @import("cuda_vision.zig").splice(&f.m.k, f.stream, im.rows, im.spans, bd.segs[0].st.pos, bd.segs[0].st.pos + bd.r, f.b.resid);
    }

    pub fn inputNorm(bd: *const Bind) !void {
        const f = bd.f;
        try kern.norm(&f.m.k, f.stream, f.b.resid, f.w.layers[0].in_norm, f.b.x, bd.r, f.c().hidden, f.c().eps);
    }

    /// q, k, v and the index pair of layer `i` into the window's parts of b.qkv.
    pub fn attnInputs(bd: *const Bind, i: usize) !void {
        const f = bd.f;
        const l = f.w.layers[i];
        const in = f.projections(bd.r);
        try f.x3(l.attn.q, f.b.x, bd.r, in.q, .bf16);
        try f.x3(l.attn.k, f.b.x, bd.r, in.k, .bf16);
        try f.x3(l.attn.v, f.b.x, bd.r, in.v, .bf16);
        try f.mx(l.attn.index, f.b.x, f.c().hidden, bd.r, in.i, .bf16);
    }

    /// Every segment's rows prepared, selected and attended; rows < `from` stop at their cache writes.
    pub fn attend(bd: *const Bind, i: usize, from: usize) !void {
        const f = bd.f;
        for (bd.segs) |g| try f.attention(f.w.layers[i].attn, i, g, bd.r, from);
    }

    /// The o projection's fp32 partials gathered, then the residual add normed by `l.post_norm`.
    pub fn attnOut(bd: *const Bind, i: usize, from: usize) !void {
        const f = bd.f;
        const co = f.c();
        const l = f.w.layers[i];
        const n = bd.r - from;
        const resid = f.b.resid + from * co.hidden * 4;
        const ow: usize = f.w.share.queries(co).len() * @as(usize, co.head_dim); // this rank's query heads' width
        try f.x3(l.attn.o, f.b.o + from * ow * 2, n, f.slot(n, 1), .f32);
        try f.gather(n, 1);
        try kern.addNorm(&f.m.k, f.stream, resid, f.b.gathered, f.w.share.world, 1, 1.0, l.post_norm, f.b.x, n, co.hidden, co.eps);
    }

    /// Dense or routed feed-forward's partials gathered, then the residual add normed by `next`.
    pub fn feedForward(bd: *const Bind, i: usize, from: usize) !void {
        const f = bd.f;
        const co = f.c();
        const l = f.w.layers[i];
        const n = bd.r - from;
        const resid = f.b.resid + from * co.hidden * 4;
        const next = if (i + 1 < f.w.layers.len) f.w.layers[i + 1].in_norm else 0;
        switch (l.ffn) {
            .dense => |m| {
                try f.mlp(m, f.w.share.dense.len(), n, f.slot(n, 1), .f32);
                try f.gather(n, 1);
                try kern.addNorm(&f.m.k, f.stream, resid, f.b.gathered, f.w.share.world, 1, 1.0, next, f.b.x, n, co.hidden, co.eps);
            },
            .moe => |m| {
                try f.moe(m, n);
                try f.gather(n, 2);
                try kern.addNorm(&f.m.k, f.stream, resid, f.b.gathered, f.w.share.world, 2, co.routed_scale, next, f.b.x, n, co.hidden, co.eps);
            },
        }
    }

    /// The drafter's feature tap and a reference check's watch on the layer's residual rows.
    pub fn afterLayer(bd: *const Bind, i: usize) !void {
        const f = bd.f;
        if (f.taps) |t| if (i < f.tap_at.len and f.tap_at[i] >= 0) try kern.tap(&f.m.k, f.stream, f.b.resid, t, bd.r, f.c().hidden, 5, @intCast(f.tap_at[i]));
        if (f.watch) |wt| try wt.call(wt.ctx, i, f.b.resid, bd.r);
    }

    /// The segments' pending rows, then the final norm and head unless the tail read no rows.
    pub fn finish(bd: *const Bind) !void {
        const f = bd.f;
        const co = f.c();
        for (bd.segs) |g| g.st.pending = g.rows;
        if (bd.tail() == bd.r) return; // no row of the chunk is read: its head is not either
        const first: usize = if (f.b.prefill) bd.r - 1 else 0;
        const n = bd.r - first;
        try kern.norm(&f.m.k, f.stream, f.b.resid + first * co.hidden * 4, f.w.norm, f.b.fnormed, n, co.hidden, co.eps);
        try f.x3(f.w.head, f.b.fnormed, n, f.b.logits, .bf16);
    }
};

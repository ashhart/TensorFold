//! The DFlash2 drafter on CUDA behind core/lanes/drafter.zig: a tap ring a stream, 7 drafts as a chain or a tree.
const std = @import("std");
const platform = @import("sys");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const weights = @import("cuda_draft_weights.zig");
pub const tree = @import("cuda_draft_tree.zig");
const profile = @import("cuda_startup_profile.zig");
pub const precision = @import("cuda_draft_precision.zig");
const draft_prior = @import("draft_prior.zig");
pub const trace = @import("cuda_draft_trace.zig");

const E = engine.Engine;
const DeviceBuffer = cuda.DeviceBuffer;
const dr = lanes.drafter;
const absorbs = @import("cuda_draft_absorb.zig");
const support = @import("cuda_draft_support.zig");
const Stream = lanes.Stream;

const max_rows = support.max_rows;
const lp_words = support.lp_words;
const lp_top = support.lp_top;

pub const Config = @import("cuda_draft_config.zig").Config;
pub const frame = @import("cuda_draft_frame.zig");
pub const seen = @import("cuda_draft_seen.zig");
pub const memory = @import("cuda_draft_memory.zig");
pub const spine = @import("cuda_dspine_frame.zig");
pub const graphs = @import("cuda_draft_graphs.zig");
const Fns = struct { gather_taps: cuda.Function, gather_rows: cuda.Function, dyn_conv: cuda.Function, norm_rope: cuda.Function, ring_put: cuda.Function, attn: cuda.Function, dyn_conv_batch: cuda.Function, norm_rope_batch: cuda.Function, mask_rows: cuda.Function, attn_partial: cuda.Function, attn_merge: cuda.Function };

/// qwen35_draft.cu's TapRows.
pub const TapRows = extern struct { n: c_int, rows: [engine.most_window]c_int };

pub const Ctx = support.Ctx;
pub const fullHeadEnabled = support.fullHeadEnabled;
pub const Draft = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    e: *E,
    projection_role: precision.Role = .proposal,
    full_head: bool = true,
    c: Config,
    w: weights.Weights,
    mod: cuda.Module,
    fns: Fns,
    // engine-x-drafter switches, all default off: TF_X_DRAFT_ATTN_KV, TF_X_DRAFT_GATHER, TF_X_DRAFT_HEAD_RECENT
    attn_kv: ?cuda.Function = null,
    attn_check: ?frame.AttnCheck = null, // TF_X_DRAFT_ATTN_KV=2 (verify) or 3 (planted control)
    gather_vec: ?struct { taps: cuda.Function, rows: cuda.Function } = null,
    head_recent: usize = 0,
    head_seen: ?*seen.Seen = null, // TF_X_DRAFT_HEAD_SEEN: the narrow head plus the seen out-of-span tiles
    scratch: DeviceBuffer,
    selection_base: usize = 0,
    drawn: struct { sampling: ?lanes.Sampling = null, position: u64 = 0 } = .{},
    segments: u64 = 0,
    pm: u64 = 0,
    pl: u64 = 0,
    po: u64 = 0,
    at: usize = 0,
    // absorb rows (max_rows) and block rows (block), all bf16 unless said
    taps_in: u64,
    th: u64,
    thn: u64,
    kabs: u64,
    kn: u64,
    vabs: u64,
    xs: u64, // 64-group sums for the projections (f32)
    h: u64,
    h2: u64,
    x: u64,
    xin: u64,
    dyn: u64,
    qraw: u64,
    q: u64,
    kraw: u64,
    kb: u64,
    vb: u64,
    att: u64,
    o: u64,
    gate: u64,
    up: u64,
    act: u64,
    logits: u64,
    words: u64, // u32 logprob words a row
    parts: u64, // topkRows' slice candidates
    hp: u64,
    ids: u64, // u32 the block's ids
    ds: u64 = 0, // DSpine's bridge rows (cuda_dspine_frame.zig's Bufs)
    spine: *spine.Spine = undefined, // DSpine's bridge (c.kind == .dspine)
    staged: cuda.HostBuffer, // pinned: the ids up, the words and projected rows down
    streams: std.AutoHashMapUnmanaged(*Stream, *Ctx) = .empty,
    /// Contexts between streams, allocated and run once (`reserve`), as the driver stalls a buffer's first kernel.
    pool: std.ArrayList(*Ctx) = .empty,
    /// Grown trees' nodes offered and landed, by own chance: the nodes' chances the round loop prices.
    landing: tree.Landing = .{},
    trace: ?*trace.Trace = null, // TF_Q35_DFLASH_TRACE, read once at open; no data is copied unless set
    absorb_batch: bool = false, // TF_Q35_DFLASH_ABSORB_BATCH, read once at open
    /// One level of a hold (a hold drafts every level at once; timed at load, over the block's levels).
    step_ms: f64 = 1.0,
    /// The target's window ms by rows (cuda_native.zig times them), for the round loop's prices.
    costs: [engine.most_window]lanes.config.Cost = undefined,
    n_costs: usize = 0,
    tree_nodes: usize = 0,
    startup: profile.Times = .{},
    frame_streams: usize = 1,
    scratch_one: usize = 0,
    target_taps: usize = 0,
    /// TF_QWEN_KV_PAGES: a stream's ring is a view of its target lane's run (null: the contexts own theirs).
    ring_of: ?RingOf = null,
    graphs: graphs.Graphs = .{},
    pub const TapRows = @import("cuda_draft.zig").TapRows;
    /// all: every stream is a pool lane (TF_QWEN_KV_PAGES_ALL), so the drafter keeps no ring of its own.
    pub const RingOf = struct { ctx: *anyopaque, ring: *const fn (*anyopaque, *Stream) ?u64, all: bool = false };
    const words_at = frame.words_at;
    pub const hp_at = frame.hp_at;
    pub const stagedLen = frame.stagedLen;
    pub fn init(gpa: std.mem.Allocator, io: std.Io, e: *E, dir: []const u8) !*Draft {
        const nodes = try tree.nodes();
        const started = profile.now(io);
        const c = try Config.read(gpa, io, dir, e.g);
        const d = try gpa.create(Draft);
        errdefer gpa.destroy(d);
        d.* = .{ .gpa = gpa, .io = io, .e = e, .c = c, .w = undefined, .mod = undefined, .fns = undefined, .scratch = undefined, .taps_in = 0, .th = 0, .thn = 0, .kabs = 0, .kn = 0, .vabs = 0, .xs = 0, .h = 0, .h2 = 0, .x = 0, .xin = 0, .dyn = 0, .qraw = 0, .q = 0, .kraw = 0, .kb = 0, .vb = 0, .att = 0, .o = 0, .gate = 0, .up = 0, .act = 0, .logits = 0, .words = 0, .parts = 0, .hp = 0, .ids = 0, .staged = undefined, .absorb_batch = absorbs.on() };
        d.tree_nodes = nodes;
        d.mod = try cuda.Module.load(e.d, cuda.kernels.qwen35_draft);
        errdefer d.mod.unload();
        inline for (@typeInfo(Fns).@"struct".field_names) |name| @field(d.fns, name) = try d.mod.function("tf_q35d_" ++ name);
        const kv_mode = try platform.environment.read(u32, "TF_X_DRAFT_ATTN_KV", 0);
        if (c.kind == .dflash2 and c.heads == 4 * c.kv_heads and c.block % 4 == 0 and kv_mode > 0) {
            d.attn_kv = try d.mod.function("tf_q35d_attn_partial_kv");
            if (kv_mode >= 2 and c.heads == 32 and c.chunks() == 9) d.attn_check = .{ .buf = try DeviceBuffer.alloc(e.d, frame.attn_check_slots * (2 + c.head_dim) * 4), .check = try d.mod.function("tf_q35d_attn_check"), .control = kv_mode == 3 };
        }
        if ((c.n_taps * c.hidden) % 8 == 0 and try platform.environment.read(bool, "TF_X_DRAFT_GATHER", false)) d.gather_vec = .{ .taps = try d.mod.function("tf_q35d_gather_taps_vec"), .rows = try d.mod.function("tf_q35d_gather_rows_vec") };
        if (c.kind == .dflash2) d.head_recent = try platform.environment.read(usize, "TF_X_DRAFT_HEAD_RECENT", 0);
        const seen_mode = if (c.kind == .dflash2) try platform.environment.read(u32, "TF_X_DRAFT_HEAD_SEEN", 0) else 0;
        if (seen_mode > 0) d.head_seen = try seen.Seen.create(gpa, e);
        if (seen_mode == 2) if (d.head_seen) |sn| try sn.startVerify(gpa, e);
        if (d.attn_kv != null or d.gather_vec != null or d.head_recent > 0 or d.head_seen != null) std.debug.print("engine-x-drafter: TF_X_DRAFT_ATTN_KV={d} TF_X_DRAFT_GATHER={d} TF_X_DRAFT_HEAD_RECENT={d} TF_X_DRAFT_HEAD_SEEN={d}\n", .{ if (d.attn_check) |k| @as(u32, if (k.control) 3 else 2) else @intFromBool(d.attn_kv != null), @intFromBool(d.gather_vec != null), d.head_recent, @intFromBool(d.head_seen != null) });
        d.w = try weights.load(gpa, io, e, dir, .{ .hidden = c.hidden, .intermediate = c.intermediate, .layers = c.layers, .vocab = c.vocab, .q_width = c.qWidth(), .kv_width = c.kvWidth(), .head_dim = c.head_dim, .dynamic = c.dynamic(), .rank = c.rank, .taps = c.n_taps, .dflash2 = c.kind == .dflash2 });
        errdefer d.w.deinit(gpa);
        if (c.kind == .dspine) d.spine = try spine.init(gpa, io, e, dir, c, d.mod);
        errdefer if (c.kind == .dspine) spine.deinit(gpa, d.spine);
        d.scratch = try DeviceBuffer.alloc(e.d, try d.scratchBytes());
        errdefer d.scratch.free();
        d.scratch_one = d.scratch.len;
        try d.scratch.fill8(0, null);
        d.at = 0;
        _ = try d.layout(true);
        d.staged = try cuda.HostBuffer.alloc(e.d, try frame.stagedBytes(@max(c.rank, 2 * c.topk * c.topk)));
        errdefer d.staged.free();
        d.trace = trace.Trace.fromEnv(gpa, io);
        errdefer trace.drop(&d.trace);
        // the first context, and a hold timed on it (the quickest of several: the first ones pay the driver's stalls)
        const ctx = try d.create();
        errdefer d.drop(ctx);
        try e.stream.synchronize();
        const warm_start = profile.now(io);
        try d.absorb(ctx, d.taps_in, 0, 1, null, true);
        var quickest: f64 = std.math.inf(f64);
        for (0..8) |_| {
            ctx.end = 1;
            const t0 = std.Io.Clock.awake.now(io);
            try d.hold(ctx, 0, 1, c.block - 1, null);
            quickest = @min(quickest, @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6);
        }
        d.step_ms = quickest / @as(f64, @floatFromInt(c.block - 1));
        ctx.* = .{ .ring = ctx.ring, .trace_snapshot = ctx.trace_snapshot };
        try d.pool.append(gpa, ctx);
        d.startup.warmups += profile.elapsed(io, warm_start);
        d.startup.load = profile.elapsed(io, started) - d.startup.reserve - d.startup.warmups;
        d.graphs.on = c.kind == .dflash2 and graphs.enabled();
        d.graphs.stats.on = c.kind == .dflash2 and graphs.statsEnabled();
        d.full_head = c.kind == .dflash2 and fullHeadEnabled();
        if (d.trace != null and d.c.kind == .dflash2) {
            const t = d.trace.?;
            t.steps = try gpa.alloc(tree.GrowNode, frame.max_streams * (engine.most_window + 1) * lanes.draft_tree.branch);
            t.captures = try gpa.alloc(tree.GrowTrace, frame.max_streams);
        }
        return d;
    }
    /// The drafter's taps (the target's layers it reads).
    pub fn taps(d: *const Draft) []const u32 {
        return d.c.taps[0..d.c.n_taps];
    }

    /// The target's measured window cost, published after the complete reset-cache width sweep.
    pub fn setCost(d: *Draft, rows: u32, ms: f64) void {
        if (platform.environment.read(bool, "TF_TIMING", false) catch false) std.debug.print("[timing] window {d} rows {d:.2} ms (a hold level {d:.2})\n", .{ rows, ms, d.step_ms });
        if (d.n_costs < d.costs.len) {
            d.costs[d.n_costs] = .{ .width = rows, .ms = ms };
            d.n_costs += 1;
        }
    }

    pub fn deinit(d: *Draft) void {
        trace.drop(&d.trace);
        if (graphs.enabled() or d.graphs.stats.on) d.graphs.deinit(d.gpa);
        var it = d.streams.valueIterator();
        while (it.next()) |ctx| d.drop(ctx.*);
        d.streams.deinit(d.gpa);
        for (d.pool.items) |ctx| d.drop(ctx);
        d.pool.deinit(d.gpa);
        d.staged.free();
        d.scratch.free();
        if (d.head_seen) |sn| sn.destroy(d.gpa);
        if (d.c.kind == .dspine) spine.deinit(d.gpa, d.spine);
        d.w.deinit(d.gpa);
        d.mod.unload();
        d.gpa.destroy(d);
    }

    /// One stream's bytes, before the drafter loads: its ring, the target's taps of `hidden` and a frame's scratch.
    pub fn streamBytesFor(c: Config, hidden: usize, tap_rows: usize) !usize {
        var d: Draft = undefined;
        d.c = c;
        d.frame_streams = 1;
        return c.ringBytes() + tap_rows * c.n_taps * hidden * 2 + try d.layout(false);
    }

    fn scratchBytes(d: *Draft) !usize {
        d.at = 0;
        return d.layout(false);
    }

    fn bytes(factors: anytype) !usize {
        var value: usize = 1;
        inline for (factors) |factor| value = try std.math.mul(usize, value, factor);
        return value;
    }

    /// The scratch rows, measured (nothing assigned) or assigned from the scratch buffer.
    pub fn layout(d: *Draft, assign: bool) !usize {
        const c = d.c;
        if (d.frame_streams == 0 or d.frame_streams > frame.max_streams) return error.BadDraftFrame;
        const B = c.block * d.frame_streams;
        const R = @max(max_rows, B);
        const sizes = .{
            .{ "taps_in", try bytes(.{ R, c.n_taps, c.hidden, 2 }) },                 .{ "th", try bytes(.{ R, c.hidden, 2 }) },            .{ "thn", try bytes(.{ R, c.hidden, 2 }) },                         .{ "kabs", try bytes(.{ R, c.kvWidth(), 2 }) },
            .{ "kn", try bytes(.{ R, c.kvWidth(), 2 }) },                             .{ "vabs", try bytes(.{ R, c.kvWidth(), 2 }) },       .{ "xs", try bytes(.{ R, c.n_taps, (c.hidden / 64), 4 }) },         .{ "h", try bytes(.{ B, c.hidden, 2 }) },
            .{ "h2", try bytes(.{ B, c.hidden, 2 }) },                                .{ "x", try bytes(.{ B, c.hidden, 2 }) },             .{ "xin", try bytes(.{ B, c.hidden, 2 }) },                         .{ "dyn", try bytes(.{ B, c.dynamic(), 2 }) },
            .{ "qraw", try bytes(.{ B, c.qWidth(), 2 }) },                            .{ "q", try bytes(.{ B, c.qWidth(), 2 }) },           .{ "kraw", try bytes(.{ B, c.kvWidth(), 2 }) },                     .{ "kb", try bytes(.{ B, c.kvWidth(), 2 }) },
            .{ "vb", try bytes(.{ B, c.kvWidth(), 2 }) },                             .{ "att", try bytes(.{ B, c.qWidth(), 2 }) },         .{ "o", try bytes(.{ B, c.hidden, 2 }) },                           .{ "gate", try bytes(.{ B, c.intermediate, 2 }) },
            .{ "up", try bytes(.{ B, c.intermediate, 2 }) },                          .{ "act", try bytes(.{ B, c.intermediate, 2 }) },     .{ "logits", try bytes(.{ B, c.vocab, 2 }) },                       .{ "words", try bytes(.{ B, lp_words, 4 }) },
            .{ "segments", try bytes(.{ d.frame_streams, @sizeOf(frame.Segment) }) }, .{ "pm", try bytes(.{ B, c.heads, c.chunks(), 4 }) }, .{ "pl", try bytes(.{ B, c.heads, c.chunks(), 4 }) },               .{ "po", try bytes(.{ B, c.heads, c.chunks(), c.head_dim, 4 }) },
            .{ "hp", try bytes(.{ B, c.rank, 2 }) },                                  .{ "ids", try bytes(.{ B, 4 }) },                     .{ "parts", cuda.sample.Draws.topkPartsBytes(c.vocab, c.topk, B) }, .{ "ds", spine.bytes(c, d.frame_streams) },
        };
        var total: usize = 0;
        inline for (sizes) |s| {
            const at = (try std.math.add(usize, total, 255)) & ~@as(usize, 255);
            total = try std.math.add(usize, at, s[1]);
            if (assign) @field(d, s[0]) = d.scratch.ptr + at;
        }
        return total;
    }

    fn drop(d: *Draft, ctx: *Ctx) void {
        ctx.trace_snapshot.deinit(d.gpa);
        if (!ctx.ring.borrowed) ctx.ring.free();
        d.gpa.destroy(ctx);
    }

    /// A new context, its ring touched once (an absorb, then a draft), so no request pays the driver's stall.
    fn create(d: *Draft) !*Ctx {
        const started = profile.now(d.io);
        const ctx = try d.gpa.create(Ctx);
        errdefer d.gpa.destroy(ctx);
        ctx.* = .{ .ring = try DeviceBuffer.alloc(d.e.d, d.c.ringBytes()) };
        errdefer ctx.ring.free();
        try ctx.ring.fill8(0, null);
        d.startup.reserve += profile.elapsed(d.io, started);
        const warm_start = profile.now(d.io);
        try d.absorb(ctx, d.taps_in, 0, 1, null, true); // any tap rows do: the drafter's own zeroed staging
        try d.hold(ctx, 0, 1, d.c.block - 1, null);
        ctx.* = .{ .ring = ctx.ring };
        d.startup.warmups += profile.elapsed(d.io, warm_start);
        return ctx;
    }

    /// `n` contexts ready in the pool, for the streams the server admits.
    pub fn reserve(d: *Draft, n: usize) !void {
        const started = profile.now(d.io);
        const previous_times = d.startup;
        try memory.resize(d, n);
        if (graphs.enabled()) d.graphs.clear(d.gpa);
        // with a pool the other streams' rings are lane runs (all: every stream's)
        const own = if (d.ring_of) |r| (if (r.all) 0 else @min(n, 1)) else n;
        try d.pool.ensureTotalCapacity(d.gpa, own);
        while (d.pool.items.len < own) d.pool.appendAssumeCapacity(try d.create());
        d.startup.reserve += profile.elapsed(d.io, started) - (d.startup.warmups - previous_times.warmups) - (d.startup.reserve - previous_times.reserve);
    }

    pub fn ringK(d: *Draft, ctx: *Ctx, layer: usize) u64 {
        return ctx.ring.ptr + layer * 2 * d.c.ringRows() * d.c.kvWidth() * 2;
    }

    pub fn ringV(d: *Draft, ctx: *Ctx, layer: usize) u64 {
        return d.ringK(ctx, layer) + d.c.ringRows() * d.c.kvWidth() * 2;
    }

    /// out (rows, n) = x (rows, k) through `l`, as the target's decode tiles or prompt GEMM, with the drafter's sums.
    pub fn proj(d: *Draft, l: cuda.qlinear.Affine4, x: u64, out: u64, rows: usize) !void {
        return d.projSums(l, x, out, rows, true);
    }

    /// proj over the x of an earlier proj or norm (nothing between writing x or xs): its group sums are in xs.
    pub fn projAgain(d: *Draft, l: cuda.qlinear.Affine4, x: u64, out: u64, rows: usize) !void {
        return d.projSums(l, x, out, rows, false);
    }

    /// proj of each of `ls` into `outs` over one x, its group sums taken once; decode() keeps each one's bits.
    pub fn projMany(d: *Draft, ls: []const cuda.qlinear.Affine4, x: u64, outs: []const u64, rows: usize) !void {
        return d.projManyInner(ls, x, outs, rows, true, true);
    }

    pub fn projManySums(d: *Draft, ls: []const cuda.qlinear.Affine4, x: u64, outs: []const u64, rows: usize, sums: bool) !void {
        return d.projManyInner(ls, x, outs, rows, sums, false);
    }

    fn projManyInner(d: *Draft, ls: []const cuda.qlinear.Affine4, x: u64, outs: []const u64, rows: usize, sums: bool, segmented: bool) !void {
        const e = d.e;
        if (ls.len == 0 or ls.len != outs.len) return error.UnexpectedTensor;
        const prompt = precision.prompt(d.projection_role, rows, precision.dflash_projection_prompt_cutoff);
        if ((!e.affine.pdl and !segmented) or (rows > 16 and (!e.affine.pdl or prompt)) or ls.len > cuda.qlinear.Affine4Kernels.segs_max or ls.len == 1) {
            for (ls, outs, 0..) |l, out, i| try d.projSums(l, x, out, rows, sums and i == 0);
            return;
        }
        if (sums) try e.run(e.fns.sums, .{ rows, (ls[0].k / 64 + 63) / 64, 1 }, .{ 64, 1, 1 }, .{ x, d.xs, @as(c_int, @intCast(ls[0].k)), @as(u64, 0) });
        var many: [cuda.qlinear.Affine4Kernels.segs_max]cuda.qlinear.Affine4Kernels.Out = undefined;
        for (ls, outs, many[0..ls.len]) |l, out, *m| m.* = .{ .q = l, .out = out };
        try e.affine.verifyManyRows(e.stream, x, d.xs, many[0..ls.len], rows);
    }

    pub fn projSums(d: *Draft, l: cuda.qlinear.Affine4, x: u64, out: u64, rows: usize, sums: bool) !void {
        return precision.affine(d.e, l, x, d.xs, out, rows, sums, d.projection_role);
    }

    /// out = the normed h, and its group sums into xs for a projAgain over out.
    pub fn norm(d: *Draft, h: u64, w: u64, out: u64, rows: usize) !void {
        const e = d.e;
        try e.run(e.fns.norm, .{ rows, 1, 1 }, .{ 256, 1, 1 }, .{ h, @as(u64, 0), w, out, d.c.eps, @as(c_int, @intCast(d.c.hidden)), @as(u64, 0), d.xs });
    }

    fn dynConv(d: *Draft, x: u64, dyn: u64, base: u64, res: u64, out: u64, rows: usize, branch: usize) !void {
        try d.e.run(d.fns.dyn_conv, .{ rows, 1, 1 }, .{ 256, 1, 1 }, .{ x, dyn, base, res, out, @as(c_int, @intCast(d.c.hidden)), @as(c_int, @intCast(d.c.group)), @as(c_int, @intCast(branch)) });
    }

    pub fn normRope(d: *Draft, x: u64, w: u64, out: u64, rows: usize, heads: usize, pos0: u64) !void {
        try d.e.run(d.fns.norm_rope, .{ rows * heads, 1, 1 }, .{ 32, 1, 1 }, .{ x, w, out, @as(c_int, @intCast(heads)), @as(c_int, @intCast(heads * d.c.head_dim)), @as(c_longlong, @intCast(pos0)), d.c.eps, d.c.theta });
    }

    /// Target rows [start, start + n) from the tap ring into the context; with `rows`, ring rows start + rows[i].
    pub fn absorb(d: *Draft, ctx: *Ctx, tap_ring: u64, start_: u64, n_: usize, rows_: ?[]const u32, prompt: bool) !void {
        const previous = d.projection_role;
        defer d.projection_role = previous;
        d.projection_role = if (prompt) .prompt else .live;
        if (rows_) |rs| if (rs.len != n_ or n_ > engine.most_window) return error.BadDraftRows;
        const span = absorbs.open(d, ctx, start_, n_); // the context's window opened for the rows
        var start = span.start;
        var n = span.n;
        while (n > 0) {
            const rows = @min(n, max_rows);
            if (!try graphs.absorb(d, ctx, tap_ring, start, rows, rows_, prompt)) try graphs.absorbRows(d, ctx, tap_ring, start, rows, rows_);
            start += rows;
            n -= rows;
            ctx.end = start;
        }
        absorbs.close(d, ctx);
    }

    /// A warmup or standalone hold goes through the same batched frame as shared lane holds.
    fn hold(d: *Draft, ctx: *Ctx, pending: u32, pos0: u64, depth: usize, shape: ?*const lanes.shape.Shape) !void {
        const item: dr.Hold = .{ .stream = undefined, .pending = pending, .position = pos0 + 1, .depth = @intCast(depth), .lanes = shape };
        try d.forward(&.{item}, &.{ctx});
    }

    /// The frame of the drafter's kind over `items`.
    fn forward(d: *Draft, items: []const dr.Hold, contexts: []const *Ctx) !void {
        return if (d.c.kind == .dspine) spine.forward(d, d.spine, items, contexts) else frame.forward(d, items, contexts);
    }

    pub fn candidates(d: *const Draft, rows: usize) tree.Candidates {
        const base = d.selection_base;
        const per = if (d.c.kind == .dspine) d.c.topk * d.c.topk * 4 else d.c.rank * 2; // a table row, or a projected row
        return .{ .table = d.c.kind == .dspine, .words = d.staged.bytes[words_at + base * lp_words * 4 ..][0 .. rows * lp_words * 4], .projected = d.staged.bytes[hp_at + base * per ..][0 .. rows * per], .topk = d.c.topk, .rank = d.c.rank, .predecessor = d.w.predecessor, .successor = d.w.successor, .sampling = d.drawn.sampling, .position = d.drawn.position };
    }
    pub fn traceCandidates(d: *Draft, ctx: *const Ctx) tree.Candidates {
        const saved = d.selection_base;
        d.selection_base = ctx.trace_base;
        defer d.selection_base = saved;
        return d.candidates(d.c.block - 1);
    }

    pub fn select(d: *Draft, ctx: *Ctx, pending: u32, rows: usize) void {
        tree.chain(d.candidates(rows), pending, ctx.held[0..rows]);
    }

    pub fn selectLanes(d: *Draft, ctx: *Ctx, pending: u32, rows: usize, shape: *const lanes.shape.Shape) !void {
        if (shape.parents.len > ctx.held.len) return error.TooManyLanes;
        try tree.lanesOf(d.candidates(rows), pending, rows, shape, ctx.held[0..shape.parents.len]);
        ctx.held_n = shape.parents.len;
    }

    pub fn selectHold(d: *Draft, ctx: *Ctx, it: dr.Hold) !void {
        const rows = d.c.block - 1;
        ctx.grown = 0;
        // a sampled hold's candidates ranked as its target draw ranks them (its seed, each draft's position)
        d.drawn = .{ .sampling = it.sampling, .position = it.position };
        defer d.drawn = .{};
        if (it.lanes) |shape| return d.selectLanes(ctx, it.pending, rows, shape);
        const limit = if (d.c.block == 16) d.tree_nodes else 0;
        if (limit > 0) {
            // the whole budget whenever drafts are asked: the block's forward costs the same at any depth
            const n = if (it.depth == 0) 0 else limit;
            const capture: ?*tree.GrowTrace = if (d.trace == null or d.trace.?.captures.len == 0) null else &d.trace.?.captures[ctx.trace_base / (d.c.block - 1)];
            ctx.grown = tree.growTraced(d.candidates(rows), it.pending, rows, n, &ctx.held, &ctx.parents, &ctx.own, capture);
            ctx.held_n = ctx.grown;
        } else {
            d.select(ctx, it.pending, rows);
            ctx.held_n = @min(it.depth, rows);
        }
    }

    // the Drafter contract
    pub const drafter_vtable: dr.Drafter.VTable = .{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn, .tree = treeFn, .chances = chancesFn };
    pub fn drafter(d: *Draft) dr.Drafter {
        return @import("cuda_prefill_trace.zig").wrapDrafter(d, .{ .kind = if (d.c.kind == .dspine) "DSpine" else "DFlash2", .ptr = d, .vtable = &drafter_vtable });
    }

    fn cast(p: *anyopaque) *Draft {
        return @ptrCast(@alignCast(p));
    }

    fn tapsFn(p: *anyopaque) []const u32 {
        const d = cast(p);
        return d.c.taps[0..d.c.n_taps];
    }

    fn factsFn(p: *anyopaque) dr.Facts {
        const d = cast(p);
        // TF_NO_TREES=1: chains only (for comparing)
        return .{ .fixed_block = d.c.kind == .dflash2, .depth = @intCast(d.c.block - 1), .step_ms = d.step_ms, .prior = &draft_prior.prior, .plain_guard = true, .batched = true, .draft_kv = .{ .bytes = d.c.ringBytes(), .dtype = .bf16 }, .stream_bytes = d.c.ringBytes() + d.target_taps + d.scratch_one, .trees = !(platform.environment.read(bool, "TF_NO_TREES", false) catch false), .window_costs = d.costs[0..d.n_costs], .lane_costs = d.costs[0..d.n_costs], .copy_match = factsCopyMatch(d), .tree_nodes = @intCast(if (d.c.block == 16) d.tree_nodes else 0) };
    }

    fn openFn(p: *anyopaque, s: *Stream) anyerror!void {
        const d = cast(p);
        if (d.streams.contains(s)) return error.StreamOpen;
        if (d.ring_of) |r| if (r.ring(r.ctx, s)) |ptr| { // the lane's run holds it: a context borrowing it
            const ctx = try d.gpa.create(Ctx);
            errdefer d.gpa.destroy(ctx);
            ctx.* = .{ .ring = .{ .d = d.e.d, .ptr = ptr, .len = d.c.ringBytes(), .borrowed = true } };
            return d.streams.put(d.gpa, s, ctx);
        };
        const ctx = d.pool.pop() orelse try d.create();
        errdefer d.pool.append(d.gpa, ctx) catch d.drop(ctx);
        ctx.* = .{ .ring = ctx.ring, .trace_snapshot = ctx.trace_snapshot };
        try d.streams.put(d.gpa, s, ctx);
    }

    fn absorbFn(p: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(p);
        const t0 = std.Io.Clock.awake.now(d.io);
        defer timing("absorb", d.io, t0);
        return absorbs.run(d, items); // each stream's, or with TF_Q35_DFLASH_ABSORB_BATCH one pass for the round
    }

    fn holdFn(p: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(p);
        const t0 = std.Io.Clock.awake.now(d.io);
        defer timing("hold", d.io, t0);
        if (items.len == 0) return;
        if (items.len > d.frame_streams) return error.BadDraftFrame;
        var contexts: [frame.max_streams]*Ctx = undefined;
        for (items, contexts[0..items.len]) |it, *ctx| {
            ctx.* = d.streams.get(it.stream) orelse return error.UnknownStream;
            if (d.head_seen == null) {
                if (d.head_recent > 0) seen.scanRecent(ctx.*, it.tokens, d.head_recent) else frame.scan(ctx.*, it.tokens);
            }
        }
        if (d.head_seen) |sn| {
            var toks: [frame.max_streams][]const u32 = undefined;
            for (items, toks[0..items.len]) |it, *t| t.* = it.tokens;
            seen.scanSeen(contexts[0..items.len], toks[0..items.len], sn);
        }
        // a hold lands whole or not at all: any failed frame clears every context's drafts
        errdefer frame.clearDrafts(contexts[0..items.len]);
        const split = d.c.kind == .dflash2 and frame.rowLimited(d.e.head); // only the ModelOpt head is row-limited
        var at: usize = 0;
        while (at < items.len) {
            const n = frame.frameLen(items.len, at, d.c.block, d.frame_streams, split);
            const held = items[at..][0..n];
            const frame_contexts = contexts[at..][0..n];
            if (d.trace) |t| if (d.c.kind == .dflash2) frame.traceStart(t, frame_contexts, d.c.block);
            try d.forward(held, frame_contexts);
            if (d.trace) |t| if (d.c.kind == .dflash2) frame.traceSave(d, t, held, frame_contexts);
            at += n;
        }
    }

    fn heldFn(p: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(p);
        for (streams, out) |s, o| {
            const ctx = d.streams.get(s) orelse return error.UnknownStream;
            if (o.len > ctx.held_n) return error.TooFewDrafts;
            @memcpy(o, ctx.held[0..o.len]);
        }
    }

    fn treeFn(p: *anyopaque, s: *Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const d = cast(p);
        const ctx = d.streams.get(s) orelse return error.UnknownStream;
        if (ctx.grown == 0) return null;
        const tokens = try gpa.dupe(u32, ctx.held[0..ctx.grown]);
        errdefer gpa.free(tokens);
        return .{ .count = @intCast(ctx.grown), .tokens = tokens, .parents = try gpa.dupe(i32, ctx.parents[0..ctx.grown]) };
    }

    /// A grown tree's nodes' chances: each its landing chance under its parent times its parent's.
    fn chancesFn(p: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = cast(p);
        const ctx = d.streams.get(s) orelse return error.UnknownStream;
        if (ctx.grown == 0 or out.len > ctx.grown) return false;
        const sampled = s.sampling != null;
        for (out, ctx.parents[0..out.len], ctx.own[0..out.len]) |*o, parent, own| o.* = d.landing.chance(sampled, own) * (if (parent >= 0) out[@intCast(parent)] else 1);
        return true;
    }

    fn releaseFn(p: *anyopaque, s: *Stream) void {
        const d = cast(p);
        if (d.streams.fetchRemove(s)) |kv| {
            if (kv.value.ring.borrowed) return d.drop(kv.value); // its lane's run goes back with the lane
            d.pool.append(d.gpa, kv.value) catch d.drop(kv.value);
        }
    }
};

pub const copy_match_beside_dspine = support.copy_match_beside_dspine;
pub const copyMatch = support.copyMatch;
pub const factsCopyMatch = support.factsCopyMatch;
pub const timing = support.timing;

test {
    _ = @import("cuda_draft_support.zig");
}

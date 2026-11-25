//! The Nemotron CUDA engine (engine.py): weights, kernels and one sequence's buffers; windows and commits.

const std = @import("std");
const platform = @import("sys");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const kern = @import("cuda_kernels.zig");
const weights = @import("cuda_weights.zig");
const state = @import("cuda_state.zig");
const Forward = @import("cuda_forward.zig").Forward;
const Seg = @import("cuda_forward.zig").Seg;
pub const Mask = @import("cuda_forward.zig").Mask;
const Dump = @import("cuda_dump.zig").Dump;
const Head = @import("cuda_mtp.zig").Head;
const head_fields = @import("cuda_mtp.zig").seq_fields;
const sampler = @import("cuda_sampler.zig");
const segs = @import("cuda_segments.zig");
const train_ops = @import("cuda_train_ops.zig");
const lesson_route = @import("living").lesson_route;
const heat = @import("heat");
const seq_graphs = @import("cuda_seq_graphs.zig");
const prompt_rows = @import("cuda_prompt_rows.zig");
const prompt_pass = @import("cuda_prompt.zig");
const marks = @import("cuda_marks.zig");
const latent = @import("cuda_latent.zig");
const identity = @import("core").checkpoint_identity;
pub const PromptRows = prompt_rows.PromptRows;

/// nemotron_h.cuda.CONTEXT: prompt plus reply tokens when --context is not given, as `tensorfold serve` sizes it.
pub const default_context = 16384;

pub const Options = struct {
    context: ?usize = null,
    mtp: bool = true,
    graphs: bool = true,
    sampling: ?sampler.Sampling = null, // the rule the graphs compile in; null or temperature 0 decodes greedily
    usage: ?*@import("cuda_usage.zig").Read = null,
    segments: usize = 1, // whole prompt chunks a call runs as staggered segments (1: one chunk at a time)
    carveout: ?*cuda.Carveout = null, // KV planes go to the display carveout first while it holds them
    slide: bool = false, // Sliding Weights asked for: refused for a checkpoint the learner cannot read
    vision: ?@import("cuda_vision.zig").Limits = null, // --vision: the checkpoint's image tower (an omni checkpoint's)
    precision: ?@import("config.zig").Precision = null, // --precision; null: the checkpoint's math where it is built
    place: ?latent.At = null, // the server's resolved launch; null: the tools' TF_NEMOTRON_* (latent.place)
};

const prompt_hooks = @import("cuda_prompt_hooks.zig");
pub const Cancel = prompt_hooks.Cancel;
pub const Keep = prompt_hooks.Keep;
pub const Taps = prompt_hooks.Taps;

/// The one tap Nemotron gives: past its last layer, the final norm's rows its head and MTP head read.
pub fn finalTap(c: Config) u32 {
    return @intCast(c.layers);
}

/// Serial rounds a host keeps queued ahead of the one it reads.
pub const lookahead = 4;

/// Streams a shared window holds at most (their rows together at most state.sharedRows; 8 without the wide switch).
pub const max_streams = @import("cuda_wide.zig").wide_streams;

// pinned words: the window's meta row, its ids, its sampled ids, a prompt chunk's ids, then a shared window's streams
const pin_meta = 0;
const pin_ids = 4;
pub const pin_sampled = pin_ids + state.max_rows;
const window_words = pin_sampled + state.max_rows; // a window's words, as a shared window's stream lays its own out
pub const pin_prompt = window_words;
const pin_shared = pin_prompt + @max(segs.MAX * state.prefill_rows, state.pass_rows);
/// Where a shared window's batched draw (a Rule a row, a position a row, its tokens) begins: past the switch's streams.
pub fn pinDraw(c: Config) usize {
    return pin_shared + @import("cuda_wide.zig").streams(c) * window_words;
}
const draw_rules_words = state.max_rows * 8;
const draw_meta_words = state.max_rows;
const draw_tokens_words = state.max_rows;
/// Graph ids of masked verify windows (launchGraph's ids: windows from 1, head levels from 1000).
const masked_ids = 4000;

/// One stream's part of a shared window: its sequence, the ids its first rows take from the host, and its rows.
pub const Shared = struct { seq: *state.Seq, ids: []const u32, rows: usize, mask: Mask = .{} };

pub const load_owner = @import("cuda_load_owner.zig");

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    stream: cuda.Stream,
    side: @import("cuda_forward.zig").Side = undefined, // the decode MoE's shared expert runs here
    k: kern.Kernels,
    w: weights.Weights,
    b: state.Buffers,
    c: Config,
    max_len: usize,
    nch: usize = 0, // attention chunk programs a row: a captured _chunk variant's NCH covering max_len (keyed then)
    pinned: cuda.HostBuffer,
    history: cuda.HostBuffer, // mapped: a serial round's kernel writes its token here, by position
    history_dev: u64 = 0,
    serial: ?cuda.graph.Exec = null,
    windows: [2][state.max_rows + 1]?cuda.graph.Exec = @splat(@splat(null)), // [greedy, sampled]: argmax or sample.cu
    stats: seq_graphs.Stats = .{},
    epoch: u32 = 0, // cuda_slide's recapture moves it on: other sequences capture their graphs again
    mask_bits: u64 = 0, // the grammar bits a masked window's graphs read (one place for every single-stream window)
    done: [lookahead]cuda.Event = undefined,
    copied: cuda.Event = undefined, // the last window's uploads have read the pinned words
    sampled_ready: cuda.Event = undefined,
    draw_at: [max_streams]u32 = @splat(0), // part k's first row in the last shared window's drawn-token slab
    pos: usize = 0,
    parity: usize = 0,
    prev_keep: usize = 0,
    rows: usize = 0,
    sampling: ?sampler.Sampling = null,
    own: state.Seq = undefined, // the engine's own buffers, which the graphs were captured on
    slots: u64 = 1 | (@as(u64, 1) << lesson_route.trainer_slot), // lesson latch slots in use: the own sequence's, the trainer's
    slot: u32 = 0, // the bound sequence's lesson latch slot
    decide: i64 = lesson_route.none, // the bound sequence's decision row
    trace: bool = false, // TF_SLIDE_TRACE: each reply's lesson scores logged (dev)
    bound: *state.Seq = undefined, // the sequence the calls act on
    head: ?*Head = null,
    load_seconds: f64 = 0,
    usage: ?*@import("cuda_usage.zig").Read = null,
    segments: usize = 1, // Options.segments
    seg: ?segs.Segments = null, // their streams and scratch, made at load (or when setSegments asks for more)
    carve: ?*cuda.Carveout = null, // Options.carveout; it outlives the engine
    heat_gate: heat.Gate = .{}, // off unless TF_HEAT_HIGH and TF_HEAT_LOW are set
    prompt_rows: ?PromptRows = null, // a prompt pass's rows for prompt_logprobs (serial chunks, from 0)
    taps: ?Taps = null, // a prompt pass's hidden rows for a recorder (serial chunks)
    draft_taps: [8]u32 = @splat(0), // the drafter's tapped layers (setTaps), each forward filling their ring
    n_draft_taps: usize = 0,
    tap_rows: usize = 0, // the drafter ring's rows (the draft config's window and a block more)
    tap_ring: u64 = 0, // the drafter's ring (it owns the bytes; stable before the graphs capture)
    armed: marks.Armed = .{}, // the marks inside the prompt chunk about to run (cuda_marks.zig)
    spares: marks.Spares = .{},
    snaps_configured: bool = false,
    snaps: marks.Slots = .{}, // the prompt cache's snapshot slots, made at load (cuda_reuse.slots)
    last_chunk: usize = 0, // where the last prompt pass's last chunk started (the prompt's last row: len - 1 - this)
    benchmark_group: ?[]const u8 = null,
    tp: ?cuda.tp_group.Group = null, // a latent MoE over ranks (TF_NEMOTRON_RANK of TF_NEMOTRON_WORLD)
    vision: ?*@import("cuda_vision.zig").Vision = null, // --vision: the tower and a prompt pass's image rows
    audio: ?*@import("cuda_audio.zig").Audio = null, // a Transcribe checkpoint's audio rows for the prompt pass
    snap_host: bool = false, // kept prompt states in pinned host memory (cuda_reuse.zig), set when the host opens the engine
    load_pending: ?*weights.PendingLoad = null,
    load_has_weights: bool = false,
    load_next: ?*Engine = null,

    /// Loads the checkpoint into the Python engine's layouts and sizes the caches; `triton_dir` null: our own glue.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, model_dir: []const u8, triton_dir: ?[]const u8, opts: Options) !*Engine {
        var keep_owner = false;
        const t0 = std.Io.Clock.awake.now(io);
        const e = try gpa.create(Engine);
        errdefer if (!keep_owner) gpa.destroy(e);
        e.* = .{ .gpa = gpa, .io = io, .ctx = ctx, .stream = undefined, .k = undefined, .w = undefined, .b = undefined, .c = undefined, .max_len = 0, .pinned = undefined, .history = undefined };
        e.trace = (@import("sys").environment.Process{}).get("TF_SLIDE_TRACE") != null;
        e.c = try Config.read(gpa, io, model_dir);
        if (opts.place) |at| try latent.placeAt(&e.c, at) else try latent.place(&e.c);
        var load_cache = @import("core").checkpoint.cache.Load.begin(io, e.c.world > 1);
        defer load_cache.deinit();
        if (e.c.rank > 0) return error.RankServesExperts; // ranks past 0 run cuda_worker.serve, not an engine
        e.c.ck = try @import("cuda_latent_ck.zig").wanted(ctx, e.c, opts.precision);
        if (e.c.world > 1 and opts.segments > 1) return error.SegmentsNeedOneRank; // one stream keeps the jobs in order
        if (opts.segments < 1 or opts.segments > segs.MAX) return error.BadSegments;
        e.segments = opts.segments;
        e.carve = opts.carveout;
        const slots = (opts.context orelse default_context) + state.max_rows;
        e.max_len = (slots + state.chunk_keys - 1) / state.chunk_keys * state.chunk_keys;
        e.stream = try cuda.Stream.init(ctx.d, true);
        errdefer if (!keep_owner) e.stream.deinit();
        e.side = .{ .s = try cuda.Stream.init(ctx.d, true), .fork = try cuda.Event.init(ctx.d, false), .join = try cuda.Event.init(ctx.d, false) };
        errdefer if (!keep_owner) {
            e.side.s.deinit();
            e.side.fork.deinit();
            e.side.join.deinit();
        };
        e.k = try kern.Kernels.load(gpa, io, ctx, triton_dir);
        const wide = @import("cuda_wide.zig");
        e.c.wide_rounds = wide.on() and wide.allowed(e.c, e.k.gb10, opts.slide); // before any buffer
        e.k.wide = e.c.wide_rounds;
        if (wide.on()) if (wide.refusal(e.c, e.k.gb10, opts.slide)) |why| std.log.warn("TF_NEMOTRON_WIDE_ROUNDS is set but rounds stay at 8 streams: {s}", .{why});
        errdefer if (!keep_owner) e.k.deinit();
        if (e.c.format == .modelopt) {
            if (opts.slide) return error.SlideNeedsMlx; // the learner reads MLX 4-bit projections
            try e.k.loadModelopt(ctx);
        }
        if (e.c.salm) try e.k.loadBf16Experts(ctx);
        if (e.c.latent > 0) try e.k.loadLatent();
        if (e.c.ck) try e.k.loadCk(ctx);
        // the ranks' lines first: a rank that never comes, refuses, fails or dies is named, not waited on
        if (e.c.world > 1) try cuda.tp_watch.start(io, e.c.rank, e.c.world); // the caller tells the others a failure
        if (e.c.world > 1) e.tp = try cuda.tp_group.Group.open(ctx.d, e.c.rank, e.c.world);
        errdefer if (!keep_owner) if (e.tp) |*g| g.close();
        if (e.tp) |*g| try latent.agree(gpa, io, e.c, g, ctx.d, e.stream, model_dir);
        e.benchmark_group = if (e.tp) |*g| try @import("core").benchmark_group.cuda(gpa, io, ctx, g, e.stream) else null;
        errdefer if (!keep_owner) if (e.benchmark_group) |b| gpa.free(b);
        // every byte this rank holds, hashed while the weights load; the ranks compare the digests at ready
        var content: ?*identity.Content = if (e.tp != null) try identity.Content.start(gpa, io, model_dir, e.c.held != null) else null;
        errdefer if (content) |x| x.abandon();
        // Bolt (LatentMoE, ggml blocks): no MTP head in the checkpoint; our own glue (captured sets are Lightning's)
        const mtp = opts.mtp and !e.c.bolt;
        if (e.c.bolt) {
            if (e.k.triton != null) return error.CapturedGlueIsLightnings;
            try e.k.loadGgml(ctx);
        }
        const chunks = e.max_len / state.chunk_keys;
        e.nch = if (e.k.triton) |*t| @intCast(t.smallestConst("_chunk", "NCH", @intCast(chunks)) orelse {
            std.log.err("no captured attention kernel covers {d} chunks of 512 keys; capture one for this context", .{chunks});
            return error.ContextUnsupported;
        }) else chunks;
        // ops() reads e.b, made below; the loader uploads and packs and runs no lane matmul
        const load_ops = e.loadOps();
        e.w = weights.load(gpa, io, load_ops, model_dir, e.c, mtp, &e.load_pending) catch |err| {
            if (e.load_pending != null) {
                keep_owner = true;
                e.carve = null;
                load_owner.keep(e);
            }
            return err;
        };
        e.load_has_weights = true;
        errdefer if (!keep_owner) e.w.deinit();
        if (opts.vision) |limits| {
            var problem: []const u8 = "";
            e.vision = (@import("cuda_vision.zig").Vision.init(gpa, io, ctx.d, model_dir, limits, &problem) catch |err| {
                if (err == error.LoadRetained) {
                    keep_owner = true;
                    e.carve = null;
                    load_owner.keep(e);
                }
                return err;
            }) orelse return error.VisionRefused;
        }
        errdefer if (!keep_owner) if (e.vision) |v| v.deinit();
        // a Transcribe checkpoint's audio encoder and its rows, loaded before the caches plan their memory
        if (e.c.salm) {
            const audio = @import("cuda_audio.zig");
            e.audio = try audio.Audio.load(gpa, io, ctx.d, model_dir, audio.limitFor(opts.context orelse default_context), e.c.hidden);
        }
        errdefer if (!keep_owner) if (e.audio) |a| a.deinit();
        e.b = try state.Buffers.init(ctx.d, e.c, e.max_len, e.nch, e.carve);
        errdefer if (!keep_owner) e.b.deinit();
        try e.b.initShared(e.ops(), e.c);
        if (e.segments > 1) e.seg = try segs.Segments.init(e, e.segments);
        errdefer if (!keep_owner) if (e.seg) |*s| s.deinit();
        e.own = state.Seq.view(&e.b);
        e.bound = &e.own;
        e.pinned = try cuda.HostBuffer.alloc(ctx.d, (pinDraw(e.c) + draw_rules_words + draw_meta_words + draw_tokens_words) * 4);
        errdefer if (!keep_owner) e.pinned.free();
        e.history = try cuda.HostBuffer.allocMapped(ctx.d, (@as(usize, e.max_len) + state.max_rows) * 4);
        errdefer if (!keep_owner) e.history.free();
        e.history_dev = try e.history.device();
        for (&e.done) |*ev| ev.* = try cuda.Event.init(ctx.d, false);
        e.copied = try cuda.Event.init(ctx.d, false);
        e.sampled_ready = try cuda.Event.init(ctx.d, false);
        try e.copied.record(e.stream);
        try e.setSampling(opts.sampling);
        if (content) |x| { // every rank loaded, with the same bytes, before the first job
            content = null;
            try load_cache.finishAfter(.{ io, try x.finish() }, cuda.tp_watch.ready);
        } else load_cache.finish();
        if (opts.graphs) try e.capture(mtp);
        e.heat_gate = heat.Gate.fromEnv() catch |err| {
            std.log.err("TF_HEAT_HIGH and TF_HEAT_LOW: both or neither, in degrees, with low at or under high", .{});
            return err;
        };
        e.load_seconds = seconds(io, t0);
        return e;
    }

    /// The serial round (window plus feed) and, for drafted rounds, a verify window of each row count, each one graph.
    fn capture(e: *Engine, windows: bool) !void {
        try e.reset();
        try e.stream.synchronize();
        e.serial = try e.record(.{ .window = .{ .rows = 1, .feed = true } });
        if (windows) try e.captureWindows();
    }

    /// The verify windows of the bound sequence's draw mode (greedy or sampled), each one graph.
    pub fn captureWindows(e: *Engine) !void {
        const set = &e.windows[@intFromBool(e.sampling != null)];
        for (1..state.windowRows(e.c) + 1) |r| set[r] = try e.record(.{ .window = .{ .rows = r, .feed = false } });
    }

    /// What a graph runs: a verify window (with the serial feed or the sampled download), or one MTP head level.
    pub const Body = union(enum) {
        window: struct { rows: usize, feed: bool, mask: Mask = .{} },
        head: struct { h: *Head, rows: usize, j: usize, vocab: @import("cuda_mtp.zig").Vocab },
    };

    pub const record = seq_graphs.record;

    /// Step `id`: the own sequence launches `own`; another launches its own capture of `body`, made the first time.
    pub fn launchGraph(e: *Engine, own: cuda.graph.Exec, id: u32, body: Body) !void {
        if (e.bound == &e.own) return own.launchOn(e.stream);
        return e.launchCaptured(id, body);
    }

    /// Step `id` from the bound sequence's own capture of `body`, made the first time (and again after a recapture).
    fn launchCaptured(e: *Engine, id: u32, body: Body) !void {
        if (e.bound.epoch != e.epoch) {
            seq_graphs.free(e.gpa, &e.bound.graphs);
            e.bound.epoch = e.epoch;
        }
        const gop = try e.bound.graphs.getOrPut(e.gpa, id);
        if (!gop.found_existing) gop.value_ptr.* = e.record(body) catch |err| {
            _ = e.bound.graphs.remove(id);
            return err;
        };
        e.stats.replays += 1;
        return gop.value_ptr.launchOn(e.stream);
    }

    pub fn deinit(e: *Engine) void {
        load_owner.closeEntry(e.ctx) catch {}; // this engine's context current first, whichever one the caller had
        if (e.tp != null) @import("cuda_worker.zig").end(e) catch {}; // the other ranks leave their job loops
        e.stream.synchronize() catch {};
        e.snaps.deinit();
        e.spares.deinit();
        if (e.serial) |*g| g.deinit();
        seq_graphs.free(e.gpa, &e.own.graphs); // masked windows'
        for (&e.windows) |*set| for (set) |*g| if (g.*) |*x| x.deinit();
        if (e.seg) |*s| s.deinit();
        for (&e.done) |*ev| ev.deinit();
        e.copied.deinit();
        e.sampled_ready.deinit();
        e.history.free();
        e.pinned.free();
        e.b.deinit();
        e.w.deinit();
        e.k.deinit();
        e.side.s.deinit();
        e.side.fork.deinit();
        e.side.join.deinit();
        if (e.tp) |*g| g.close();
        if (e.vision) |v| v.deinit();
        if (e.audio) |a| a.deinit();
        e.stream.deinit();
        if (e.benchmark_group) |b| e.gpa.free(b);
        e.gpa.destroy(e);
    }

    /// The bound sequence's sampling: its rule on the device, which the target and the head draw by (null: greedy).
    pub fn setSampling(e: *Engine, s: ?sampler.Sampling) !void {
        e.sampling = sampler.check(s);
        const x = e.sampling orelse return;
        const r = sampler.rule(x);
        try e.ops().upload(e.b.rule, std.mem.asBytes(&r));
    }

    /// A zeroed sequence for another stream (its own caches, state, head caches and settings).
    pub fn newSeq(e: *Engine) !*state.Seq {
        const s = try e.gpa.create(state.Seq);
        errdefer e.gpa.destroy(s);
        var head: [head_fields.len]usize = undefined;
        if (e.head) |h| head = h.seqSizes();
        s.* = try state.Seq.init(e.ctx.d, e.c, e.max_len, if (e.head != null) &head else &.{}, e.stream, e.carve);
        const free = @ctz(~e.slots);
        if (free >= lesson_route.max_slots) return error.TooManySequences;
        e.slots |= @as(u64, 1) << @intCast(free);
        s.slot = @intCast(free);
        return s;
    }

    /// The device bytes newSeq allocates.
    pub fn seqBytes(e: *const Engine) usize {
        var head: [head_fields.len]usize = undefined;
        if (e.head) |h| head = h.seqSizes();
        return state.Seq.bytes(e.c, e.max_len, if (e.head != null) &head else &.{});
    }

    pub fn freeSeq(e: *Engine, s: *state.Seq) void {
        if (e.bound == s) e.bind(&e.own);
        seq_graphs.free(e.gpa, &s.graphs);
        e.slots &= ~(@as(u64, 1) << @intCast(s.slot));
        s.deinit();
        e.gpa.destroy(s);
    }

    /// Act on sequence `s` from here on: its buffers replace the bound one's, which keeps where it stands.
    pub fn bind(e: *Engine, s: *state.Seq) void {
        const old = e.bound;
        old.* = .{ .arena = old.arena, .carved = old.carved, .ptr = old.ptr, .table = old.table, .pages = old.pages, .cap = old.cap, .head = old.head, .graphs = old.graphs, .epoch = old.epoch, .pos = e.pos, .parity = e.parity, .prev_keep = e.prev_keep, .rows = e.rows, .head_pos = if (e.head) |h| h.pos else 0, .sampling = e.sampling, .slot = old.slot, .decide = e.decide, .untaught = old.untaught };
        inline for (state.seq_fields, s.ptr) |name, p| @field(e.b, name) = p;
        e.b.table = s.table;
        e.pos = s.pos;
        e.parity = s.parity;
        e.prev_keep = s.prev_keep;
        e.rows = s.rows;
        e.sampling = s.sampling;
        e.slot = s.slot;
        e.decide = s.decide;
        if (e.head) |h| h.bindSeq(s);
        e.bound = s;
    }

    /// Rows the bound sequence's caches hold: the window, or a paged sequence's pages.
    pub fn cap(e: *const Engine) usize {
        return if (e.bound.cap > 0) e.bound.cap else e.max_len;
    }

    /// Bytes of one KV page: every attention layer's K and V rows of an attention chunk, and the head's.
    pub fn pageBytes(e: *const Engine) u64 {
        return (e.c.count(.attention) + @intFromBool(e.head != null)) * 2 * state.chunk_keys * state.kvRowBytes(e.c);
    }

    pub fn loadOps(e: *const Engine) kern.Ops {
        return .{ .k = &e.k, .s = e.stream };
    }

    pub fn ops(e: *const Engine) kern.Ops {
        return .{ .k = &e.k, .s = e.stream, .part = e.b.lane_part };
    }

    pub fn forward(e: *const Engine, dump: ?*Dump) Forward {
        var f = Forward.init(e.c, &e.w, &e.b, e.ops(), e.max_len, e.nch, e.sampling != null);
        f.page_elems = e.pageBytes() / 2;
        f.dump = dump;
        f.slot = e.slot;
        f.untaught = e.bound.untaught;
        f.tp = if (e.tp) |*g| g else null;
        f.vision = e.vision;
        f.audio = e.audio;
        f.draft_taps = e.draft_taps;
        f.n_draft_taps = e.n_draft_taps;
        f.tap_rows = e.tap_rows;
        f.tap_ring = e.tap_ring;
        if (dump == null and (e.c.latent > 0 or (e.c.experts <= 128 and e.c.slots() <= 8))) f.side = e.side; // tf_plan_routed's bounds; a latent MoE plans without it
        return f;
    }

    /// The layers a drafter taps, its ring and the ring's rows, told before the streams and
    /// graphs exist: each forward then fills the ring at the tapped layers' residuals. The ring's
    /// bytes are the drafter's own; one segment only (a staggered prompt's chunks share the ring).
    pub fn setTaps(e: *Engine, taps: []const u32, ring: u64, ring_rows: usize) !void {
        if (e.n_draft_taps != 0 or e.tap_ring != 0) return error.TapsSet;
        if (e.segments > 1) return error.TapsNeedOneSegment;
        if (taps.len == 0 or taps.len > e.draft_taps.len) return error.BadTap;
        for (taps) |t| {
            if (t >= e.c.layers) return error.BadTap;
            if (e.c.kinds[t] == .moe and e.w.blocks[t].moe.bolt == null) return error.BadTap; // Bolt's MoE adds its delta on the bf16 plane (forward: delta = .dense), so its residual taps fine; any other MoE reads fp32 slots
        }
        @memcpy(e.draft_taps[0..taps.len], taps);
        e.n_draft_taps = taps.len;
        e.tap_ring = ring;
        e.tap_rows = ring_rows;
        // The engine's graphs are captured at init, BEFORE any drafter exists: their recordings
        // hold no tap kernels, and every replayed verify would leave the ring's decode rows at
        // zero (the 0%-acceptance class). When the taps arm after that capture, re-record every
        // captured graph with the tap writes inside.
        if (e.serial != null or e.windows[0][1] != null) {
            if (e.serial) |*g| g.deinit();
            e.serial = null;
            for (&e.windows) |*set| for (set) |*g| {
                if (g.*) |*x| x.deinit();
                g.* = null;
            };
            try e.reset();
            try e.stream.synchronize();
            e.serial = try e.record(.{ .window = .{ .rows = 1, .feed = true } });
            try e.captureWindows();
        }
    }

    /// The drafter ring's bytes: ring_rows rows, n_taps slots a row, hidden bf16 a slot.
    pub fn tapBytes(e: *const Engine) usize {
        return if (e.n_draft_taps == 0) 0 else e.tap_rows * e.n_draft_taps * e.c.hidden * 2;
    }

    /// Engine.reset: zeroed caches and state, position 0.
    pub fn reset(e: *Engine) !void {
        try e.b.reset(e.ops());
        e.pos = 0;
        e.parity = 0;
        e.prev_keep = 0;
    }

    // the prompt pass, in cuda_prompt.zig
    pub const prefill = prompt_pass.prefill;
    pub const prefillWith = prompt_pass.prefillWith;
    pub const prefillFrom = prompt_pass.prefillFrom;
    pub const redrawFirst = prompt_pass.redrawFirst;
    pub const beforeChunk = prompt_pass.beforeChunk;
    pub const serialChunks = prompt_pass.serialChunks;
    pub const setSegments = prompt_pass.setSegments;
    pub const promptHost = prompt_pass.promptHost;
    pub const segmentSet = prompt_pass.segmentSet;

    pub const lessons = @import("cuda_lesson_trace.zig").lessons;
    pub const traceLessons = @import("cuda_lesson_trace.zig").traceLessons;

    pub fn trainOps(e: *const Engine) train_ops.Ops {
        return .{ .k = &e.k.train, .s = e.stream };
    }

    /// Engine.forward: a window of `rows` rows at pos, its first `ids.len` inputs from the host (drafts on the device).
    pub fn verify(e: *Engine, ids: []const u32, rows: usize, dump: ?*Dump) !void {
        return e.verifyMasked(ids, rows, dump, .{});
    }

    /// verify with a grammar's bits for each row: its logits masked before its draws, a graph each row count once made.
    pub fn verifyMasked(e: *Engine, ids: []const u32, rows: usize, dump: ?*Dump, mask: Mask) !void {
        if (rows < 1 or rows > state.windowRows(e.c) or ids.len > rows) return error.BadWindow;
        if (e.pos + rows > e.cap()) return error.ContextFull;
        try e.copied.synchronize();
        const host = e.pinned.slice(u32);
        host[pin_meta..][0..4].* = e.metaRow();
        @memcpy(host[pin_ids..][0..ids.len], ids);
        try e.ops().upload(e.b.ids, std.mem.sliceAsBytes(host[pin_ids..][0..ids.len]));
        try e.ops().upload(e.b.meta, std.mem.sliceAsBytes(host[pin_meta..][0..4]));
        try e.copied.record(e.stream);
        const m: usize = @intFromBool(e.sampling != null);
        if (dump == null and mask.bits == 0 and e.windows[m][rows] != null) {
            try e.launchGraph(e.windows[m][rows].?, @intCast(1 + m * (state.max_rows + 1) + rows), .{ .window = .{ .rows = rows, .feed = false } });
        } else if (dump == null and e.windows[m][rows] != null and e.maskGraphs(mask)) {
            try e.launchCaptured(@intCast(masked_ids + m * (state.max_rows + 1) + rows), .{ .window = .{ .rows = rows, .feed = false, .mask = mask } });
        } else {
            e.stats.eager += 1;
            const f = e.forward(dump);
            try f.windowSegs(&.{.{ .b = f.b, .row0 = 0, .rows = rows, .sampled = f.sampled, .mask = mask, .slot = f.slot, .untaught = f.untaught }});
            try e.ops().download(std.mem.sliceAsBytes(host[pin_sampled..][0..rows]), e.b.sampled);
        }
        try e.sampled_ready.record(e.stream);
        e.parity ^= 1;
        e.rows = rows;
    }

    /// Whether masked windows replay graphs: their bits stay where the first one read them (the host rewrites them).
    fn maskGraphs(e: *Engine, mask: Mask) bool {
        if (e.mask_bits == 0) e.mask_bits = mask.bits;
        return mask.bits == e.mask_bits;
    }

    /// Several streams' windows in one forward (eager): each stream's rows read its own caches, state and rule.
    pub fn verifyShared(e: *Engine, parts: []const Shared) !void {
        if (parts.len < 1 or parts.len > @import("cuda_wide.zig").streams(e.c)) return error.BadWindow;
        var total: usize = 0;
        for (parts) |p| {
            // a stream's rows stride at windowRows in its own buffers (ids, hidden, Mamba rows), however wide the round
            if (p.rows < 1 or p.rows > state.windowRows(e.c) or p.ids.len < 1 or p.ids.len > p.rows) return error.BadWindow;
            total += p.rows;
        }
        if (total > state.sharedRows(e.c)) return error.WindowTooWide;
        try e.copied.synchronize();
        const host = e.pinned.slice(u32)[pin_shared..][0 .. parts.len * window_words];
        var views: [max_streams]state.Buffers = undefined;
        var parts_f: [max_streams]Seg = undefined;
        var row0: usize = 0;
        for (parts, 0..) |p, k| {
            e.bind(p.seq);
            if (e.pos + p.rows > e.cap()) return error.ContextFull;
            const slot = host[k * window_words ..][0..window_words];
            slot[pin_meta..][0..4].* = e.metaRow();
            @memcpy(slot[pin_ids..][0..p.ids.len], p.ids);
            try e.ops().upload(e.b.ids, std.mem.sliceAsBytes(slot[pin_ids..][0..p.ids.len]));
            try e.ops().upload(e.b.meta, std.mem.sliceAsBytes(slot[pin_meta..][0..4]));
            views[k] = e.b; // the bound sequence's own fields beside the shared scratch
            parts_f[k] = .{ .b = &views[k], .row0 = row0, .rows = p.rows, .sampled = e.sampling != null, .mask = p.mask, .slot = p.seq.slot, .untaught = p.seq.untaught };
            row0 += p.rows;
        }
        var sd: [max_streams]@import("cuda_shared_draw.zig").SharedDraw = undefined;
        var draw_row: usize = 0;
        for (parts, 0..) |p, k| {
            sd[k] = .{ .sampling = p.seq.sampling, .pos = p.seq.pos, .rows = p.rows };
            e.draw_at[k] = @intCast(draw_row);
            draw_row += p.rows;
        }
        var batch = if (parts.len > 1) @import("cuda_shared_draw.zig").batch(sd[0..parts.len], e.pinned, e.b.draw_rules, e.b.draw_meta, e.b.draw_tokens, pinDraw(e.c), pinDraw(e.c) + draw_rules_words) else null;
        if (batch) |b| try @import("cuda_shared_draw.zig").upload(b, e.ops());
        try e.copied.record(e.stream);
        var f = e.forward(null);
        f.batch = if (batch) |*b| b else null;
        try f.windowSegs(parts_f[0..parts.len]);
        const slab = e.pinned.slice(u32)[pinDraw(e.c) + draw_rules_words + draw_meta_words ..][0..draw_row];
        if (batch != null) {
            try e.ops().download(std.mem.sliceAsBytes(slab), e.b.draw_tokens);
        } else for (parts, 0..) |p, k| {
            try e.ops().download(std.mem.sliceAsBytes(slab[e.draw_at[k]..][0..p.rows]), views[k].sampled);
        }
        try e.sampled_ready.record(e.stream);
        for (parts) |p| {
            e.bind(p.seq);
            e.parity ^= 1;
            e.rows = p.rows;
        }
    }

    /// Part k's drawn ids from the last shared window (row r: the token at its position + r + 1).
    pub fn sharedTokens(e: *Engine, k: usize, rows: usize) ![]const u32 {
        try e.sampled_ready.synchronize();
        return e.pinned.slice(u32)[pinDraw(e.c) + draw_rules_words + draw_meta_words + e.draw_at[k] ..][0..rows];
    }

    /// The window's meta row as the kernels read it: position, buffer parity, previous keep, a spare word.
    fn metaRow(e: *const Engine) [4]u32 {
        return .{ @intCast(e.pos), @intCast(e.parity), @intCast(e.prev_keep), 0 };
    }

    /// Engine.tokens: the last window's sampled ids (row r: the token at position pos + r + 1).
    pub fn tokens(e: *Engine) ![]const u32 {
        try e.sampled_ready.synchronize();
        return e.pinned.slice(u32)[pin_sampled..][0..e.rows];
    }

    /// Engine.commit: keep the first `keep` rows of the last window.
    pub fn commit(e: *Engine, keep: usize) !void {
        if (keep < 1 or keep > e.rows) return error.BadKeep;
        e.pos += keep;
        e.prev_keep = keep;
    }

    /// The first serial window's inputs for the device-fed rounds: meta row and token.
    pub fn upload(e: *Engine, token: u32) !void {
        try e.copied.synchronize();
        const host = e.pinned.slice(u32);
        host[pin_meta..][0..4].* = e.metaRow();
        host[pin_ids] = token;
        try e.ops().upload(e.b.meta, std.mem.sliceAsBytes(host[pin_meta..][0..4]));
        try e.ops().upload(e.b.ids, std.mem.sliceAsBytes(host[pin_ids..][0..1]));
        try e.copied.record(e.stream);
    }

    /// The token a serial round wrote for `position` (visible once that round's event has completed).
    pub fn written(e: *const Engine, position: usize) u32 {
        const p: *volatile u32 = &e.history.slice(u32)[position];
        return p.*;
    }

    /// One serial window of `token` at the current position; returns its sampled token and commits it.
    pub fn step(e: *Engine, token: u32, dump: ?*Dump) !u32 {
        try e.verify(&.{token}, 1, dump);
        const tok = (try e.tokens())[0];
        try e.commit(1);
        return tok;
    }
};

pub fn seconds(io: std.Io, since: std.Io.Timestamp) f64 {
    const now = std.Io.Clock.awake.now(io);
    return @as(f64, @floatFromInt(now.toNanoseconds() - since.toNanoseconds())) / 1e9;
}

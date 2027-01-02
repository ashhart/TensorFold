//! Flash Next on one HIP device: the kernels, a stream, the rank's weights, the host n-gram tables and the scratch.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const serve = @import("hip_serve");
const config = @import("../config.zig");
const model = @import("model.zig");
const loader = @import("load.zig");
const tables = @import("tables.zig");
const tables_bf16 = @import("tables_bf16.zig");
const ple_pipe = @import("ple_pipe.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const head_mod = @import("head.zig");
const mixers = @import("mixers.zig");
const index = @import("../index.zig");
const gdn = @import("gdn_replay.zig");
const anchor = @import("anchor.zig");
pub const KeepItem = anchor.KeepItem;

pub const Options = struct {
    device: c_int = 0,
    rank: usize = 0,
    world: usize = 1,
    group: ?hip.collective.Group = null,
    /// The startup steps the ranks take together over the group's link (null: the engine's own).
    startup: ?*hip.Startup = null,
    policy: hip.Policy = .{},
    /// Positions a stream holds at most (its prompt, reply and a window's rows).
    capacity: usize = 4096,
    /// Prompt rows a forward takes at most: a multiple of 64, so a prompt's bits do not depend on where it is cut.
    chunk: usize = 512,
    /// A smaller chunk to take when `chunk`'s scratch would admit fewer of the `want` streams (null: keep `chunk`).
    fallback: ?usize = null,
    /// The streams the server asks for.
    want: usize = 1,
    /// Load an unsharded `lm_head` on rank 0 so a DFlash2 drafter can score the full vocabulary under TP.
    full_draft_head: bool = false,
};

/// The fallback rule every HIP family shares: whether the smaller chunk admits more of the streams asked for.
pub const narrows = hip.policy.narrows;

/// Bytes of the pinned staging a forward's uploads and n-gram rows go through.
const staging_bytes = 64 << 20;

pub const Key = @import("graph_key.zig").Key;

/// What a round's launches leave: the forward's rows, the logits, arena mark, and whether head_screen argmaxed.
pub const Done = struct { out: forward.Out, logits: hip.ops.Tensor, used: usize, screen_argmaxed: bool = false };

/// A round's replay: graphs cut at its collectives, which run between them (RCCL calls record slowly in a graph).
pub const Graphs = hip.graph_cache.CacheOf(Key, Done, hip.graph_split.Split);

/// What a round does with its shape's graph (rank 0's choice, which every rank makes too).
pub const Pick = enum(u32) { eager, replay, capture };

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    driver: hip.Runtime,
    ctx: hip.Context,
    lib: hip.Launcher,
    stream: hip.Stream,
    o: Options,
    cfg: config.Config,
    ck: core.checkpoint.Checkpoint,
    /// The n-gram tables' row views and other loader leftovers that live as long as the engine.
    keep: std.heap.ArenaAllocator,
    weights: loader.Weights,
    tables: tables.Tables,
    ple_pipe: ?*ple_pipe.Pipe = null,
    host: forward.Host,
    /// Where the last forward's staged span starts (its end is `host.used`): the next prompt stages past it.
    stage_from: usize = 0,
    qk: [2]hip.DeviceBuffer,
    arena: hip.Arena,
    drawer: serve.draw.Drawer,
    comm: ?hip.collective.Comm = null,
    act: model.Kind,
    eos: i64,
    /// Rounds replay their shape's graph unless the policy says `graphs=off`.
    graphed: bool,
    tail: ?@import("tail.zig").Tail = null,
    graphs: Graphs,
    chosen: ?*Graphs.Entry = null,
    /// Streams' caches at the full capacity, kept between streams so their graphs stay valid.
    pool: cache.Pool,
    /// Every rank's vote on a captured round, in buffers made with the engine (a group only).
    votes: ?hip.Votes,
    /// A rank could not take a round: every rank stops before another collective.
    stopped: bool,
    /// The chunk the options asked for when the engine took their fallback (null: it took what they asked).
    narrowed: ?usize = null,
    anchor: ?*anchor.State = null,
    idx_work: hip.DeviceBuffer,
    gdn: ?*gdn.Slots = null,

    /// `load`, this rank's failure heard by the other ranks at the step they wait at.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !*Engine {
        var own: hip.Startup = .{ .link = if (o.world > 1) (o.group orelse return error.NoGroup).link() else null };
        var with = o;
        with.startup = o.startup orelse &own;
        return load(gpa, io, dir, with) catch |err| {
            with.startup.?.failed(err);
            return err;
        };
    }

    /// Rank `o.rank`'s share of `dir` on `o.device` and scratch for `o.chunk` rows; the caller refuses a failure.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !*Engine {
        var own: hip.Startup = .{ .link = if (o.world > 1) (o.group orelse return error.NoGroup).link() else null };
        const steps = o.startup orelse &own;
        const tail_on = try @import("sys").environment.read(bool, "TF_FLASHNEXT_HIP_TAIL_GRAPH", false);
        const async_ple_on = try @import("sys").environment.read(bool, "TF_HIP_ASYNC_PLE", false);
        const e = try gpa.create(Engine);
        e.stage_from = 0;
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        e.io = io;
        e.o = o;
        e.tail = null;
        e.anchor = null;
        e.gdn = null;
        e.stopped = false;
        e.driver = try hip.Runtime.open();
        errdefer e.driver.close();
        e.ctx = try hip.Context.init(&e.driver, o.device);
        errdefer e.ctx.deinit();
        const caps = try hip.Device.kernelCaps(&e.driver, o.device);
        e.lib = try hip.Launcher.load(&e.driver, o.policy.choices(), hip.kernels.images);
        errdefer e.lib.unload();
        e.act = if (caps.act == .f16) .f16 else .bf16;
        e.stream = try hip.Stream.init(&e.driver);
        errdefer e.stream.deinit();
        if (o.policy.kv == .host) try @import("kv_host.zig").admit(&e.driver, &e.lib, e.stream);
        e.comm = null;
        // RCCL's init waits for every rank: none enters it unless every rank got this far
        _ = try steps.done(.{ 0, 0 }, .first);
        if (o.world > 1) e.comm = try (o.group orelse return error.NoGroup).open();
        errdefer if (e.comm) |c| c.close();
        _ = try steps.done(.{ 0, 0 }, .first);
        e.cfg = try config.Config.readHip(gpa, io, dir);
        errdefer e.cfg.deinit();
        e.ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
        errdefer e.ck.close();
        e.keep = .init(gpa);
        errdefer e.keep.deinit();
        const rank: ?core.quant.Rank = if (o.world > 1) .{ .rank = o.rank, .world = o.world } else null;
        // the index drives MTP presence/root and the n-gram table spelling and layout
        const map = try weightMapOf(e.keep.allocator(), io, dir);
        const exl3 = e.cfg.quant_format == .exl3;
        const tfq6 = if (exl3) null else try @import("tfq6_pack.zig").openCheck(io, dir, o.world, e.act, e.cfg.mtp.layers, e.cfg.quant_format, map);
        if (exl3) try e.ck.add(dir, tables_bf16.file);
        e.weights = if (exl3) try @import("exl3_load.zig").load(gpa, &e.driver, &e.ck, &e.cfg, rank, e.act, index.optionalMtpRoot(map, e.cfg.mtp.layers, .exl3), o.full_draft_head) else try loader.loadWith(gpa, &e.driver, &e.ck, &e.cfg, rank, e.act, tfq6.?.mtp_root, if (tfq6.?.has_tfq6) .{ .io = io, .dir = dir } else null, o.full_draft_head);
        errdefer e.weights.deinit();
        e.weights.model.tp = e.comm;
        e.tables = if (exl3)
            try tables_bf16.init(e.keep.allocator(), &e.ck, io, &e.cfg, e.weights.model.ple.layer, @import("tensors.zig").transformers)
        else
            try tables.Tables.init(e.keep.allocator(), &e.ck, io, &e.cfg, e.weights.model.ple.layer, index.ngramSpelling(map), try index.ngramLayout(map, &e.cfg), e.act, tfq6.?.has_tfq6);
        // 1: the gather's threads must be gone before anything they read is freed (deinit runs last to first)
        errdefer e.tables.deinit(e.keep.allocator());
        const c = mixers.qkConstants(e.cfg.key_dim);
        var w: [2]hip.DeviceBuffer = undefined;
        for (&w, [_]f32{ c.q, c.k }) |*b, v| {
            const vals = try gpa.alloc(f32, e.cfg.key_dim);
            defer gpa.free(vals);
            @memset(vals, v);
            b.* = try hip.DeviceBuffer.fromHost(&e.driver, std.mem.sliceAsBytes(vals));
        }
        e.qk = w;
        errdefer for (&e.qk) |*b| b.free();
        e.weights.model.qk = .{ .q = e.qk[0].base(), .k = e.qk[1].base(), .eps = c.eps };
        e.ple_pipe = if (async_ple_on and e.weights.model.ple.layer > 0) try ple_pipe.Pipe.init(gpa, io, &e.driver, &e.tables, e.o.chunk) else null;
        errdefer if (e.ple_pipe) |pp| pp.deinit();
        e.host = .{ .gpa = gpa, .d = &e.driver, .staging = try hip.HostBuffer.alloc(&e.driver, try forward.hostStagingBytes(&e.weights.model, &e.tables, @max(e.o.chunk, forward.max_segs * cache.max_window), staging_bytes)), .tables = &e.tables, .ple_pipe = e.ple_pipe };
        errdefer e.host.staging.free();
        e.eos = e.tables.hasher.ref.eos;
        e.narrowed = null;
        e.pool = .{}; // before the scratch's dry run makes caches (unpaged: no pages yet)
        const live = try e.tables.spans(e.keep.allocator());
        e.ck.releaseExcept(live);
        if (o.policy.head_screen and o.policy.kernels != .reference) e.weights.model.head_screen = try @import("head_screen.zig").build(gpa, &e.driver, &e.lib, e.stream, e.weights.model.head, &e.weights.buffers);
        e.arena = try hip.Arena.init(&e.driver, try e.fittedScratch());
        errdefer e.arena.deinit();
        if (exl3) if (e.weights.model.mtp) |*h| {
            h.draft = try @import("draft_head.zig").build(gpa, &e.driver, e.ops(&e.arena), e.stream, h.draft, e.act, &e.weights.buffers);
        };
        e.drawer = try serve.draw.Drawer.init(
            gpa,
            &e.driver,
            if (e.act == .f16) .f16 else .bf16,
            e.cfg.vocab,
            cache.max_window * forward.max_segs,
        );
        errdefer e.drawer.deinit();
        e.votes = if (o.world > 1) try hip.Votes.init(&e.driver, o.world) else null;
        errdefer if (e.votes) |*v| v.deinit();
        e.graphed = o.policy.graphs != .off;
        e.graphs = Graphs.init(gpa);
        if (@import("tail.zig").Tail.enabled(tail_on, e.graphed, o.world, o.want, o.policy.failsCapture(o.rank))) e.tail = try @import("tail.zig").Tail.init(gpa, &e.driver);
        errdefer if (e.tail) |*t| t.deinit();
        e.chosen = null;
        e.idx_work = try anchor.initIdxWork(&e.driver, &e.weights.model);
        errdefer e.idx_work.free();
        var kbuf: [config.max_layers]bool = undefined;
        const rb = try anchor.initRollback(gpa, &e.driver, &e.weights.model, try e.kinds(&kbuf), e.act.size(), @max(o.want, 1));
        e.anchor = rb.anchor;
        e.gdn = rb.gdn;
        errdefer anchor.deinitRollback(gpa, &e.weights.model, &e.anchor, &e.gdn);
        _ = try steps.done(.{ 0, 0 }, .first);
        return e;
    }

    pub fn deinit(e: *Engine) void {
        e.stream.synchronize() catch {};
        if (e.graphs.captured > 0 and e.o.rank == 0) std.log.info(
            "graphs: {d} captured ({d:.0} ms each), {d} of {d} rounds replayed",
            .{
                e.graphs.captured,
                @as(f64, @floatFromInt(e.graphs.capture_ns)) / @as(f64, @floatFromInt(e.graphs.captured)) / 1e6,
                e.graphs.replayed,
                e.graphs.rounds,
            },
        );
        e.graphs.deinit();
        if (e.tail) |*t| t.deinit();
        anchor.deinitRollback(e.gpa, &e.weights.model, &e.anchor, &e.gdn);
        e.idx_work.free();
        e.pool.deinit(e.gpa);
        if (e.votes) |*v| v.deinit();
        e.drawer.deinit();
        e.arena.deinit();
        if (e.ple_pipe) |pp| pp.deinit();
        e.host.staging.free();
        e.tables.deinit(e.keep.allocator());
        for (&e.qk) |*b| b.free();
        e.weights.deinit();
        e.keep.deinit();
        e.ck.close();
        e.cfg.deinit();
        if (e.comm) |c| c.close();
        e.stream.deinit();
        e.lib.unload();
        e.ctx.deinit();
        e.driver.close();
        e.gpa.destroy(e);
    }

    pub fn model_(e: *const Engine) *const model.Model {
        return &e.weights.model;
    }

    pub fn ops(e: *Engine, arena: *hip.Arena) hip.ops.Ops {
        return .{ .l = &e.lib, .bf16 = e.act == .bf16, .stream = e.stream.handle, .arena = arena };
    }

    /// The layer kinds as the caches lay them out: true for a DeltaNet layer.
    pub fn kinds(e: *const Engine, out: []bool) ![]const bool {
        for (out[0..e.cfg.layers], 0..) |*k, i| k.* = (try e.cfg.kind(i)) == .linear_attention;
        return out[0..e.cfg.layers];
    }

    /// A stream's caches for `cap` positions.
    pub fn caches(e: *Engine, cap: usize) !cache.Caches {
        var buf: [config.max_layers]bool = undefined;
        const m = &e.weights.model;
        const tap = m.taps.ringBytes(m.dims.hidden);
        if (e.o.policy.kv == .host) return cache.Caches.initHost(e.gpa, &e.driver, &e.lib, e.stream, m.dims, try e.kinds(&buf), cap, e.act, e.eos, tap);
        return cache.Caches.initWith(e.gpa, &e.driver, m.dims, try e.kinds(&buf), cap, e.act, e.eos, tap, e.pool.pages);
    }

    /// Device bytes a stream takes at `cap` positions: its caches, window snapshots, the head's caches and its rows.
    pub fn streamBytes(e: *const Engine, cap: usize) usize {
        var buf: [config.max_layers]bool = undefined;
        const ks = e.kinds(&buf) catch return std.math.maxInt(usize);
        const m = &e.weights.model;
        const l = cache.Layout.of(m.dims, ks, cap, e.act);
        const extra = if (m.taps.n > 0) cache.Caches.tapBytes(m.taps.ringBytes(m.dims.hidden)) else if (m.mtp) |h| @import("kv_host.zig").headBytes(e.o.policy.kv, cache.Layout.of(h.dims, &.{false}, cap, e.act)) else 0;
        return @import("kv_pages.zig").slotBytes(e, l) + l.windowBytes() + l.cinBytes() + extra + cache.max_window * m.dims.wide() * e.act.size();
    }

    /// The scratch for `o.chunk` rows, or the fallback's when the larger chunk admits fewer of the streams asked for.
    fn fittedScratch(e: *Engine) !usize {
        const larger = try e.scratchBytes();
        e.o.policy.kv_pages = try @import("kv_pages.zig").resolve(e, larger); // before any stream's bytes are counted
        const small = e.o.fallback orelse return larger;
        if (small >= e.o.chunk) return larger;
        const pool = try hip.admission.budget(e.gpa, e.io, e.ctx);
        const room = pool.room(hip.usage(false).device);
        var kbuf: [config.max_layers]bool = undefined;
        const slots: u64 = anchor.rollbackBytes(e.weights.model.dims, try e.kinds(&kbuf), @max(e.o.want, 1));
        const asked = e.o.chunk;
        e.o.chunk = small;
        const smaller = try e.scratchBytes();
        if (!narrows(room, slots, larger, smaller, e.streamBytes(e.o.capacity), e.o.want)) {
            e.o.chunk = asked;
            return larger;
        }
        e.narrowed = asked;
        return smaller;
    }

    /// The largest forward's scratch: a dry run at the capacity's end, where the indexer's scores are longest.
    fn scratchBytes(e: *Engine) !usize {
        return e.scratchAt(e.o.capacity -| @max(e.o.chunk, forward.max_segs * cache.max_window));
    }

    /// A prompt forward at `pos` over a round's most rows (chunk or verify round), the MTP head and the round's logits.
    fn scratchAt(e: *Engine, pos: usize) !usize {
        const verify_rows = forward.max_segs * cache.max_window;
        const rows = @max(e.o.chunk, verify_rows);
        var counting = hip.Arena.counting();
        var o = e.ops(&counting);
        o.stream = hip.counting;
        const tokens = try e.gpa.alloc(u32, rows);
        defer e.gpa.free(tokens);
        @memset(tokens, 0);
        const before = e.host.used;
        defer e.host.used = before;
        const out = out: {
            // freed before the head's caches, so the dry run never holds both on the device
            var c = try e.caches(@max(e.o.capacity, rows) + cache.max_window);
            defer c.deinit(e.gpa);
            const segs = [_]forward.Seg{.{ .c = &c, .tokens = tokens, .pos = pos }};
            break :out try forward.run(o, &e.weights.model, &e.host, &segs, false, try forward.stage(&e.weights.model, &e.host, &segs, false));
        };
        if (e.weights.model.mtp) |*h| {
            var hc = try head_mod.cachesWith(e.gpa, &e.driver, &e.lib, e.stream, h, @max(e.o.capacity, rows) + cache.max_window, e.act, e.eos, e.o.policy.kv == .host);
            defer hc.deinit(e.gpa);
            var ones = try hip.DeviceBuffer.alloc(&e.driver, rows * e.cfg.hc_count * e.act.size());
            defer ones.free();
            const hsegs = [_]forward.Seg{.{ .c = &hc, .tokens = tokens, .pos = pos }};
            _ = try head_mod.run(o, true, &e.weights.model, &e.host, &hsegs, out.streams, ones);
        }
        _ = try e.logits(o, out.mixed, verify_rows);
        try @import("head_screen.zig").reserveArena(o, &e.weights.model, verify_rows);
        return counting.peak + (16 << 20);
    }

    /// The output head over `rows` final rows: whole logits rows (act dtype), joined across ranks in rank order.
    pub fn logits(e: *Engine, o: hip.ops.Ops, mixed: hip.ops.Tensor, rows: usize) !hip.ops.Tensor {
        const m = &e.weights.model;
        const y = try o.project(mixed, m.head, rows, false);
        const c = m.tp orelse return y;
        const width = m.head.n;
        const size = y.kind.size();
        const parts = try o.arena.take(c.world * rows * width * size);
        try hip.reduce.gather(o, c, y, parts, rows * width);
        const out = try o.arena.take(c.world * rows * width * size);
        if (o.stream == hip.counting) return .{ .ptr = out, .kind = y.kind };
        for (0..rows) |row| for (0..c.world) |r| {
            const to = out + (row * c.world + r) * width * size;
            const from = parts + (r * rows + row) * width * size;
            try hip.runtime.check(e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(to), @ptrFromInt(from), width * size, o.stream));
        };
        return .{ .ptr = out, .kind = y.kind };
    }

    pub fn keepWindows(e: *Engine, items: []const KeepItem) !void {
        if (e.anchor) |st| return st.keepWindows(items, e.cfg.index_ratio);
        for (items) |it| try e.keepWindow(it.caches, it.tokens, it.kept);
    }

    pub fn keepWindow(e: *Engine, c: *cache.Caches, tokens: []const u32, kept: usize) !void {
        if (e.anchor) |st| return st.keepWindows(&.{.{ .caches = c, .tokens = tokens, .kept = kept }}, e.cfg.index_ratio);
        if (kept == 0 or kept > tokens.len) return error.BadKeep;
        try @import("tail.zig").keep(e, c, kept, tokens.len);
        c.history = @import("ngram.zig").after(c.history, tokens[0..kept]);
        c.len += kept;
        c.pooled = @min(c.pooled, c.len / e.cfg.index_ratio);
    }

    pub fn flushPending(e: *Engine, c: *cache.Caches) !void {
        const st = e.anchor orelse return;
        if (!st.hasPending(c.id)) return;
        try e.stream.synchronize();
        try st.flushSlot(e.ops(&e.arena), c);
    }

    /// The original keep's device work, separate from host history updates so capture fallback cannot double them.
    pub fn keepDevice(e: *Engine, c: *cache.Caches, kept: usize, window_rows: usize) !void {
        const l = c.layout;
        const s = e.stream.handle;
        const plan = if (e.weights.model.gdn) |p| p.planFor(c.id) else null;
        // a plan leaves the state where its window began, so a keep always runs; a one-row window wrote it back
        if (plan) |p| {
            try p.keep(e.ops(&e.arena), kept);
        } else if (kept < window_rows) {
            for (c.linear, 0..) |linear, i| {
                if (!linear) continue;
                const from = c.snapshot(i, kept - 1);
                const to = c.linearAt(i);
                try hip.runtime.check(e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(to.conv), @ptrFromInt(from.conv), l.conv_bytes, s));
                try hip.runtime.check(e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(to.state), @ptrFromInt(from.state), l.state_bytes, s));
            }
        }
        const row = l.tail_bytes / l.tail_rows;
        try hip.runtime.check(e.driver.api.hipMemcpyDtoDAsync(@ptrFromInt(c.tail()), @ptrFromInt(c.cin.base() + kept * row), l.tail_bytes, s));
    }

    /// A prompt's `tokens` from `c.len` into `c`, kept: the final rows of the last of them.
    pub fn prompt(e: *Engine, c: *cache.Caches, tokens: []const u32) !forward.Out {
        return e.promptMarked(c, tokens, &.{});
    }

    /// `prompt`, the state before each of `marks`' rows written aside (forward.Mark, rows ascending).
    pub fn promptMarked(e: *Engine, c: *cache.Caches, tokens: []const u32, marks: []const forward.Mark) !forward.Out {
        if (e.tail) |*t| t.host_done = false;
        if (e.stopped) return error.GroupStopped;
        try e.flushPending(c);
        // the next chunk staged while the last forward runs, in staging that forward's uploads no longer read
        const segs = [_]forward.Seg{.{ .c = c, .tokens = tokens, .pos = c.len, .marks = marks }};
        // the MTP head uploads its prompt rows after the forward: an upper stage that cannot hold them falls back
        e.host.head_rows = if (e.weights.model.mtp != null and e.weights.model.taps.n == 0) tokens.len else 0;
        defer e.host.head_rows = 0;
        const len = e.host.staging.bytes.len;
        const half = len / 2;
        var held: forward.Held = .{ .host = &e.host };
        errdefer held.drop(); // a stage's deferred ids are this call's until the forward takes them
        // with the GPU idle no forward hides the gather: it waits for the layers before the n-gram layer instead
        const idle = try e.stream.done();
        const later = idle or e.host.asyncPleEligible(&e.weights.model, &segs, false);
        if (e.host.used <= half) {
            e.host.used = half; // the last forward's span is in [stage_from, used): below half
            e.host.limit = len;
            held.stage = forward.stageWith(&e.weights.model, &e.host, &segs, false, later) catch |err| if (err == error.StagingTooSmall) null else return err;
        } else if (e.stage_from >= half) {
            e.host.used = 0;
            e.host.limit = e.stage_from;
            held.stage = forward.stageWith(&e.weights.model, &e.host, &segs, false, later) catch |err| if (err == error.StagingTooSmall) null else return err;
        }
        if (held.stage) |st| if (st.async_ple) try e.ple_pipe.?.prefetch(c.id, c.len, c.history, tokens);
        try e.stream.synchronize();
        e.host.limit = len;
        e.arena.reset();
        if (held.stage == null) {
            e.host.used = 0;
            held.stage = try forward.stageWith(&e.weights.model, &e.host, &segs, false, true);
        }
        try c.prepareWrite(c.len, tokens.len);
        e.stage_from = held.stage.?.from;
        const out = try forward.run(e.ops(&e.arena), &e.weights.model, &e.host, &segs, false, held.take());
        c.len += tokens.len;
        return out;
    }

    /// The graph choice for a round of windows `segs`, from its shape's history; every rank makes it in the same order.
    pub fn choose(e: *Engine, segs: []const forward.Seg) !Pick {
        e.chosen = null;
        if (!e.graphed) return .eager;
        const hs_on = e.weights.model.head_screen != null;
        const hs_greedy = hs_on and e.drawer.greedy_round and !e.drawer.full_round;
        if (hs_on and !hs_greedy and e.weights.model.tp == null) return .eager;
        var key = try keyOf(e, segs);
        key.greedy_screen = hs_greedy;
        const before = e.graphs.entries.items.len;
        const entry = try e.graphs.find(key);
        e.chosen = entry;
        // a shape is recorded the second time it is met: a stream's first rounds of each width run eagerly
        if (e.graphs.entries.items.len > before) return .eager;
        return switch (entry.state) {
            .ready => .replay,
            .seen => .capture,
            .failed => .eager,
        };
    }

    /// A round of windows and its logits as `pick` says (rank 0's, after every rank's `choose`).
    pub fn round(e: *Engine, segs: []const forward.Seg, pick: Pick) !Done {
        if (e.stopped) return error.GroupStopped;
        const is_tree = @import("tree.zig").anyTree(segs);
        defer if (!is_tree) for (segs) |g| {
            g.c.pooled = (g.pos + g.tokens.len) / e.cfg.index_ratio;
        };
        try @import("tail.zig").beforeRound(e);
        if (!is_tree) if (e.anchor) |st| if (segs.len > anchor.eager_slot_cap and gdn.allSingle(segs) and st.anyPending(segs)) {
            for (segs) |g| try e.flushPending(g.c);
        };
        for (segs) |g| try g.c.prepareWrite(g.pos, g.tokens.len);
        e.host.used = 0;
        e.host.limit = e.host.staging.bytes.len;
        e.stage_from = 0;
        e.arena.reset();
        const staged = try forward.stage(&e.weights.model, &e.host, segs, true);
        if (is_tree) {
            for (segs) |g| try e.flushPending(g.c);
            if (e.anchor) |st| st.active = false;
        } else if (e.anchor) |st| try st.prepareRound(segs) else if (e.weights.model.gdn) |s| for (segs) |g| {
            const p = s.planFor(g.c.id) orelse return error.CachesNotPlanned;
            try p.fill(g.c, g.tokens.len);
        };
        const began = nowNs(e.io);
        defer e.graphs.submit_ns += @intCast(nowNs(e.io) - began);
        e.graphs.rounds += 1;
        const ctx: Body = .{ .e = e, .segs = segs, .staged = staged };
        const entry = e.chosen orelse return body(ctx);
        e.chosen = null;
        switch (pick) {
            .eager => return body(ctx),
            .replay => {
                if (entry.state != .ready) return error.GraphsDisagree;
                e.arena.used = entry.out.used;
                e.drawer.screen_argmaxed = entry.out.screen_argmaxed;
                try entry.exec.?.launchOn(e.stream);
                e.graphs.replayed += 1;
                return entry.out;
            },
            .capture => {
                const at = e.arena.mark();
                const decline = e.o.policy.failsCapture(e.o.rank);
                const got = hip.vote.record(Done, e.gpa, e.stream, &e.weights.model.tp, decline, ctx, body);
                e.graphs.capture_ns += @intCast(nowNs(e.io) - began);
                if (got.split) |split| e.graphs.hold(entry, split, got.out);
                const all = if (e.votes) |*v| try v.agree(e.comm.?, got.vote, e.stream) else got.vote;
                if (all == .kept) {
                    e.drawer.screen_argmaxed = entry.out.screen_argmaxed;
                    try entry.exec.?.launchOn(e.stream);
                    return entry.out;
                }
                e.graphs.revoke(entry);
                e.arena.release(at);
                if (all == .declined) return body(ctx);
                if (e.o.world == 1) return error.OutOfDeviceMemory;
                // no rank runs another collective once one could not take a round
                e.stopped = true;
                return error.GroupStopped;
            },
        }
    }

    /// Slot `slot`'s caches, fresh, for a new stream (made at the capacity the first time).
    pub fn lease(e: *Engine, slot: u32) !cache.Caches {
        if (e.anchor) |st| st.resetSlot(slot);
        return e.pool.lease(e.gpa, slot, e.stream, e.eos, e.o.capacity, e);
    }

    /// The first stream's caches made now (at load) rather than by the first prompt; later slots on their first lease.
    pub fn makeFirstSlot(e: *Engine) !void {
        try e.pool.make(e.gpa, 0, e.o.capacity, e);
    }

    /// A finished stream's caches back to their slot.
    pub fn unlease(e: *Engine, c: cache.Caches) void {
        e.pool.unlease(c);
    }
};

const Body = struct { e: *Engine, segs: []const forward.Seg, staged: forward.Staged };

/// A round's launches: the staged inputs' copy, the forward and the logits.
fn body(ctx: Body) anyerror!Done {
    const e = ctx.e;
    const o = e.ops(&e.arena);
    const out = try forward.run(o, &e.weights.model, &e.host, ctx.segs, true, ctx.staged);
    var rows: usize = 0;
    for (ctx.segs) |g| rows += g.tokens.len;
    const logits = try @import("head_screen.zig").roundLogits(e, o, out.mixed, rows);
    return .{ .out = out, .logits = logits, .used = e.arena.used, .screen_argmaxed = e.drawer.screen_argmaxed };
}

fn keyOf(e: *const Engine, segs: []const forward.Seg) !Key {
    if (segs.len > forward.max_segs) return error.TooManyStreams;
    for (segs) |g| {
        if (g.c.layout.cap != e.o.capacity or !e.pool.holds(g.c)) return error.CachesNotPooled;
    }
    return @import("graph_key.zig").build(&e.weights.model, e.anchor, segs, @import("tree.zig").anyTree(segs));
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Timestamp.now(io, .awake).nanoseconds;
}

/// The checkpoint index's weight_map, read from `dir` (the answer and everything it points at live on `a`).
fn weightMapOf(a: std.mem.Allocator, io: std.Io, dir: []const u8) !std.json.ObjectMap {
    const path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26));
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    return core.safetensors.index.weightMap(doc);
}

test "a chunk narrows only when its scratch costs a stream the server asked for" {
    const gib: u64 = 1 << 30;
    try std.testing.expect(!narrows(40 * gib, 0, 7 * gib, 2 * gib, 3 * gib, 1));
    try std.testing.expect(narrows(9 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 1));
    try std.testing.expect(narrows(20 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 4));
    try std.testing.expect(!narrows(30 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 4));
    try std.testing.expect(!narrows(3 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 1));
}

test "the chunk fallback leaves the window plan slots' bytes off the room" {
    const gib: u64 = 1 << 30;
    try std.testing.expect(!narrows(13 * gib, 0, 7 * gib, 2 * gib, 4 * gib, 1));
    try std.testing.expect(narrows(13 * gib, 4 * gib, 7 * gib, 2 * gib, 4 * gib, 1));
    try std.testing.expect(narrows(20 * gib, 4 * gib, 7 * gib, 2 * gib, 4 * gib, 4));
}

//! The DFlash2 drafter on HIP behind core/lanes/drafter.zig: a key ring a stream, a block's chain of drafts a hold.
const std = @import("std");
const platform = @import("sys");
const hip = @import("hip");
const lanes = @import("lanes");
pub const config = @import("config.zig");
pub const weights = @import("weights.zig");
pub const context = @import("context.zig");
pub const select = @import("select.zig");
pub const frame = @import("frame.zig");
pub const shortlist = @import("shortlist.zig");
pub const absorb = @import("absorb.zig");
pub const absorbs = absorb;
pub const calibrate = @import("calibrate.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ctx = context.Ctx;

/// Default DFlash2 acceptance prior by depth (1 to 15) before a stream builds its own statistics.
pub const default_prior = [_]f64{ 0.75, 0.65, 0.58, 0.52, 0.47, 0.43, 0.4, 0.37, 0.35, 0.33, 0.31, 0.29, 0.28, 0.27, 0.26 };

/// Target HIP engine handles shared with the DFlash2 drafter (single-rank, 16-bit activations).
pub const Target = struct {
    driver: *const hip.Runtime,
    lib: *const hip.Launcher,
    stream: hip.Stream,
    blas: ?*const hip.blas.Blas = null,
    act: hip.ops.Kind,
    spec: config.Target,
    embed: hip.quant.Projection,
    head: hip.quant.Projection,
    taps: *const config.Taps,
    tp: bool = false,
    graphs: bool = true,
    prior: []const f64 = &default_prior,
    /// Maximum tree draft nodes the target verifies in one window (0: chains only).
    tree_nodes: usize = 0,
    /// Every hold runs the whole block (the noise rows the drafter was trained on); depth only caps held drafts.
    full_block: bool = false,

    pub fn ops(t: Target, arena: *hip.Arena) hip.ops.Ops {
        return .{ .l = t.lib, .bf16 = t.act == .bf16, .draft_bf16 = true, .draft = true, .stream = t.stream.handle, .arena = arena, .blas = t.blas };
    }

    pub fn from(src: anytype) Target {
        const T = @TypeOf(src);
        if (T == Target) return src;
        if (@typeInfo(T) == .pointer and @hasDecl(@typeInfo(T).pointer.child, "draftTarget")) {
            return src.draftTarget();
        }
        const m = src.model();
        const blas: ?*const hip.blas.Blas = if (@hasField(@TypeOf(src.*), "blas"))
            (if (src.blas) |*b| b else null)
        else
            null;
        return .{
            .driver = &src.driver,
            .lib = &src.lib,
            .stream = src.stream,
            .blas = blas,
            .act = m.act,
            .spec = config.Target.of(m.spec),
            .embed = m.embed,
            .head = m.head,
            .taps = &m.taps,
            .tp = m.tp != null,
            .graphs = frame.graphsEnabled(src),
        };
    }
};

/// Rows an absorb runs a launch chunk: the most a gather takes by value.
pub const absorb_rows = absorb.page_rows;
/// Streams one frame runs at most.
pub const max_streams = 16;

/// A stream's context and the ring it owns.
pub const Owned = struct { buf: hip.DeviceBuffer, ctx: Ctx };

/// Wall time and shortlist/widening counters for the drafter's calls (each hold waits for its drafts).
pub const Times = struct { absorbs: usize = 0, absorb_ns: u64 = 0, holds: usize = 0, hold_ns: u64 = 0, narrow_frames: u64 = 0, wide_frames: u64 = 0, widened_streams: u64 = 0 };

pub const Draft = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    t: Target,
    c: config.Config,
    w: weights.Weights,
    /// Streams a frame runs together.
    frame_streams: usize,
    arena: hip.Arena,
    layout: frame.Layout,
    scalars: hip.HostBuffer,
    scalars_dev: hip.DeviceBuffer,
    /// An absorb's positions went up and the stream has not been waited on since; ring of upload slots.
    queued: bool = false,
    absorb_ring: absorbs.Ring = .{},
    /// One zero tap row: what the warmups absorb.
    blank: hip.DeviceBuffer,
    /// A frame's downloads widened: top logits and selector rows.
    logits: []f32,
    projected: []f32,
    streams: std.AutoHashMapUnmanaged(*Stream, *Owned) = .empty,
    pool: std.ArrayList(*Owned) = .empty,
    /// One more draft's cost: the quickest block hold past the quickest one-draft hold, over the drafts between.
    step_ms: f64 = 1.0,
    /// Best-first tree nodes grown per hold (0: linear chain mode or TF_NO_TREES=1).
    tree_nodes: usize = 0,
    /// Empirical landing calibration for grown tree nodes.
    landing: select.Landing = .{},
    costs: [16]lanes.config.Cost = undefined,
    n_costs: usize = 0,
    /// Whole-block hold passes by stream count (timeHolds): how a full_block target's rounds price holding streams.
    holds: [hold_counts.len]lanes.depth.HoldCost = undefined,
    n_holds: usize = 0,
    /// One absorb pass's measured ms (used with lazy_rows so depth-0 rounds skip absorb).
    absorb_ms: f64 = 0,
    times: Times = .{},
    shortlist_on: bool = false,
    chain_gpu_enabled: bool = true,
    graphs: frame.Graphs = undefined,
    select_pool: select_pool.Pool = .{},

    /// Effective tree node budget for `target_nodes`, strictly validating TF_NO_TREES and TF_DRAFT_NODES.
    pub fn treeNodesFor(target_nodes: usize) !usize {
        const no_trees = try platform.environment.read(bool, "TF_NO_TREES", false);
        return if (target_nodes > 0) @min(target_nodes, try select.nodes(context.most_held + 1, no_trees)) else 0;
    }

    /// The drafter of `dir` on target `src`, whose taps must already be the drafter's; frames of `streams` at most.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, src: anytype, dir: []const u8, streams: usize) !*Draft {
        const t = Target.from(src);
        if (streams == 0 or streams > max_streams) return error.BadDraftFrame;
        if (t.tp or t.act.size() != 2) return error.UnsupportedTarget;
        const c = try config.Config.read(gpa, io, dir, t.spec);
        if (!std.mem.eql(u32, c.tapLayers(), t.taps.layers[0..t.taps.n])) return error.TapsMismatch;
        if (t.head.n != c.vocab or c.block - 1 > context.most_held) return error.UnsupportedDraftConfig;
        const d = try gpa.create(Draft);
        errdefer gpa.destroy(d);
        const tree_nodes = try treeNodesFor(t.tree_nodes);
        d.* = .{
            .gpa = gpa,
            .io = io,
            .t = t,
            .c = c,
            .w = undefined,
            .frame_streams = streams,
            .arena = undefined,
            .layout = frame.Layout.of(c, streams),
            .scalars = undefined,
            .scalars_dev = undefined,
            .blank = undefined,
            .logits = &.{},
            .projected = &.{},
            .tree_nodes = tree_nodes,
            .shortlist_on = shortlist.headSlices(t.head) != null and c.topk <= 64,
            .graphs = frame.Graphs.init(gpa),
        };
        const shape = weights.Shape.of(c);
        d.w = try weights.loadWith(gpa, io, t.driver, dir, shape, weights.Packer.of(t.lib, t.stream), weights.useBf16Handle(t.blas != null, t.act == .bf16, t.lib.dense.wmma12, shape), weights.packW12Eligible(t.lib, t.act, c, streams, absorbs.limit(streams, c.block)));
        errdefer d.w.deinit();
        const drafts = streams * (c.block - 1);
        d.logits = try gpa.alloc(f32, drafts * c.topk);
        errdefer gpa.free(d.logits);
        d.projected = try gpa.alloc(f32, drafts * c.rank);
        errdefer gpa.free(d.projected);
        d.scalars = try hip.HostBuffer.alloc(t.driver, d.layout.total);
        errdefer d.scalars.free();
        d.scalars_dev = try hip.DeviceBuffer.alloc(t.driver, d.layout.total);
        errdefer d.scalars_dev.free();
        d.blank = try hip.DeviceBuffer.alloc(t.driver, c.n_taps * c.hidden * 2);
        errdefer d.blank.free();
        try d.blank.fill8(0);
        d.arena = try hip.Arena.init(t.driver, try d.scratchBytes());
        errdefer d.arena.deinit();
        errdefer {
            d.t.stream.synchronize() catch {};
            d.graphs.deinit();
        }
        // every draft row's top-k, uploaded once
        const ks = std.mem.bytesAsSlice(i32, d.scalars.bytes[d.layout.ks..][0 .. 4 * drafts]);
        @memset(@as([]align(1) i32, ks), @intCast(c.topk));
        try d.scalars_dev.upload(d.layout.ks, d.scalars.bytes[d.layout.ks..][0 .. 4 * drafts]);
        // the first context, and holds + absorb timed on it via GPU hardware events
        const owned = try d.create();
        errdefer {
            d.t.stream.synchronize() catch {};
            d.drop(owned);
        }
        try calibrate.warmAndTimeInit(d, &owned.ctx);
        owned.ctx.clear();
        try d.pool.append(gpa, owned);
        d.times = .{};
        return d;
    }

    pub fn deinit(d: *Draft) void {
        d.select_pool.deinit(d.io);
        d.t.stream.synchronize() catch {};
        if (d.times.holds > 0) std.log.info(
            "dflash2 hip: holds={d} narrow={d} wide={d} widened={d} graphs captured={d} replayed={d} rounds={d}",
            .{ d.times.holds, d.times.narrow_frames, d.times.wide_frames, d.times.widened_streams, d.graphs.captured, d.graphs.replayed, d.graphs.rounds },
        );
        d.graphs.deinit();
        var it = d.streams.valueIterator();
        while (it.next()) |o| d.drop(o.*);
        d.streams.deinit(d.gpa);
        for (d.pool.items) |o| d.drop(o);
        d.pool.deinit(d.gpa);
        d.arena.deinit();
        d.blank.free();
        d.scalars_dev.free();
        d.scalars.free();
        d.gpa.free(d.projected);
        d.gpa.free(d.logits);
        d.w.deinit();
        d.gpa.destroy(d);
    }

    /// Overrides whether frame graph capture/replay runs, returning the prior setting.
    pub fn setGraphs(d: *Draft, enabled: bool) bool {
        const prev = d.t.graphs;
        d.t.graphs = enabled;
        return prev;
    }

    /// Overrides whether greedy chain selection runs on device, returning the prior setting.
    pub fn setChainGpu(d: *Draft, enabled: bool) bool {
        const prev = d.chain_gpu_enabled;
        d.chain_gpu_enabled = enabled;
        return prev;
    }

    pub fn net(d: *const Draft) frame.Net {
        return .{ .c = d.c, .w = &d.w, .m = .{ .embed = d.t.embed, .head = d.t.head }, .act = d.t.act };
    }

    /// The arena an absorb chunk or a full frame takes at most, counted on the counting stream.
    fn scratchBytes(d: *Draft) !usize {
        var arena = hip.Arena.counting();
        var o = d.t.ops(&arena);
        o.stream = hip.counting;
        const fake = arena.base;
        try frame.absorb(o, d.net(), &.{.{ .taps = fake, .tap_rows = 1, .start = 0, .rows = null, .n = absorbs.limit(d.frame_streams, d.c.block), .put = 0, .ring = fake }}, fake);
        const most = arena.peak;
        arena.reset();
        _ = try frame.forwardChain(o, d.net(), d.layout, fake, d.frame_streams, d.c.block, false, true);
        var peak = @max(most, arena.peak);
        if (d.shortlist_on) {
            arena.reset();
            _ = try frame.forwardChain(o, d.net(), d.layout, fake, d.frame_streams, d.c.block, true, true);
            peak = @max(peak, arena.peak);
        }
        return peak;
    }

    /// Device bytes a context holds.
    pub fn streamBytes(d: *const Draft) usize {
        return d.c.ringBytes();
    }

    /// Allocates a new context ring and queues an async zero-fill on the drafter's stream.
    fn allocRingAsync(d: *Draft) !*Owned {
        const o = try d.gpa.create(Owned);
        errdefer d.gpa.destroy(o);
        o.buf = try hip.DeviceBuffer.alloc(d.t.driver, d.c.ringBytes());
        errdefer {
            d.t.stream.synchronize() catch {};
            o.buf.free();
        }
        try o.buf.fill8Async(0, d.t.stream);
        o.ctx = .{ .ring = o.buf.base() };
        return o;
    }

    /// A new context, its ring zeroed and run once (an absorb, then a hold), so no request pays the first launches.
    fn create(d: *Draft) !*Owned {
        const o = try d.allocRingAsync();
        errdefer {
            d.t.stream.synchronize() catch {};
            d.drop(o);
        }
        try d.t.stream.synchronize();
        try d.warm(&o.ctx, d.c.block - 1);
        o.ctx.clear();
        return o;
    }

    /// An absorb of the blank row at position 0 and a hold of `depth` drafts after it.
    pub fn warm(d: *Draft, ctx: *Ctx, depth: usize) !void {
        ctx.clear();
        try absorbs.run(d, &.{d.blankRow(ctx)});
        const item: dr.Hold = .{ .stream = undefined, .pending = 0, .position = 2, .depth = @intCast(depth) };
        try d.frameOf(&.{item}, &.{ctx});
    }

    fn drop(d: *Draft, o: *Owned) void {
        o.buf.free();
        d.gpa.destroy(o);
    }

    /// Whole-block holds timed at `hold_counts` via GPU events, pre-capturing graphs for every stream count in 1..cap.
    pub fn timeHolds(d: *Draft) !void {
        try calibrate.timeHolds(d, max_streams);
    }

    /// `n` contexts ready in the pool, for the streams the server admits.
    pub fn reserve(d: *Draft, n: usize) !void {
        try d.pool.ensureTotalCapacity(d.gpa, n);
        var added = false;
        while (d.pool.items.len < n) {
            // The first context already warmed kernels and graphs in init(); additional rings only need zeroing.
            const o = if (d.pool.items.len == 0) try d.create() else try d.allocRingAsync();
            d.pool.appendAssumeCapacity(o);
            added = true;
        }
        if (added) try d.t.stream.synchronize();
        if (d.t.full_block and d.n_holds == 0 and d.pool.items.len > 0) try d.timeHolds();
    }

    /// The target's measured window cost by rows, for the round loop's prices.
    pub fn setCost(d: *Draft, rows: u32, cost_ms: f64) void {
        if (d.n_costs < d.costs.len) {
            d.costs[d.n_costs] = .{ .width = rows, .ms = cost_ms };
            d.n_costs += 1;
        }
    }

    /// The warmups' absorb: the blank row at position 0.
    pub fn blankRow(d: *const Draft, ctx: *Ctx) absorbs.Item {
        return .{ .ctx = ctx, .taps = d.blank.base(), .tap_rows = 1, .start = 0, .n = 1 };
    }

    /// Frames of the holds, `frame_streams` at a time; each context then holds its chain.
    pub fn frames(d: *Draft, items: []const dr.Hold, contexts: []const *Ctx) !void {
        var at: usize = 0;
        while (at < items.len) : (at += d.frame_streams) {
            const n = @min(d.frame_streams, items.len - at);
            try d.frameOf(items[at..][0..n], contexts[at..][0..n]);
        }
    }

    pub fn isNarrow(d: *const Draft, contexts: []const *Ctx) bool {
        if (!d.shortlist_on) return false;
        for (contexts) |ctx| if (ctx.widen.widened) return false;
        return true;
    }

    fn frameOf(d: *Draft, items: []const dr.Hold, contexts: []const *Ctx) !void {
        const c = d.c;
        const l = d.layout;
        const st = d.scalars.bytes;
        // a frame's rows are its deepest hold's, or the whole block when growing trees or trained on whole blocks
        const block = context.frameBlock(items, c.block, d.tree_nodes > 0 or d.t.full_block);
        const B = items.len * block;
        for (contexts) |ctx| {
            ctx.held_n = 0;
            ctx.grown = 0;
            ctx.greedy = false;
        }
        // a frame's regions are its own (an absorb's positions may still be going up); it waits at its end
        const ids = std.mem.bytesAsSlice(u32, st[l.ids..][0 .. 4 * B]);
        const pos = std.mem.bytesAsSlice(i32, st[l.pos..][0 .. 4 * B]);
        const segs = std.mem.bytesAsSlice(context.Segment, st[l.segs..][0 .. @sizeOf(context.Segment) * items.len]);
        const shape: context.Shape = .{ .block = block, .vocab = c.vocab, .mask = c.mask, .max_depth = @max(block - 1, d.tree_nodes) };
        try context.stage(shape, items, contexts, @alignCast(ids), @alignCast(pos), @alignCast(segs));
        const s = d.t.stream.handle;
        if (c.causal) try context.causalMask(block, @alignCast(std.mem.bytesAsSlice(u32, st[l.mask..][0 .. 4 * B])));
        try hip.raw.upload(d.scalars_dev, l.ids, st[l.ids .. l.segs + @sizeOf(context.Segment) * items.len], s);
        d.queued = true;
        const narrow = d.isNarrow(contexts);
        if (narrow) d.times.narrow_frames += 1 else d.times.wide_frames += 1;
        const chain_gpu = d.chain_gpu_enabled and select_pool.canGpuChain(d.tree_nodes, d.t.act, d.w.predecessor_dev, d.w.successor_dev, c.topk, c.rank, items);
        const out = try frame.dispatch(&d.graphs, d.t.graphs, &d.queued, .{
            .stream = d.t.stream,
            .arena = &d.arena,
            .ops = d.t.ops(&d.arena),
            .net = d.net(),
            .layout = l,
            .dev = d.scalars_dev.base(),
            .streams = items.len,
            .block = block,
            .narrow = narrow,
            .chain_gpu = chain_gpu,
        });
        if (out.chain_bytes > 0 and l.top_ids + out.chain_bytes <= st.len) {
            try d.fetch(l.top_ids, out.chain_dev, out.chain_bytes);
            try d.syncClear();
            return select_pool.applyGpuChain(st[l.top_ids..][0..out.chain_bytes], items, contexts, block - 1);
        }
        const rows = items.len * (block - 1);
        const ol = frame.OutLayout.of(rows, c.topk, c.rank);
        const packed_fetch = out.packed_bytes == ol.total and l.top_ids + ol.total <= st.len;
        const ids_off = l.top_ids;
        const vals_off = if (packed_fetch) l.top_ids + ol.top_vals else l.top_vals;
        const hp_off = if (packed_fetch) l.top_ids + ol.hp else l.hp;
        if (packed_fetch) {
            try d.fetch(l.top_ids, out.top_ids, out.packed_bytes);
        } else {
            try d.fetch(l.top_ids, out.top_ids, 4 * rows * c.topk);
            try d.fetch(l.top_vals, out.top_vals, 2 * rows * c.topk);
            try d.fetch(l.hp, out.hp, 2 * rows * c.rank);
        }
        try d.syncClear();
        try d.select_pool.run(d.io, .{
            .act = d.t.act,
            .topk = c.topk,
            .rank = c.rank,
            .tree_nodes = d.tree_nodes,
            .predecessor = d.w.predecessor,
            .successor = d.w.successor,
            .logits = d.logits,
            .projected = d.projected,
            .items = items,
            .contexts = contexts,
            .top_ids = std.mem.bytesAsSlice(u32, st[ids_off..][0 .. 4 * rows * c.topk]),
            .top_vals_raw = std.mem.bytesAsSlice(u16, st[vals_off..][0 .. 2 * rows * c.topk]),
            .hp_raw = std.mem.bytesAsSlice(u16, st[hp_off..][0 .. 2 * rows * c.rank]),
            .per = block - 1,
        });
    }

    fn syncClear(d: *Draft) !void {
        try d.t.stream.synchronize();
        d.queued = false;
        d.absorb_ring.queued = 0;
    }

    /// `n` device bytes at `src` into the pinned scalars at `at`, queued on the stream.
    fn fetch(d: *Draft, at: usize, src: u64, n: usize) !void {
        const api = d.t.driver.api;
        const s = d.t.stream.handle;
        try hip.runtime.check(api.hipMemcpyDtoHAsync(d.scalars.bytes[at..].ptr, @ptrFromInt(src), n, s));
    }

    // the Drafter contract

    pub fn drafter(d: *Draft) dr.Drafter {
        return .{ .ptr = d, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn, .tree = treeFn, .chances = chancesFn } };
    }

    fn cast(p: *anyopaque) *Draft {
        return @ptrCast(@alignCast(p));
    }

    fn tapsFn(p: *anyopaque) []const u32 {
        return cast(p).c.tapLayers();
    }

    fn factsFn(p: *anyopaque) dr.Facts {
        const d = cast(p);
        const costs = d.costs[0..d.n_costs];
        return .{
            .fixed_block = d.tree_nodes > 0 or d.t.full_block,
            .depth = @intCast(d.c.block - 1),
            .step_ms = d.step_ms,
            .prior = d.t.prior,
            .batched = d.frame_streams > 1,
            .draft_kv = .{ .bytes = d.c.ringBytes(), .dtype = if (d.t.act == .bf16) .bf16 else .f16 },
            .stream_bytes = d.streamBytes(),
            .window_costs = costs,
            .lane_costs = costs,
            .tree_nodes = @intCast(d.tree_nodes),
            .chances = d.tree_nodes == 0,
            .slack = if (d.tree_nodes == 0 and d.t.full_block) @intCast(d.c.block - 1) else 0,
            .hold_costs = d.holds[0..d.n_holds],
            .lazy_rows = dr.owed_max,
            .absorb_ms = d.absorb_ms,
            .prompt_reach = d.c.promptReach(),
        };
    }

    fn openFn(p: *anyopaque, s: *Stream) anyerror!void {
        const d = cast(p);
        if (d.streams.contains(s)) return error.StreamOpen;
        const o = d.pool.pop() orelse try d.create();
        errdefer d.pool.append(d.gpa, o) catch d.drop(o);
        o.ctx.clear();
        try d.streams.put(d.gpa, s, o);
    }

    fn absorbFn(p: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(p);
        const t0 = std.Io.Clock.awake.now(d.io);
        defer d.timed(&d.times.absorbs, &d.times.absorb_ns, t0);
        const dtype: lanes.backend.Features.Dtype = if (d.t.act == .bf16) .bf16 else .f16;
        var rows: [64]absorbs.Item = undefined;
        var n: usize = 0;
        for (items) |it| {
            const o = d.streams.get(it.stream) orelse return error.UnknownStream;
            if (it.offered > 0 and o.ctx.grown > 0) {
                var prefix: [context.most_held + 1]u32 = undefined;
                for (prefix[0..@min(it.follow.len, prefix.len)], 0..) |*x, i| x.* = @intCast(i);
                const kept = it.rows orelse prefix[0..@min(it.follow.len, prefix.len)];
                d.landing.observeTree(it.stream.sampling != null, o.ctx.parents[0..o.ctx.grown], o.ctx.own[0..o.ctx.grown], it.offered, kept);
            }
            o.ctx.grown = 0;
            const start = try absorbStart(it, d.c.n_taps * d.c.hidden * 2, dtype);
            if (n == rows.len) {
                try absorbs.run(d, rows[0..n]);
                n = 0;
            }
            rows[n] = .{ .ctx = &o.ctx, .taps = it.features.buffer, .tap_rows = d.t.taps.rows, .start = start, .n = if (it.rows) |rs| rs.len else it.features.rows, .rows = it.rows };
            n += 1;
            const was_widened = o.ctx.widen.widened;
            if (d.shortlist_on) if (shortlist.specFor(d.c.vocab)) |spec| o.ctx.widen.observeSliceFor(spec, it.follow);
            if (!was_widened and o.ctx.widen.widened) d.times.widened_streams += 1;
        }
        try absorbs.run(d, rows[0..n]);
    }

    fn holdFn(p: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(p);
        const t0 = std.Io.Clock.awake.now(d.io);
        defer d.timed(&d.times.holds, &d.times.hold_ns, t0);
        var contexts: [64]*Ctx = undefined;
        var at: usize = 0;
        while (at < items.len) : (at += contexts.len) {
            const part = items[at..][0..@min(contexts.len, items.len - at)];
            for (part, contexts[0..part.len]) |it, *ctx| {
                ctx.* = &(d.streams.get(it.stream) orelse return error.UnknownStream).ctx;
            }
            try d.frames(part, contexts[0..part.len]);
        }
    }

    fn heldFn(p: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(p);
        for (streams, out) |s, o| {
            const owned = d.streams.get(s) orelse return error.UnknownStream;
            if (o.len > owned.ctx.held_n) return error.TooFewDrafts;
            @memcpy(o, owned.ctx.held[0..o.len]);
        }
    }

    fn treeFn(p: *anyopaque, s: *Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const d = cast(p);
        const owned = d.streams.get(s) orelse return error.UnknownStream;
        if (owned.ctx.grown == 0) return null;
        const tokens = try gpa.dupe(u32, owned.ctx.held[0..owned.ctx.grown]);
        errdefer gpa.free(tokens);
        return .{ .count = @intCast(owned.ctx.grown), .tokens = tokens, .parents = try gpa.dupe(i32, owned.ctx.parents[0..owned.ctx.grown]) };
    }

    fn chancesFn(p: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = cast(p);
        const owned = d.streams.get(s) orelse return error.UnknownStream;
        if (owned.ctx.grown > 0) {
            if (out.len > owned.ctx.grown) return false;
            const sampled = s.sampling != null;
            for (out, owned.ctx.parents[0..out.len], owned.ctx.own[0..out.len]) |*o, parent, own| {
                o.* = d.landing.chance(sampled, own) * (if (parent >= 0) out[@intCast(parent)] else 1);
            }
            return true;
        }
        if (!owned.ctx.greedy or owned.ctx.held_n == 0 or out.len > owned.ctx.held_n) return false;
        var reach: f64 = 1;
        for (out, owned.ctx.probs[0..out.len]) |*o, prob| {
            reach *= prob;
            o.* = reach;
        }
        return true;
    }

    fn releaseFn(p: *anyopaque, s: *Stream) void {
        const d = cast(p);
        if (d.streams.fetchRemove(s)) |kv| d.pool.append(d.gpa, kv.value) catch d.drop(kv.value);
    }

    fn timed(d: *Draft, count: *usize, total: *u64, t0: std.Io.Timestamp) void {
        const ns: u64 = @intCast(t0.durationTo(std.Io.Clock.awake.now(d.io)).toNanoseconds());
        count.* += 1;
        total.* += ns;
    }
};

const select_pool = @import("select_pool.zig");
const util = @import("util.zig");
pub const absorbStart = util.absorbStart;
const hold_counts = util.hold_counts;
pub const min_step_ms = util.min_step_ms;
pub const stepMs = util.stepMs;
pub const fixedStepMs = util.fixedStepMs;
pub const widen = util.widen;

test {
    _ = absorb;
    _ = calibrate;
    _ = @import("calibrate_test.zig");
    _ = select;
    _ = select_pool;
    _ = context;
    _ = frame;
    _ = shortlist;
    _ = @import("absorb_test.zig");
    _ = @import("draft_test.zig");
    _ = @import("tree_test.zig");
}

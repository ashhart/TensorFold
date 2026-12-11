//! The lane core's HIP backend: every stream its own caches, every round's windows verified in one forward.

const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const engine_mod = @import("engine.zig");
const Engine = engine_mod.Engine;
const state = @import("../forward/state.zig");
const mtp = @import("mtp.zig");
const costs = @import("hip_costs.zig");
const prefix = @import("prefix.zig");
const prompt_rows = @import("prompt_rows.zig");
const hip_prefix = @import("hip_prefix.zig");
const memory = @import("memory.zig");
const pages = @import("../forward/pages.zig");
const radix = @import("engine_api").prompt_radix;
const vision = @import("vision.zig");

const be = lanes.backend;
const draw = serve.draw;
const glue = serve.backend;

/// Most chains one draft request runs (the head batches as many as the engine has rows, up to this).
const max_jobs = mtp.max_chains;

/// A readout's family side (C3: the joint schema head): a state per stream, fed each prompt piece's final-norm rows.
pub const Readout = struct {
    ctx: *anyopaque,
    info: lanes.readout.Info,
    vtable: *const VTable,

    pub const State = opaque {};
    pub const VTable = struct {
        /// The stream's state for `spec` over `prompt` (its tokens give the options' lexical rows).
        open: *const fn (ctx: *anyopaque, spec: *const lanes.readout.Spec, prompt: []const u32) anyerror!*State,
        /// `count` rows from prompt row `first_row`, valid until the next piece; work goes on `stream`.
        consume: *const fn (ctx: *anyopaque, st: *State, rows: hip.ops.Tensor, first_row: usize, count: usize, stream: hip.Stream) anyerror!void,
        finish: *const fn (ctx: *anyopaque, st: *State, logits: []u16) anyerror!void,
        close: *const fn (ctx: *anyopaque, st: *State) void,
    };

    pub fn open(r: Readout, spec: *const lanes.readout.Spec, prompt: []const u32) !*State {
        return r.vtable.open(r.ctx, spec, prompt);
    }
    pub fn consume(r: Readout, st: *State, rows: hip.ops.Tensor, first_row: usize, count: usize, stream: hip.Stream) !void {
        return r.vtable.consume(r.ctx, st, rows, first_row, count, stream);
    }
    pub fn finish(r: Readout, st: *State, logits: []u16) !void {
        return r.vtable.finish(r.ctx, st, logits);
    }
    pub fn close(r: Readout, st: *State) void {
        r.vtable.close(r.ctx, st);
    }
};

/// Where a stream's pass starts and the cuts it keeps: a readout at row 0 with none, the prefix tree not asked.
pub fn startPlan(tree: anytype, s: *const lanes.Stream, owner: anytype, matched: *std.ArrayList(u32)) !radix.Plan {
    if (s.readout != null) return .{};
    return tree.begin(if (s.key.len != 0) s.key else s.prompt(), s.cache_salt, s.history_len, s.shared_prefixes, owner, matched);
}

pub const Lane = struct {
    caches: state.Caches,
    vision: ?vision.Request = null,
    key: []const u32 = &.{},
    cache_salt: ?u64 = null,
    /// The last kept row's final hidden row: the draft head's input.
    hidden: hip.DeviceBuffer,
    /// Drafts the head holds for the next window.
    held: [mtp.max_depth]u32 = undefined,
    held_n: usize = 0,
    /// Slots written and kept: the next window starts here.
    len: usize,
    /// The first row a pass tapped: a stream resumed from a snapshot has no tap rows below its resume point.
    tapped_from: usize = 0,
    /// The stream's id on every rank.
    id: u32 = 0,
    /// The prompt pass in progress, a chunk a call (null once it is in).
    fill: ?glue.Fill = null,
    /// The last verify's slot and rows: kept whole unless keep drops some first.
    pending: ?glue.Pending = null,
    /// A structured reply's prompt row, kept for its masked first draw (null for the others).
    first_row: ?[]u16 = null,
    /// A readout stream's state, opened in `begin` and closed in `free`.
    readout: ?*Readout.State = null,
};

pub const Hip = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    streams: glue.Streams(Lane),
    head: ?*mtp.Head = null,
    /// The streams (and rows) marked kept since the last flush, as the other ranks are told.
    marked: std.ArrayList([2]u32) = .empty,
    order: []*const lanes.Stream,
    /// The pages and linear snapshots kept from prompts for later turns (nothing until `keepPrompts`).
    prefix: *hip_prefix.Prefix,
    side: hip_prefix.Side,
    /// Scratch: the pages a match took, and the pages a round copied before writing.
    matched: std.ArrayList(u32) = .empty,
    copied: std.ArrayList([3]u32) = .empty,
    /// Tensor parallelism: the other ranks, which get every step before this rank runs it (`worker.follow`).
    tp: serve.protocol.Sender,
    /// This engine's forward and head timings, filled by `measure` (none: the rule drafts the deepest it may).
    costs: costs.Costs = .{},
    /// The readouts this engine computes (null: readout streams are refused at `begin`); set by `useReadout`.
    readout: ?Readout = null,
    /// Test only: every piece end `reach` gives, in order.
    cuts: ?*std.ArrayList(u32) = null,

    const Shared = glue.Backend(Hip);
    pub const backend = Shared.backend;

    pub fn init(gpa: std.mem.Allocator, e: *Engine) !*Hip {
        const h = try gpa.create(Hip);
        errdefer gpa.destroy(h);
        const rows = e.o.batch_rows;
        h.* = .{
            .gpa = gpa,
            .e = e,
            .streams = .init(gpa),
            .order = undefined,
            .prefix = undefined,
            .side = .{ .gpa = gpa, .e = e },
            .tp = .{ .gpa = gpa, .stopped = &e.stopped },
        };
        h.prefix = try hip_prefix.init(gpa, &h.side, &h.tp);
        errdefer h.prefix.deinit();
        h.order = try gpa.alloc(*const lanes.Stream, rows);
        errdefer gpa.free(h.order);
        // under tensor parallelism only rank 0 holds the head (whole): drafts only choose the rows every rank verifies
        h.head = try mtp.Head.init(gpa, &e.driver, &e.lib, &e.weights, e.model(), @min(rows, max_jobs));
        return h;
    }

    /// Time the forwards and the head on scratch caches, for the depth rule; before `facts`, on a lone rank.
    pub fn measure(h: *Hip) void {
        costs.measure(h.gpa, h.e, h.head, &h.costs) catch |err| {
            std.log.warn("lane costs not timed: {s}", .{@errorName(err)});
            h.costs = .{};
        };
    }

    /// Keep up to `slots` snapshots and the pages the rest of `budget` bytes buys in the prefix tree (none: off).
    pub fn keepPrompts(h: *Hip, slots: usize, budget: usize) void {
        const m = h.e.model();
        const room = memory.cache(m.spec, m.act.size(), budget, slots);
        h.keepPages(@min(room.pages, h.e.pool.count), room.snaps);
    }

    /// The prefix tree may hold `max_pages` pages and `snaps` snapshots.
    pub fn keepPages(h: *Hip, max_pages: usize, snaps: usize) void {
        h.prefix.keepPages(max_pages, snaps);
    }

    /// Rank 0 of a tensor-parallel group: every step also goes to the ranks behind `link`.
    pub fn withLink(h: *Hip, link: hip.collective.Link) void {
        h.tp.link = link;
    }

    pub fn deinit(h: *Hip) void {
        if (h.tp.on()) h.tp.stop() catch {};
        h.marked.deinit(h.gpa);
        h.tp.deinit();
        h.e.stream.synchronize() catch {};
        h.matched.deinit(h.gpa);
        h.copied.deinit(h.gpa);
        var it = h.streams.map.valueIterator();
        while (it.next()) |l| h.free(l.*);
        if (h.head) |hd| {
            if (hd.graphs.captured > 0) std.log.info("head graphs: {d} captured, {d} of {d} batches replayed", .{ hd.graphs.captured, hd.graphs.replayed, hd.graphs.rounds });
            hd.deinit();
        }
        h.streams.deinit();
        h.prefix.deinit();
        h.gpa.free(h.order);
        h.gpa.destroy(h);
    }

    /// Rows a window holds: every width keeps a row's bits (the window forward), drafts come from the core.
    pub const max_window = 16;

    /// The facts the round loop reads at setup: shared rounds of exact windows, and the MTP head's batched chains.
    pub fn facts(h: *const Hip) lanes.Model {
        const drafting = h.head != null and h.e.o.policy.mtp.drafts > 0;
        // plain rounds compete with drafted or copy-only ones once the forwards are timed
        const plain_guard = h.costs.windows > 0;
        return .{
            .exact_width = max_window,
            .gpu_tokens = false,
            .mtp = drafting,
            .draft_kv = if (h.head) |head| .{ .bytes = head.k.len + head.v.len, .dtype = if (h.e.model().act == .bf16) .bf16 else .f16, .scope = .rank } else null,
            .speculate = drafting,
            .speculate_early = false,
            .drafts = @min(mtp.max_depth, h.e.o.policy.mtp.drafts),
            .hidden_rows = true,
            .batch_rows = @intCast(h.e.o.batch_rows),
            .max_streams = @intCast(h.e.o.batch_rows),
            .draft_streams = drafting,
            .plain_guard = plain_guard,
            .copy_guard = plain_guard,
            .window_costs = h.costs.window[0..h.costs.windows],
            .shared_costs = h.costs.shared[0..h.costs.shareds],
            .mtp_step_ms = h.costs.step_ms,
            // untimed (a TP group, or timing failed): shared rounds would draft at the widest grant, so they go plain
            .shared_heads = h.costs.windows > 0 or h.costs.shareds > 0,
        };
    }

    pub fn drawer(h: *Hip) *draw.Drawer {
        return &h.e.drawer;
    }

    /// The readouts later streams may ask for; one rank only (a follower's final piece projects, `worker.zig`).
    pub fn useReadout(h: *Hip, r: Readout) !void {
        if (h.e.o.world > 1) return error.ReadoutsNeedOneRank;
        h.readout = r;
    }

    /// What the engine's readouts take, for its `Info` (null: none).
    pub fn readouts(h: *const Hip) ?lanes.readout.Info {
        return if (h.readout) |r| r.info else null;
    }

    fn free(h: *Hip, l: *Lane) void {
        h.e.drain();
        if (l.readout) |st| h.readout.?.close(st);
        l.caches.deinit(h.gpa);
        l.hidden.free();
        if (l.vision) |*v| v.deinit(h.gpa);
        if (l.first_row) |row| h.gpa.free(row);
        h.gpa.destroy(l);
    }

    /// Whether a stream past its prompt holds a lane: a prompt's chunk then holds its round back.
    fn decoding(h: *const Hip) bool {
        var it = h.streams.map.valueIterator();
        while (it.next()) |l| if (l.*.fill == null) return true;
        return false;
    }

    /// Marks the pending window's first `rows` rows kept (the stream's length moves on); `flush` lands them.
    pub fn keepRows(h: *Hip, lane: *Lane, rows: usize) !void {
        const p = lane.pending.?;
        try h.marked.append(h.gpa, .{ lane.id, @intCast(rows) });
        h.e.keep(p.slot, rows);
        lane.len += rows;
        lane.pending = null;
    }

    /// Lands the marked keeps in one launch: linear states after the kept rows, the last kept final row for the head.
    pub fn flush(h: *Hip) !void {
        if (h.marked.items.len == 0) return;
        try h.tp.begin(.keep, &.{@intCast(h.marked.items.len)});
        for (h.marked.items) |k| try h.tp.add(&k);
        try h.tp.finish();
        h.marked.clearRetainingCapacity();
        try h.e.flush();
    }

    /// Pages for the stream's positions up to `upto`, each its own to write: the other ranks are told what changed.
    fn ensure(h: *Hip, lane: *Lane, upto: usize) !void {
        const before = lane.caches.table.items.len;
        const grown = try lane.caches.grow(h.gpa, upto);
        if (grown.len > 0) try h.tp.pages(lane.id, before, grown);
        h.copied.clearRetainingCapacity();
        try lane.caches.writable(&h.copied, h.gpa, lane.len, upto, h.e.stream.handle);
        for (h.copied.items) |c| {
            try h.tp.copy(c[1], c[2]);
            try h.tp.pages(lane.id, c[0], &.{c[2]});
        }
    }

    /// The stream's lane and prompt pass begun: its pages, the resume from a snapshot, the cuts, the other ranks told.
    pub fn begin(h: *Hip, s: *lanes.Stream) !*Lane {
        const prompt = s.prompt();
        if (prompt.len == 0 or prompt.len + s.max_new + 1 > h.e.o.capacity) return error.PromptTooLong;
        for (prompt) |t| if (t >= h.e.model().spec.vocab) return error.InvalidQwenToken; // before the other ranks hear it
        const gop = try h.streams.map.getOrPut(h.gpa, s);
        if (gop.found_existing) h.free(gop.value_ptr.*);
        errdefer h.streams.map.removeByPtr(gop.key_ptr);
        const total = prompt.len + s.max_new + max_window + 1;
        const lane = blk: {
            var caches = try h.e.emptyCaches(total);
            errdefer caches.deinit(h.gpa);
            var hidden = try hip.DeviceBuffer.alloc(&h.e.driver, h.e.model().spec.hidden * h.e.model().act.size());
            errdefer hidden.free();
            try caches.setHidden(hidden.base());
            const l = try h.gpa.create(Lane);
            l.* = .{ .caches = caches, .hidden = hidden, .len = prompt.len };
            break :blk l;
        };
        errdefer h.free(lane);
        gop.value_ptr.* = lane;
        if (s.readout) |spec| lane.readout = try (h.readout orelse return error.ReadoutsUnsupported).open(spec, prompt);
        lane.id = try h.streams.idOf(s);
        lane.key = if (s.key.len != 0) s.key else prompt;
        lane.cache_salt = s.cache_salt;
        if (h.e.vision) |v| {
            lane.vision = try vision.Request.initCancelable(v, s.images, prompt, h.e.o.capacity, h.cancelOf(s));
        } else if (s.images.len != 0) return error.VisionNotLoaded;
        // a request resumes from the deepest shared snapshot and keeps its own marks; a readout starts at row 0
        var owner: hip_prefix.Side.Owner = .{ .caches = &lane.caches, .id = lane.id };
        h.matched.clearRetainingCapacity();
        h.prefix.restored = serve.protocol.no_snapshot;
        // the paged radix does not store exact image identities yet: image lanes keep private pages
        const plan = if (s.images.len != 0) radix.Plan{ .marks = try h.gpa.alloc(u32, 0) } else try startPlan(h.prefix, s, &owner, &h.matched);
        defer h.gpa.free(plan.marks);
        errdefer for (h.matched.items) |id| h.e.pool.release(id);
        const at: usize = plan.from;
        const adopted = h.matched.items.len;
        try lane.caches.set(h.gpa, 0, h.matched.items);
        h.matched.clearRetainingCapacity();
        // pages for the whole request are promised now, so no round runs out of them
        const need = pages.pagesFor(lane.caches.total) - adopted;
        if (!h.prefix.store.reclaim(need)) return error.OutOfPages;
        lane.caches.promised = need;
        h.e.pool.ids.reserved += need;
        _ = try lane.caches.grow(h.gpa, prompt.len);
        s.cached = @intCast(at);
        lane.tapped_from = at;
        const fill = glue.Fill.init(at, plan.marks);
        lane.fill = fill;
        // the other ranks get the stream's pages and where it resumed and cuts
        const held = lane.caches.table.items;
        try h.tp.send(
            .prefill,
            &.{
                &.{
                    lane.id,
                    @intCast(lane.caches.total),
                    @intCast(prompt.len),
                    @intCast(at),
                    @intCast(fill.count),
                    h.prefix.restored,
                    @intCast(held.len),
                },
                held,
                fill.stops[0..fill.count],
                prompt,
            },
        );
        return lane;
    }

    /// Where the chunk from `at` ends: the prompt rows alone, fewer beside decoders; rocBLAS bits keep the chunk.
    pub fn reach(h: *Hip, lane: *Lane, at: usize, limit: usize) !usize {
        const o = &h.e.o;
        const rows = if (o.cut_rows > 0)
            o.cut_rows
        else if (lane.readout != null)
            prefix.chunk
        else if (h.decoding())
            o.policy.fill_rows
        else if (h.e.plain())
            prefix.chunk
        else
            prompt_rows.idle(o.prompt_rows, o.policy);
        const end = prefix.chunkEnd(at, limit, rows);
        if (h.cuts) |c| try c.append(h.gpa, @intCast(end));
        return end;
    }

    /// The chunk's layer-cancel hook, the engine's own shape; null leaves polling between chunks only.
    pub fn cancelOf(_: *Hip, s: *lanes.Stream) ?Engine.Cancel {
        return s.cancel_check;
    }

    pub fn advance(h: *Hip, lane: *Lane, prompt: []const u32, from: usize, to: usize, cancel: ?Engine.Cancel) !void {
        h.e.bridge.model.frame = if (lane.vision) |*v| v.frame() else null;
        defer h.e.bridge.model.frame = null;
        try h.e.advance(&lane.caches, prompt, from, to, cancel);
    }

    /// The prompt's last chunk, its final row kept for the head: the first token.
    pub fn finish(h: *Hip, lane: *Lane, prompt: []const u32, from: usize, req: draw.Request, cancel: ?Engine.Cancel) !u32 {
        h.e.bridge.model.frame = if (lane.vision) |*v| v.frame() else null;
        defer h.e.bridge.model.frame = null;
        return h.e.prefill(&lane.caches, prompt, from, lane.hidden, req, cancel);
    }

    /// A readout's piece `prompt[from..to]`: its final-norm rows (`Engine.spanRows`) into the stream's readout state.
    pub fn readoutPiece(h: *Hip, lane: *Lane, prompt: []const u32, from: usize, to: usize, cancel: ?Engine.Cancel) !void {
        const r = h.readout orelse return error.ReadoutsUnsupported;
        const st = lane.readout orelse return error.NotAReadout;
        const rows = try h.e.spanRows(&lane.caches, prompt, from, to, cancel);
        try r.consume(st, rows, from, to - from, h.e.stream);
    }

    /// A filled readout's logits, from its state into the request's slice.
    pub fn readoutFinish(h: *Hip, lane: *Lane, logits: []u16) !void {
        const r = h.readout orelse return error.ReadoutsUnsupported;
        const st = lane.readout orelse return error.NotAReadout;
        if (lane.fill != null) return error.PromptNotFilled;
        try r.finish(st, logits);
    }

    pub fn keepCut(h: *Hip, lane: *Lane, prompt: []const u32, at: usize) !void {
        var owner: hip_prefix.Side.Owner = .{ .caches = &lane.caches, .id = lane.id };
        _ = prompt;
        if (lane.vision) |v| if (v.layout.count != 0) return;
        try h.prefix.keep(&owner, lane.key, lane.cache_salt, at);
    }

    /// Each stream's window from its kept length: the pending token, then the host's drafts; one forward for all.
    pub fn verify(h: *Hip, windows: []const be.Window, out: []be.Verified) !void {
        if (windows.len > h.order.len) return error.WindowTooWide;
        // windows the round loop did not trim keep every row before this round's plan replaces theirs
        for (windows) |w| try glue.settle(h, try h.streams.get(w.stream));
        try h.flush();
        for (windows) |w| {
            const lane = h.streams.map.get(w.stream).?;
            try h.ensure(lane, lane.len + w.rows());
        }
        var rows: [64]Engine.Rows = undefined;
        var tokens: [64][16]u32 = undefined;
        if (windows.len > rows.len) return error.WindowTooWide;
        for (windows, 0..) |w, i| {
            const lane = try h.streams.get(w.stream);
            const n = try glue.windowTokens(w, lane.held[0..lane.held_n], lane.len, &tokens[i]);
            rows[i] = .{ .caches = &lane.caches, .pos = lane.len, .tokens = tokens[i][0..n], .shift = if (lane.vision) |v| v.layout.shift else 0 };
            h.order[i] = w.stream;
        }
        var reqs: [256]draw.Request = undefined;
        var drawn: [256]u32 = undefined;
        var total: usize = 0;
        for (windows) |w| {
            if (total + w.positions.len > reqs.len) return error.WindowTooWide;
            glue.requests(w, reqs[total..]);
            total += w.positions.len;
        }
        // the graph choice is rank 0's, and goes with the round
        const pick = try h.e.choose(rows[0..windows.len], null);
        try h.tp.begin(.verify, &.{ @backingInt(pick), @intCast(windows.len) });
        for (windows, rows[0..windows.len]) |w, r| {
            try h.tp.add(&.{ h.streams.map.get(w.stream).?.id, @intCast(r.tokens.len) });
            try h.tp.add(r.tokens);
        }
        try h.tp.finish();
        _ = try h.e.verify(rows[0..windows.len], reqs[0..total], &drawn);
        var at: usize = 0;
        for (windows, out, 0..) |w, *o, i| {
            @memcpy(o.sampled, drawn[at..][0..o.sampled.len]);
            const lane = h.streams.map.get(w.stream).?;
            @memcpy(o.drafts, if (w.held > 0) lane.held[0..w.held] else w.tokens);
            lane.held_n = 0;
            lane.pending = .{ .slot = i, .rows = w.rows() };
            at += w.rows();
        }
    }

    /// The head drafts `depth` from each stream's last kept row and its pending token, one head forward a step for all.
    pub fn draft(h: *Hip, requests: []const be.DraftRequest) !void {
        const head = h.head orelse return error.NoDraftHead;
        const m = h.e.model();
        var jobs: [max_jobs]mtp.Job = undefined;
        var chained: [max_jobs]*Lane = undefined;
        var n: usize = 0;
        // a shared round asks for drafts before its keep: the request names the kept rows
        for (requests) |r| try glue.keepFor(h, try h.streams.get(r.stream), r);
        try h.flush();
        for (requests) |r| {
            const lane = try h.streams.get(r.stream);
            if (r.position != lane.len + 1) {
                std.log.err("draft for {s} at {d}, the stream holds {d} slots (rows {any}, depth {d})", .{ r.stream.id, r.position, lane.len, r.rows, r.depth });
                return error.PositionMismatch;
            }
            const token: u32 = if (r.rows != null) r.follow[r.follow.len - 1] else try glue.firstToken(
                &h.streams.drawn,
                r,
            );
            lane.held_n = 0;
            if (r.depth == 0) continue;
            if (n == max_jobs) return error.WindowTooWide;
            // a chain ends after a draft the head gives under the confidence; the first drafts run whole
            const stop_under: f64 = if (r.rows != null) h.e.o.policy.mtp.confidence else 0.0;
            jobs[n] = .{
                .hidden = lane.hidden.base(),
                .token = token,
                .position = lane.len,
                .depth = r.depth,
                .stop_under = stop_under,
                .out = &lane.held,
            };
            chained[n] = lane;
            n += 1;
        }
        if (h.e.route_trace) |tr| tr.begin(n, true);
        const tap: ?hip.ops.RouteTap = if (h.e.route_trace) |tr| tr.tap() else null;
        try head.chainsTapped(&h.e.lib, h.e.stream, m, jobs[0..n], h.e.headGraphs(), tap);
        if (h.e.route_trace) |tr| try tr.flush(.mtp, n, n);
        var k: usize = 0;
        for (requests) |r| {
            if (r.depth == 0) continue;
            const lane = chained[k];
            lane.held_n = jobs[k].kept;
            k += 1;
            if (lane.held_n > r.depth or (lane.held_n < r.depth and r.rows == null)) return error.ShortChain;
        }
    }

    /// A drafter's tapped layers, told before any stream exists: their rings then come with every stream's caches.
    pub fn prepareFeatures(h: *Hip, taps: []const u32) !void {
        if (h.e.o.world != 1) return error.TapsUnderTensorParallel;
        // the taps the memory plan sized the rings for (native.zig sets them before sizing): kept as they are
        const t = &h.e.model().taps;
        if (taps.len > 0 and std.mem.eql(u32, taps, t.layers[0..t.n])) return;
        if (h.streams.map.count() != 0) return error.TapsAfterStreams;
        try h.e.setTaps(taps);
    }

    /// Rows [start, start + count) of a lane's tap ring (row = position % ring rows), as far as the ring holds them.
    pub fn features(h: *Hip, lane: *const Lane, taps: []const u32, start: u64, count: u32) !be.Features {
        const t = &h.e.model().taps;
        if (taps.len != t.n or !std.mem.eql(u32, taps, t.layers[0..t.n])) return error.TapsMismatch;
        const ring = lane.caches.tap orelse return error.NoTaps;
        // a verify's rows are in the ring before its keep: they count as written until the keep drops them
        const written = lane.len + if (lane.pending) |p| p.rows else 0;
        const end = start + count;
        // a resumed lane's ring holds zeros below its resume point: the snapshot keeps no tap rows
        if (count == 0 or start < lane.tapped_from or end > written) return error.RowsNotHeld;
        // the drafter reads a span's newest tap_window rows at most: those must not be overwritten yet
        if (@max(start, end -| engine_mod.tap_window) < written -| t.rows) return error.RowsNotHeld;
        const row_bytes = t.n * h.e.model().spec.hidden * 2;
        return .{ .buffer = ring.base(), .offset = start, .rows = count, .row_bytes = @intCast(row_bytes), .space = .device, .device = h.e.o.device, .dtype = if (h.e.act == .bf16) .bf16 else .f16 };
    }

    /// The stream's lane freed; the other ranks free theirs.
    pub fn release(h: *Hip, lane: *Lane) void {
        h.tp.release(lane.id) catch {};
        h.e.stream.synchronize() catch {};
        h.free(lane);
    }
};

test "Qwen HIP image begin receives the stream's original cancellation hook" {
    const Hook = struct {
        fn check(ptr: *anyopaque) bool {
            const stopped: *bool = @ptrCast(@alignCast(ptr));
            return stopped.*;
        }
    };
    var stopped = false;
    var stream = try lanes.Stream.init(std.testing.allocator, .{ .id = "vision-cancel", .prompt = &.{1}, .max_new = 1, .cancel_check = .{ .ptr = &stopped, .check = Hook.check } });
    defer stream.deinit(std.testing.allocator);
    var unavailable: Hip = undefined;
    const hook = unavailable.cancelOf(&stream) orelse return error.HookNotForwarded;
    try std.testing.expect(hook.ptr == @as(*anyopaque, &stopped));
    try std.testing.expect(hook.check == Hook.check);
    try serve.cancel.poll(hook);
    stopped = true;
    try std.testing.expectError(error.Cancelled, serve.cancel.poll(hook));
}

test "Qwen HIP facts price plain rounds for a copies-only engine" {
    var test_engine: Engine = undefined;
    test_engine.o = .{};
    test_engine.o.policy.mtp.drafts = 3;
    var view_: @import("../model/bridge.zig").Bridge = undefined;
    view_.model.act = .f16;
    test_engine.bridge = &view_;
    var head: mtp.Head = undefined;
    head.k.len = 96;
    head.v.len = 32;
    var h: Hip = undefined;
    h.e = &test_engine;
    h.head = null;
    h.costs = .{};
    h.costs.windows = 1;
    h.costs.window[0] = .{ .width = 1, .ms = 1 };
    const facts = h.facts();
    try std.testing.expect(facts.plain_guard);
    try std.testing.expect(facts.copy_guard);
    try std.testing.expect(!facts.mtp and !facts.speculate and !facts.draft_streams);
    try std.testing.expect(facts.draft_kv == null);
    h.head = &head;
    const with_head = h.facts();
    try std.testing.expect(with_head.mtp and with_head.copy_guard and with_head.shared_heads);
    h.costs = .{}; // a TP group, or timing failed: shared rounds take no head drafts
    try std.testing.expect(h.facts().mtp and !h.facts().shared_heads);
    h.costs.windows = 1;
    try std.testing.expectEqual(@as(@FieldType(lanes.Model, "draft_kv"), .{ .bytes = 128, .dtype = .f16, .scope = .rank }), with_head.draft_kv);
    test_engine.o.policy.mtp.drafts = 0;
    const disabled_head = h.facts();
    try std.testing.expect(!disabled_head.mtp and disabled_head.copy_guard);
    h.head = null;
    h.costs.windows = 0;
    try std.testing.expect(!h.facts().copy_guard);
}

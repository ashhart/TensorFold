//! The lane core's HIP backend for Flash Next: each stream its own caches, each window verified and kept exactly.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const Engine = @import("engine.zig").Engine;
const cache = @import("cache.zig");
const facts_mod = @import("facts.zig");
const forward = @import("forward.zig");
const head_mod = @import("head.zig");
const draft_batch = @import("draft_batch.zig");
const load = @import("load.zig");
const worker = @import("worker.zig");
const snapshot = @import("snapshot.zig");
const states = @import("lanes_states.zig");
const lanes_taps = @import("lanes_taps.zig");
const ngram = @import("ngram.zig");
const tree = @import("tree.zig");
const pc = @import("engine_api").prompt_cache;

const be = lanes.backend;
const draw = serve.draw;

/// Drawn tokens a handle names, newest last.
pub const ring = 1024;
/// The kept states' bounce buffer: one copy's chunk of a state.
const bounce_bytes = 32 << 20;
/// Drafts the head holds for a stream at most.
pub const max_depth = cache.max_window - 1;
pub const Fill = struct {
    at: usize,
    stops: [16]u32 = undefined,
    count: usize = 0,
    next: usize = 0,
};

/// A kept row inside a prompt chunk (forward.Mark): its position, the n-gram history there and its side buffer.
pub const Marked = struct { at: usize, history: [2]i64, side: u64 };

pub const Lane = struct {
    caches: cache.Caches,
    /// The head's caches (none on a rank that does not draft).
    head: ?cache.Caches,
    /// The residual streams of the last forward's rows: the head's input.
    streams: hip.DeviceBuffer,
    held: [max_depth]u32 = undefined,
    held_n: usize = 0,
    /// The prompt pass: the row it reached and the cuts where the prompt cache keeps a state (null once it is in).
    fill: ?Fill = null,
    /// The last verify's tokens until its keep (with tree parents when verified as a tree).
    pending: ?struct { tokens: [cache.max_window]u32, parents: [cache.max_window]i32 = @splat(-1), rows: usize, is_tree: bool = false } = null,
    first_row: ?[]u16 = null,
    id: u32 = 0,
    /// First position recorded in `caches.tap` (the prompt-cache resume point, or 0 for a fresh lane).
    tapped_from: usize = 0,
    /// Exclusive end of the highest slot in `caches.tap` (survives non-prefix tree keeps until next verify).
    tapped_end: usize = 0,
};

pub const Fx = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    streams: usize,
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, *Lane) = .empty,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    /// Tensor parallelism: the other ranks get every step first (worker.zig).
    link: ?hip.collective.Link = null,
    msg: std.ArrayList(u32) = .empty,
    next_id: u32 = 0,
    /// A one a stream for every row the head takes at once (a prompt chunk), and the draft vocabulary's token ids.
    ones: hip.DeviceBuffer,
    draft_ids: []u32,
    drafts: u32,
    /// The kept prompt states (null: no reuse), and the slot the next one takes on every rank.
    store: ?pc.Store = null,
    next_slot: u32 = 0,
    /// The kept row inside the prompt chunk being saved (forward.Mark): its position, n-gram history and side buffer.
    marked: ?Marked = null,
    /// The last prompt chunk's keeps, saved as the next step begins: its first token goes out first.
    keeps: ?states.Keeps = null,
    /// Pinned host memory the kept states' copies pass through (snapshot.Copy), made with the store.
    bounce: ?hip.HostBuffer = null,

    pub fn init(gpa: std.mem.Allocator, e: *Engine, streams: usize) !*Fx {
        const f = try gpa.create(Fx);
        errdefer gpa.destroy(f);
        const n = @max(e.o.chunk, cache.max_window * streams) * e.cfg.hc_count;
        const one: u16 = if (e.act == .f16) 0x3c00 else 0x3f80;
        const host = try gpa.alloc(u16, n);
        defer gpa.free(host);
        @memset(host, one);
        f.* = .{
            .gpa = gpa,
            .e = e,
            .streams = streams,
            .ones = try hip.DeviceBuffer.fromHost(&e.driver, std.mem.sliceAsBytes(host)),
            .draft_ids = &.{},
            .drafts = if (e.weights.model.taps.n > 0) 0 else facts_mod.capDrafts(e.o.policy.mtp.drafts),
        };
        errdefer f.ones.free();
        if (e.weights.model.mtp) |h| if (e.weights.model.taps.n == 0) {
            f.draft_ids = try @import("draft_head.zig").headIds(gpa, h.draft.n, h.dims.vocab);
        };
        return f;
    }

    pub fn deinit(f: *Fx) void {
        f.keeps = null;
        if (f.store) |*st| st.deinit();
        if (f.bounce) |*b| b.free();
        if (f.link != null) f.send(&.{@backingInt(worker.Op.stop)}) catch {};
        f.e.stream.synchronize() catch {};
        var it = f.lanes.valueIterator();
        while (it.next()) |l| f.free(l.*);
        f.lanes.deinit(f.gpa);
        f.msg.deinit(f.gpa);
        f.ones.free();
        f.gpa.free(f.draft_ids);
        f.gpa.destroy(f);
    }

    pub fn withLink(f: *Fx, link: hip.collective.Link) void {
        f.link = link;
    }

    /// Keep prompt states in `budget` host bytes on the prompt kernels' 64-row grid, each a token past its rows.
    pub fn keepPrompts(f: *Fx, budget: u64) void {
        if (budget == 0) return;
        f.bounce = hip.HostBuffer.alloc(&f.e.driver, bounce_bytes) catch null; // none: the copies pin their pages
        f.store = pc.Store.init(
            f.gpa,
            .{
                .ptr = f,
                .vtable = &.{ .bytes = states.bytes, .save = states.save, .restore = states.restore, .drop = states.drop },
            },
            .{ .lookahead = 1, .planned = true, .grid = 64 },
            budget,
        );
    }

    /// The offered store LaneHost uses for cross-request waiting, lookup and reports.
    pub fn promptCache(f: *Fx) ?*pc.Store {
        return if (f.store) |*st| st else null;
    }

    /// How the kept states are copied: through the bounce buffer when there is one.
    pub fn copy(f: *Fx) snapshot.Copy {
        return .{ .d = &f.e.driver, .bounce = if (f.bounce) |b| b.bytes else &.{} };
    }

    pub fn send(f: *Fx, words: []const u32) !void {
        if (f.e.stopped) return error.GroupStopped;
        if (f.link) |l| try l.send(words);
    }

    pub fn backend(f: *Fx) be.Backend {
        return .{ .ptr = f, .first_before_draft = true, .vtable = &.{
            .prefill = prefillFn,
            .prefill_step = prefillStepFn,
            .first = firstFn,
            .first_masked = firstMaskedFn,
            .held = heldTokensFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .grow = @import("kv_pages.zig").grow,
            .keep = keepFn,
            .draft = draftFn,
            .tree = heldFn,
            .release = releaseFn,
            .prepare_features = prepareFeaturesFn,
            .features = featuresFn,
        } };
    }

    pub fn facts(f: *const Fx) lanes.Model {
        const e = f.e;
        const drafting = e.weights.model.mtp != null and f.drafts > 0;
        var facts_ = facts_mod.factsFor(cache.max_window, f.streams, drafting, f.drafts);
        if (drafting) {
            const layout = cache.Layout.of(e.weights.model.mtp.?.dims, &.{false}, e.o.capacity, e.act);
            facts_.draft_kv = .{ .bytes = 2 * layout.kv_bytes, .dtype = if (e.act == .bf16) .bf16 else .f16, .scope = .stream_limit };
        }
        return facts_;
    }

    /// Kept row `i`'s side buffer (forward.Mark): its part of the window snapshots, free while a prompt fills, or null.
    fn sideBuffer(c: *const cache.Caches, i: usize) ?u64 {
        const at = i * std.mem.alignForward(usize, c.layout.restBytes(), 256);
        return if (at + c.layout.restBytes() <= c.window.len) c.window.base() + at else null;
    }

    fn free(f: *Fx, l: *Lane) void {
        f.e.stream.synchronize() catch {};
        if (f.e.tail) |*t| t.clear();
        f.e.unlease(l.caches);
        if (l.head) |*h| h.deinit(f.gpa);
        l.streams.free();
        if (l.first_row) |row| f.gpa.free(row);
        f.gpa.destroy(l);
    }

    pub fn of(ptr: *anyopaque) *Fx {
        const f: *Fx = @ptrCast(@alignCast(ptr));
        serve.backend.bind(&f.e.ctx);
        return f;
    }

    fn take(f: *Fx, token: u32) u64 {
        const at = f.next;
        f.drawn[at % ring] = token;
        f.next += 1;
        return at;
    }

    fn sampling(s: *const lanes.Stream) ?lanes.Sampling {
        return s.sampling;
    }

    /// The pending window's first `rows` rows kept; the other ranks keep the same.
    pub fn mark(f: *Fx, lane: *Lane, rows: usize) !void {
        const p = lane.pending orelse return;
        if (f.link != null) try f.send(&.{ @backingInt(worker.Op.keep), lane.id, @intCast(rows), @intCast(p.rows) });
        try f.e.keepWindow(&lane.caches, p.tokens[0..p.rows], rows);
        lane.pending = null;
    }

    /// Whether a stream other than `mine` is past its prompt: a prompt's chunks then hold its rounds back.
    fn decoding(f: *const Fx, mine: *const Lane) bool {
        var it = f.lanes.valueIterator();
        while (it.next()) |l| if (l.* != mine and l.*.fill == null) return true;
        return false;
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        while (!try prefillStepFn(ptr, s, 0)) {} // whole prompts: the 512-row cap would cut where this driver never does
    }

    /// Whether a stream other than `s` holds cache slot `slot`.
    fn slotBusy(f: *const Fx, slot: u32, s: *const lanes.Stream) bool {
        var it = f.lanes.iterator();
        while (it.next()) |kv| if (kv.key_ptr.* != s and kv.value_ptr.*.caches.id == slot) return true;
        return false;
    }

    fn begin(f: *Fx, s: *lanes.Stream) !*Lane {
        const prompt = s.prompt();
        const total = prompt.len + s.max_new + cache.max_window + 1;
        if (prompt.len == 0 or total > f.e.o.capacity) return error.PromptTooLong;
        for (prompt) |t| if (t >= f.e.cfg.vocab) return error.InvalidToken; // before the other ranks hear the prompt
        const gop = try f.lanes.getOrPut(f.gpa, s);
        if (gop.found_existing) f.free(gop.value_ptr.*);
        errdefer f.lanes.removeByPtr(gop.key_ptr);
        const e = f.e;
        const m = &e.weights.model;
        var slot: u32 = 0;
        while (f.slotBusy(slot, gop.key_ptr.*)) slot += 1;
        const caches = try e.lease(slot);
        errdefer e.unlease(caches);
        if (caches.paged) |pg| try pg.admit(total, prompt.len); // LaneMemory: the request waits for pages
        var head: ?cache.Caches = if (m.taps.n == 0) if (m.mtp) |*h| try head_mod.cachesWith(
            f.gpa,
            &e.driver,
            &e.lib,
            e.stream,
            h,
            total,
            e.act,
            e.eos,
            e.o.policy.kv == .host,
        ) else null else null;
        errdefer if (head) |*h| h.deinit(f.gpa);
        var streams = try hip.DeviceBuffer.alloc(&e.driver, cache.max_window * m.dims.wide() * m.act.size());
        errdefer streams.free();
        const lane = try f.gpa.create(Lane);
        lane.* = .{ .caches = caches, .head = head, .streams = streams, .fill = .{ .at = 0 }, .id = f.next_id };
        f.next_id += 1;
        gop.value_ptr.* = lane;
        if (f.link != null) try f.send(&.{ @backingInt(worker.Op.begin), lane.id, slot });
        const fill = &lane.fill.?;
        fill.count = @min(s.reuse.marks.len, fill.stops.len);
        for (s.reuse.marks[0..fill.count], 0..) |mk, i| fill.stops[i] = mk;
        if (s.reuse.saved) |saved| {
            const kept: *snapshot.Saved = @ptrCast(@alignCast(saved));
            if (kept.at != s.reuse.at or kept.at == 0 or kept.at >= prompt.len) {
                s.reuse_failed = true;
            } else {
                states.restore(f, s, saved) catch |err| switch (err) {
                    error.RestoreRefused, error.SnapshotTooLong, error.UnknownSnapshot => {
                        s.reuse_failed = true;
                        s.reuse_error = err;
                    },
                    else => return err,
                };
                if (!s.reuse_failed) fill.at = kept.at;
            }
        }
        lane.tapped_from = fill.at;
        lane.tapped_end = fill.at;
        s.cached = @intCast(fill.at);
        return lane;
    }

    /// One prompt chunk on the 64-row grid; the head absorbs its rows; the last draws the first token. `_: u32`.
    fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, _: u32) anyerror!bool {
        const f = of(ptr);
        states.settle(f);
        if (s.isCancelled()) return error.Cancelled;
        const lane = if (f.lanes.get(s)) |l| (if (l.fill != null) l else try f.begin(s)) else try f.begin(s);
        const e = f.e;
        const m = &e.weights.model;
        const prompt = s.prompt();
        const fill = &lane.fill.?;
        const at = fill.at;
        const stop: usize = if (fill.next < fill.count) fill.stops[fill.next] else prompt.len;
        // the idle chunk alone, the shorter one while other streams decode between chunks (both on the 64-row grid)
        const chunk: usize = if (f.decoding(lane)) e.o.policy.fill_rows else e.o.chunk;
        var to = @min(stop, at + chunk);
        // the chunk goes on through each kept row its side buffers hold, writing the row's state aside (the same bytes)
        var marks: [cache.max_window]forward.Mark = undefined;
        var held: [cache.max_window]Marked = undefined;
        var n_marks: usize = 0;
        var taken = fill.next; // the stops the chunk's marks take, a duplicate's too
        if (to == stop and stop > at and stop < prompt.len and f.link == null and f.store != null) {
            const end = @min(prompt.len, at + chunk);
            var j = fill.next;
            while (j < fill.count and fill.stops[j] < end and n_marks < marks.len) : (j += 1) {
                const row = fill.stops[j];
                if (n_marks > 0 and row <= held[n_marks - 1].at) continue; // a duplicate: kept once
                const side = sideBuffer(&lane.caches, n_marks) orelse break;
                marks[n_marks] = .{ .row = row - at, .side = side };
                held[n_marks] = .{ .at = row, .history = ngram.after(lane.caches.history, prompt[at..row]), .side = side };
                n_marks += 1;
            }
            taken = j;
            to = if (j < fill.count and fill.stops[j] < end) fill.stops[j] else end;
        }
        defer f.marked = null; // a failed chunk's too
        const last = to == prompt.len;
        if (f.link != null) {
            f.msg.clearRetainingCapacity();
            try f.msg.appendSlice(f.gpa, &.{ @backingInt(worker.Op.fill), lane.id, @intFromBool(last), @intCast(to - at) });
            try f.msg.appendSlice(f.gpa, prompt[at..to]);
            try f.send(f.msg.items);
        }
        const out = try e.promptMarked(&lane.caches, prompt[at..to], marks[0..n_marks]);
        lane.tapped_end = to;
        const rows = to - at;
        const row_bytes = m.dims.wide() * m.act.size();
        if (lane.head) |*hc| {
            // the head's keys for every prompt row with a next token (the last waits for the first draw)
            const n = if (last) rows - 1 else rows;
            if (n > 0) {
                const seg = [_]forward.Seg{.{ .c = hc, .tokens = prompt[at + 1 ..][0..n], .pos = at }};
                _ = try head_mod.run(e.ops(&e.arena), true, m, &e.host, &seg, out.streams, f.ones);
            }
        }
        fill.at = to;
        fill.next = taken;
        const live = fill.next < fill.count and to == fill.stops[fill.next];
        if (live) fill.next += 1;
        f.keeps = .{ .lane = lane, .s = s, .marks = held, .n = n_marks, .live = if (live) to else null };
        if (!last or f.link != null) states.settle(f); // the other ranks take each keep in step order
        if (!last) return false;
        try hip.raw.copy(lane.streams, 0, out.streams.ptr + (rows - 1) * row_bytes, row_bytes, e.stream.handle);
        if (s.grammar != null and lane.first_row == null) lane.first_row = try f.gpa.alloc(u16, e.cfg.vocab);
        const o = e.ops(&e.arena);
        const logits = try e.logits(o, forward.at(out.mixed, (rows - 1) * m.dims.hidden), 1);
        var token: [1]u32 = undefined;
        try e.drawer.draw(
            o,
            e.stream,
            logits,
            &.{.{
                .sampling = sampling(s),
                .position = prompt.len,
                .keep = if (s.grammar != null) lane.first_row else null,
            }},
            &token,
            false,
        );
        _ = f.take(token[0]);
        lane.fill = null;
        return true;
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const f = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        return f.next - 1;
    }

    fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, bits: []const u32) anyerror!u64 {
        const f = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        const lane = f.lanes.get(s) orelse return error.UnknownStream;
        const kept = lane.first_row orelse return error.StructuresUnsupported;
        const row = try f.gpa.dupe(u16, kept);
        defer f.gpa.free(row);
        return f.take(try f.e.drawer.drawHost(row, .{ .sampling = sampling(s), .position = position, .mask = bits }));
    }

    fn heldTokensFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!void {
        const lane = of(ptr).lanes.get(s) orelse return error.UnknownStream;
        if (out.len > lane.held_n) return error.NoHeldDrafts;
        @memcpy(out, lane.held[0..out.len]);
    }

    fn queueFn(_: *anyopaque, _: *lanes.Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const f = of(ptr);
        if (handle >= f.next or f.next - handle > ring) return error.NoSuchToken;
        return f.drawn[handle % ring];
    }

    /// Every window in one forward, each from its stream's kept length; every row drawn at its position.
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const f = of(ptr);
        states.settle(f);
        const e = f.e;
        const m = &e.weights.model;
        if (windows.len > forward.max_segs) return error.WindowTooWide;
        var tokens: [forward.max_segs][cache.max_window]u32 = undefined;
        var segs: [forward.max_segs]forward.Seg = undefined;
        var total: usize = 0;
        var any_tree = false;
        if (f.link != null) {
            f.msg.clearRetainingCapacity();
            try f.msg.appendSlice(f.gpa, &.{ @backingInt(worker.Op.verify), @intCast(windows.len), 0 });
        }
        for (windows, 0..) |w, i| {
            if (w.parents != null) {
                if (f.link != null) return error.TreesNotBuilt;
                any_tree = true;
            }
            const lane = f.lanes.get(w.stream) orelse return error.UnknownStream;
            if (lane.pending) |p| {
                if (p.is_tree) {
                    var lin: [cache.max_window]u32 = undefined;
                    for (0..p.rows) |r| {
                        if (p.parents[r] != @as(i32, @intCast(r)) - 1) return error.BadKeep;
                        lin[r] = @intCast(r);
                    }
                    if (f.e.tail) |*t| t.clear();
                    try tree.keepTree(f.e, &lane.caches, p.tokens[0..p.rows], lin[0..p.rows], true);
                    lane.pending = null;
                } else try f.mark(lane, p.rows);
            }
            const n = w.rows();
            if (n > cache.max_window) return error.WindowTooWide;
            if (w.held > lane.held_n or (w.held > 0 and w.tokens.len > 0)) return error.NoHeldDrafts;
            tokens[i][0] = w.pending;
            if (w.held > 0) @memcpy(tokens[i][1..n], lane.held[0..w.held]) else @memcpy(tokens[i][1..n], w.tokens);
            const len = lane.caches.len;
            if (w.parents) |ps| {
                var tab: [cache.max_window][tree.stride]i32 = undefined;
                try tree.buildTable(ps, n, &tab);
                if (w.positions.len != n) return error.PositionMismatch;
                for (w.positions, 0..) |p, r| if (p != len + 1 + @as(usize, @intCast(tab[r][1]))) return error.PositionMismatch;
            } else {
                for (w.positions, 0..) |p, r| if (p != len + 1 + r) return error.PositionMismatch;
            }
            segs[i] = .{ .c = &lane.caches, .tokens = tokens[i][0..n], .pos = len, .parents = w.parents };
            total += n;
            if (f.link != null) {
                try f.msg.appendSlice(f.gpa, &.{ lane.id, @intCast(n) });
                try f.msg.appendSlice(f.gpa, tokens[i][0..n]);
            }
        }
        if (total > e.drawer.rows) return error.WindowTooWide;
        var reqs: [forward.max_segs * cache.max_window]draw.Request = undefined;
        var drawn: [forward.max_segs * cache.max_window]u32 = undefined;
        var off: usize = 0;
        for (windows) |w| {
            const n = w.rows();
            const words = if (w.masks.len > 0) w.masks.len / n else 0;
            for (w.positions, 0..) |p, r| reqs[off + r] = .{
                .sampling = sampling(w.stream),
                .position = p,
                .mask = w.masks[r * words ..][0..words],
            };
            off += n;
        }
        @import("head_screen.zig").stageK(e, reqs[0..total]);
        const pick = try e.choose(segs[0..windows.len]);
        if (f.link != null) {
            const screen_bit: u32 = if (e.weights.model.head_screen != null and e.drawer.greedy_round and !e.drawer.full_round) 0x100 else 0;
            f.msg.items[2] = @as(u32, @backingInt(pick)) | screen_bit;
            try f.send(f.msg.items);
        }
        const done = try e.round(segs[0..windows.len], pick);
        if (e.tail == null) {
            const fw = done.out;
            const row_bytes = m.dims.wide() * m.act.size();
            var copy_off: usize = 0;
            for (windows) |w| {
                const lane = f.lanes.get(w.stream).?;
                try hip.raw.copy(lane.streams, 0, fw.streams.ptr + copy_off * row_bytes, w.rows() * row_bytes, e.stream.handle);
                copy_off += w.rows();
            }
        }
        const o = e.ops(&e.arena);
        const logits = try @import("head_screen.zig").resolveFull(e, o, done.out.mixed, done.logits, reqs[0..total]);
        const screen_arg = e.drawer.screen_argmaxed;
        const tail_arg = !screen_arg and e.tail != null and draw.needsArgmax(reqs[0..total]);
        if (e.tail != null) try @import("tail.zig").verify(f, windows, done, tail_arg);
        try e.drawer.draw(o, e.stream, logits, reqs[0..total], drawn[0..total], screen_arg or tail_arg);
        @import("tail.zig").afterRead(e);
        off = 0;
        for (windows, out, 0..) |w, *v, i| {
            const n = w.rows();
            const lane = f.lanes.get(w.stream).?;
            @memcpy(v.sampled[0..n], drawn[off..][0..n]);
            @memcpy(v.drafts, if (w.held > 0) lane.held[0..w.held] else w.tokens);
            lane.held_n = 0;
            var ps: [cache.max_window]i32 = @splat(-1);
            if (w.parents) |wp| {
                @memcpy(ps[0..n], wp);
            } else for (0..n) |r| ps[r] = @as(i32, @intCast(r)) - 1;
            lane.pending = .{ .tokens = tokens[i], .parents = ps, .rows = n, .is_tree = any_tree };
            lane.tapped_end = lane.caches.len + n;
            off += n;
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const f = of(ptr);
        states.settle(f);
        var items: [forward.max_segs]@import("anchor.zig").KeepItem = undefined;
        var kept_lanes: [forward.max_segs]*Lane = undefined;
        var n: usize = 0;
        for (windows, paths) |w, path| {
            const lane = f.lanes.get(w.stream) orelse return error.UnknownStream;
            const p = lane.pending orelse continue;
            const is_prefix = try tree.validatePath(if (p.is_tree) p.parents[0..p.rows] else null, p.rows, path);
            if (p.is_tree or !is_prefix) {
                if (f.link != null) return error.TreesNotBuilt;
                if (f.e.tail) |*t| t.clear();
                try f.e.flushPending(&lane.caches);
                try tree.keepTree(f.e, &lane.caches, p.tokens[0..p.rows], path, is_prefix);
                lane.pending = null;
            } else {
                if (f.link != null) try f.send(&.{ @backingInt(worker.Op.keep), lane.id, @intCast(path.len), @intCast(p.rows) });
                items[n] = .{ .caches = &lane.caches, .tokens = p.tokens[0..p.rows], .kept = path.len };
                kept_lanes[n] = lane;
                n += 1;
            }
        }
        if (n > 0) try f.e.keepWindows(items[0..n]);
        for (kept_lanes[0..n]) |lane| lane.pending = null;
    }

    /// The head absorbs each stream's kept rows (residual streams and the token after each), then chains its drafts.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const f = of(ptr);
        states.settle(f);
        try draft_batch.draft(f, requests);
    }

    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, _: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const lane = of(ptr).lanes.get(s) orelse return error.UnknownStream;
        return .{ .count = @intCast(lane.held_n) };
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const f = of(ptr);
        states.settle(f);
        const kv = f.lanes.fetchRemove(s) orelse return;
        if (f.link != null) f.send(&.{ @backingInt(worker.Op.release), kv.value.id }) catch {};
        f.free(kv.value);
    }

    fn prepareFeaturesFn(ptr: *anyopaque, taps: []const u32) anyerror!void {
        try lanes_taps.prepareFeatures(of(ptr), taps);
    }

    fn featuresFn(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        const f = of(ptr);
        const lane = f.lanes.get(s) orelse return error.UnknownStream;
        return lanes_taps.features(f, lane, taps, start, count);
    }
};

test "Flash Next HIP offers its real prompt store to LaneHost only when reuse is enabled" {
    var f: Fx = .{ .gpa = std.testing.allocator, .e = undefined, .streams = 1, .ones = undefined, .draft_ids = &.{}, .drafts = 0 };
    try std.testing.expect(f.promptCache() == null);
    f.store = pc.Store.init(f.gpa, .{ .ptr = &f, .vtable = &.{ .bytes = states.bytes, .save = states.save, .restore = states.restore, .drop = states.drop } }, .{ .lookahead = 1, .planned = true, .grid = 64 }, 1 << 20);
    defer if (f.store) |*st| st.deinit();
    const offered = f.promptCache().?;
    if (f.store) |*st| try std.testing.expectEqual(st, offered) else return error.ExpectedPromptStore;
    var saved: u8 = 0;
    try std.testing.expectError(error.NoStream, states.save(&f, null, 64));
    try std.testing.expectError(error.NoStream, states.restore(&f, null, &saved));
}

//! Ling-3.1-flash's CUDA lane backend (as GLM's cuda_lanes.zig, one process): a slot per stream, shared verify.
const std = @import("std");
const lanes = @import("lanes");
const engine = @import("engine.zig");
const shared_depth = @import("shared_depth.zig");

const be = lanes.backend;
const Engine = engine.Engine;

/// First tokens a handle names.
const ring = 1024;

/// The widest verify window: the pending token and 15 drafts (the MTP layer's, or copies from the context).
pub const max_rows = engine.window_rows;

/// A window's ms by rows until the round loop times its own: a fixed cost, plus one for each row past the first.
const window_costs = costs: {
    var c: [max_rows]lanes.config.Cost = undefined;
    for (&c, 1..) |*x, w| x.* = .{ .width = w, .ms = 41.5 + 18.0 * @as(f64, @floatFromInt(w - 1)) };
    break :costs c;
};

/// A shared forward's ms by its rows, until measured: the one-row forward, then each row's experts and attention.
const shared_costs = costs: {
    var c: [engine.shared_rows]lanes.config.Cost = undefined;
    for (&c, 1..) |*x, w| x.* = .{ .width = w, .ms = 41.5 + 9.0 * @as(f64, @floatFromInt(w - 1)) };
    break :costs c;
};

/// A stream's place: its sequence's slot, the rows its last verify left uncommitted, where its prompt pass stands.
const Lane = struct {
    slot: u32,
    pending_rows: ?usize = null,
    fill: ?usize = null, // a prompt pass going a chunk at a time: where its next chunk starts
    held: [engine.max_drafts]u32 = undefined, // the MTP layer's drafts for the next window
    held_n: usize = 0,
    used: usize = 0, // held drafts the last window verified
    kept: [engine.max_drafts + 1][engine.max_drafts + 1]u32 = @splat(@splat(0)), // windows by drafts, then by kept
    ms: [2][max_rows + 1]Ms = @splat(@splat(.{})), // TIMING: solo verifies by rows, draft calls by depth
};

const Ms = struct { n: u32 = 0, ns: u64 = 0 };

/// A free slot as `slotFor` weighs it: whether a kept state needs its rows, when a stream last took it.
const Free = struct { slot: u32, needed: bool, claimed: u64 };

/// The first free slot no kept state needs, else the one taken longest ago (`free` is in slot order, not empty).
fn pick(free: []const Free) u32 {
    var best = free[0];
    for (free[1..]) |f| {
        if (best.needed and !f.needed) best = f else if (best.needed == f.needed and f.claimed < best.claimed) best = f;
    }
    return best.slot;
}

test "a new stream takes a slot no kept state needs, else the one taken longest ago" {
    const a = [_]Free{ .{ .slot = 0, .needed = true, .claimed = 5 }, .{ .slot = 3, .needed = false, .claimed = 9 } };
    try std.testing.expectEqual(@as(u32, 3), pick(&a));
    const b = [_]Free{ .{ .slot = 1, .needed = true, .claimed = 7 }, .{ .slot = 2, .needed = true, .claimed = 4 } };
    try std.testing.expectEqual(@as(u32, 2), pick(&b));
    const c = [_]Free{ .{ .slot = 4, .needed = false, .claimed = 0 }, .{ .slot = 6, .needed = false, .claimed = 0 } };
    try std.testing.expectEqual(@as(u32, 4), pick(&c));
}

fn now() u64 {
    return @intCast(std.Io.Clock.awake.now(std.Options.debug_io).nanoseconds);
}

pub const Lanes = struct {
    e: *Engine,
    whole: bool = false, // prompt passes run whole: no other stream's round between chunks (checks compare)
    drafts: u32 = 0, // the MTP layer's chain a round at most (--mtp-drafts); 0: no draft head
    shared: u64 = 0, // forwards that held several streams' windows (checks read it)
    slot_rows: bool = true, // a new stream's slot weighs kept rows (slotFor); the slot check turns it off
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, Lane) = .empty,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    round: shared_depth.Rounds = .{}, // shared rounds' times and kept drafts by depth

    pub fn deinit(self: *Lanes) void {
        self.lanes.deinit(self.e.gpa);
    }

    pub fn backend(self: *Lanes) be.Backend {
        return .{ .ptr = self, .vtable = if (self.whole) &whole_vt else &steps_vt };
    }

    const whole_vt: be.Backend.VTable = .{
        .prefill = prefillFn,
        .first = firstFn,
        .queue = queueFn,
        .read = readFn,
        .verify = verifyFn,
        .keep = keepFn,
        .draft = draftFn,
        .release = releaseFn,
        .shared_depths = sharedDepthsFn,
    };
    const steps_vt: be.Backend.VTable = vt: {
        var v = whole_vt;
        v.prefill_step = prefillStepFn;
        break :vt v;
    };

    /// Round loop facts: exact windows of max_rows, several streams' windows in one forward; the MTP layer's chain.
    pub fn facts(self: *const Lanes) lanes.Model {
        const mtp = self.drafts > 0;
        return .{
            .exact_width = max_rows,
            .gpu_tokens = false,
            .mtp = mtp,
            .speculate = mtp,
            .drafts = @max(1, self.drafts),
            .window_costs = if (mtp) &window_costs else &.{},
            .mtp_step_ms = if (mtp) 2.2 else 0, // a chained step: the layer, its norm and the head's half, then a draw
            .shared_heads = mtp, // every stream of a shared round drafts, in one pass for them all
            .draft_step_ms = if (mtp) 0.6 else 0, // a further stream in the shared pass: its head row, its block
            .shared_costs = if (mtp) &shared_costs else &.{},
            .plain_guard = mtp, // a lone stream drafts as deep as its own rounds pay for; shared rounds: sharedDepthsFn
            .speculate_early = false,
            .hidden_rows = true,
            .batch_rows = engine.shared_rows,
            .max_streams = engine.max_shared,
        };
    }

    fn of(ptr: *anyopaque) *Lanes {
        return @ptrCast(@alignCast(ptr));
    }

    fn take(self: *Lanes, token: u32) u64 {
        const h = self.next;
        self.drawn[h % ring] = token;
        self.next += 1;
        return h;
    }

    fn taken(self: *const Lanes, slot: u32) bool {
        var it = self.lanes.valueIterator();
        while (it.next()) |l| if (l.slot == slot) return true;
        return false;
    }

    /// The lowest slot no stream holds.
    fn freeSlot(self: *const Lanes) u32 {
        var slot: u32 = 0;
        while (self.taken(slot)) slot += 1;
        return slot;
    }

    /// A new stream's slot: its kept state's slot when free, else a free slot no kept state needs, else the oldest.
    fn slotFor(self: *const Lanes, s: *const lanes.Stream) u32 {
        const lowest = self.freeSlot();
        if (!self.slot_rows) return lowest;
        if (s.reuse.saved) |saved| {
            const k: *const engine.Kept = @ptrCast(@alignCast(saved));
            if (self.e.rowsSlot(k.id)) |want| if (!self.taken(want)) return want;
        }
        const made: u32 = @intCast(@max(self.e.seqs.items.len, lowest + 1));
        var free: [64]Free = undefined; // more free slots than this: the rest are not weighed
        var n: usize = 0;
        for (0..made) |i| {
            const slot: u32 = @intCast(i);
            if (self.taken(slot) or n == free.len) continue;
            free[n] = .{ .slot = slot, .needed = self.e.slotNeeded(slot), .claimed = self.e.claimedAt(slot) };
            n += 1;
        }
        return if (n == 0) lowest else pick(free[0..n]);
    }

    /// The stream's lane; a new one takes `slotFor`'s slot, chosen before the map holds its (unset) entry.
    pub fn claim(self: *Lanes, gpa: std.mem.Allocator, s: *const lanes.Stream) !*Lane {
        if (self.lanes.getPtr(s)) |l| return l;
        const slot = self.slotFor(s);
        try self.lanes.put(gpa, s, .{ .slot = slot });
        return self.lanes.getPtr(s).?;
    }

    /// The stream's lane claimed and its sequence bound; a new lane is dropped if its sequence cannot be made.
    pub fn seat(self: *Lanes, s: *const lanes.Stream) !*Lane {
        const known = self.lanes.contains(s);
        const l = try self.claim(self.e.gpa, s);
        self.e.bind(l.slot) catch |err| {
            if (!known) _ = self.lanes.remove(s); // so the release after a failed admission names no unmade slot
            return err;
        };
        if (!known) self.e.cur.claimed = self.next + 1; // draws so far: a clock that only moves on
        return l;
    }

    /// The stream's sequence bound, its last verify committed (`kept` rows, else all of them).
    fn bind(self: *Lanes, s: *const lanes.Stream, kept: ?usize) !*Lane {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        try self.e.bind(l.slot);
        if (l.pending_rows) |rows| {
            const k = kept orelse rows;
            if (l.used > 0) l.kept[l.used][@min(k - 1, l.used)] += 1;
            if (l.used > 0) self.round.keep(l.used, @min(k - 1, l.used));
            try self.e.keep(k);
        }
        l.pending_rows = null;
        l.used = 0;
        return l;
    }

    fn cancelled(ptr: ?*anyopaque) bool {
        return @as(*lanes.Stream, @ptrCast(@alignCast(ptr.?))).isCancelled();
    }

    fn cancelOf(s: *lanes.Stream) engine.Cancel {
        return .{ .ptr = s, .check = cancelled };
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const self = of(ptr);
        self.round.at = null; // a prompt pass is no part of a round's time
        const from = try self.opening(s);
        _ = self.take(try self.e.prefill(s.prompt(), from, cancelOf(s), marksOf(s)));
    }

    /// One chunk of the stream's prompt pass (fillOne runs other rounds between); true once the first token is drawn.
    fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, cap: u32) anyerror!bool {
        _ = cap; // chunks follow the engine's own prompt plan (chunk_invariant stays false)
        const self = of(ptr);
        self.round.at = null;
        const going: ?usize = if (self.lanes.getPtr(s)) |l| l.fill else null;
        const at = going orelse try self.e.prefillStart(s.prompt().len, try self.opening(s));
        const l = self.lanes.getPtr(s).?;
        try self.e.bind(l.slot);
        errdefer l.fill = null;
        const step = try self.e.prefillChunk(s.prompt(), at, cancelOf(s), marksOf(s));
        if (step.first) |first| {
            _ = self.take(first);
            l.fill = null;
            return true;
        }
        l.fill = step.at;
        return false;
    }

    /// A prompt pass begins: the stream's slot bound and its sequence fresh; where the pass resumes (a kept state).
    fn opening(self: *Lanes, s: *lanes.Stream) !?engine.Resume {
        const ids = s.prompt();
        if (ids.len + s.max_new + max_rows >= self.e.capacity) return error.PromptTooLong;
        const l = try self.seat(s);
        l.pending_rows = null;
        l.fill = null;
        l.held_n = 0;
        try self.e.begin(s.sampling);
        s.cached = 0;
        if (s.images.len > 0) { // the tower's rows and the prompt's 3D positions; no kept state holds them
            try @import("pictures.zig").begin(self.e, @backingInt(@import("tp.zig").Kind.vision), ids, s.images);
            return null;
        }
        return self.resumeFrom(s, ids.len);
    }

    fn marksOf(s: *lanes.Stream) ?engine.Marks {
        return if (s.reuse.marks.len == 0 or s.images.len > 0) null else .{ .at = s.reuse.marks, .ctx = s, .call = keptAt };
    }

    /// The stream's kept state, where its prompt pass starts (null: none, or no longer held).
    fn resumeFrom(self: *Lanes, s: *lanes.Stream, len: usize) ?engine.Resume {
        const saved = s.reuse.saved orelse return null;
        const k: *const engine.Kept = @ptrCast(@alignCast(saved));
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len or !self.e.holds(k.id)) {
            s.reuse_failed = true;
            return null;
        }
        s.cached = k.at;
        return .{ .id = k.id, .at = k.at };
    }

    /// The prompt pass stands at a mark: the lane host keeps the state there (native.snap_save).
    fn keptAt(ctx: *anyopaque, at: u32) void {
        const s: *lanes.Stream = @ptrCast(@alignCast(ctx));
        if (s.reuse.hook) |k| k.at(k.ptr, s, at);
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const self = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        return self.next - 1;
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
        _ = ptr;
        _ = s;
        _ = feed;
        _ = position;
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const self = of(ptr);
        if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
        return self.drawn[handle % ring];
    }

    /// A window's ids (pending token, then its drafts) checked against the bound sequence's position.
    fn windowIds(self: *Lanes, w: be.Window, ids: *[max_rows]u32) ![]const u32 {
        if (w.parents != null) return error.TreesNotBuilt;
        const rows = w.rows();
        if (rows > max_rows) return error.WindowTooWide;
        const l = self.lanes.getPtr(w.stream) orelse return error.UnknownStream;
        if (w.held > l.held_n or (w.held > 0 and w.tokens.len > 0)) return error.NoHeldDrafts;
        const pos = self.e.pos();
        for (w.positions, 0..) |p, r| if (p != pos + 1 + r) return error.PositionMismatch;
        const drafts = if (w.held > 0) l.held[0..w.held] else w.tokens;
        l.used = w.held;
        ids[0] = w.pending;
        @memcpy(ids[1..][0..drafts.len], drafts);
        return ids[0..rows];
    }

    /// Each window in its own forward on its stream's sequence (the core sends one when no forward is shared).
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const self = of(ptr);
        if (windows.len > 1) return self.verifyShared(windows, out);
        self.round.at = null;
        for (windows, out) |w, *o| {
            const l = try self.bind(w.stream, null);
            var ids: [max_rows]u32 = undefined;
            const got = try self.windowIds(w, &ids);
            const t0 = now();
            try self.e.verify(got, o.sampled[0..got.len]);
            l.ms[0][got.len].n += 1;
            l.ms[0][got.len].ns += now() - t0;
            @memcpy(o.drafts[0 .. got.len - 1], got[1..]);
            l.pending_rows = got.len;
        }
    }

    /// A round's windows in one forward (Engine.verifyShared), each stream's rows on its own sequence.
    fn verifyShared(self: *Lanes, windows: []const be.Window, out: []be.Verified) !void {
        if (windows.len > engine.max_shared) return error.WindowTooWide;
        var parts: [engine.max_shared]engine.Part = undefined;
        var ids: [engine.max_shared][max_rows]u32 = undefined;
        var lane: [engine.max_shared]*Lane = undefined;
        var same = true;
        for (windows) |w| same = same and w.rows() == windows[0].rows();
        self.round.begin(now(), windows.len, if (same) windows[0].rows() - 1 else null);
        for (windows, out[0..windows.len], 0..) |w, o, k| {
            lane[k] = try self.bind(w.stream, null);
            const got = try self.windowIds(w, &ids[k]);
            parts[k] = .{ .slot = lane[k].slot, .ids = got, .out = o.sampled[0..got.len] };
        }
        try self.e.verifyShared(parts[0..windows.len]);
        self.shared += 1;
        for (out[0..windows.len], parts[0..windows.len], lane[0..windows.len]) |*o, p, l| {
            @memcpy(o.drafts[0 .. p.ids.len - 1], p.ids[1..]);
            l.pending_rows = p.ids.len;
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const self = of(ptr);
        for (windows, paths) |w, path| {
            if (path.len == 0) return error.EmptyPath;
            for (path, 0..) |r, i| if (r != i) return error.TreesNotBuilt;
            _ = try self.bind(w.stream, path.len);
        }
    }

    /// The MTP layer reads each stream's kept rows (the prompt's last row the first time) and chains its drafts.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const self = of(ptr);
        if (self.drafts == 0) return error.NoDraftHead;
        for (requests) |r| {
            if (r.lanes != null) return error.TreesNotBuilt;
            const l = try self.bind(r.stream, if (r.rows) |rows| rows.len else null);
            if (r.position != self.e.pos() + 1) return error.PositionMismatch;
            var first: [1]u32 = undefined;
            const follow = if (r.rows) |rows| f: {
                for (rows, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                break :f r.follow[0..rows.len];
            } else f: {
                first[0] = switch (r.first orelse return error.NoFirstToken) {
                    .handle => |h| self.drawn[h % ring],
                    .value => |v| v,
                };
                break :f &first;
            };
            const depth = @min(r.depth, self.drafts);
            const t0 = now();
            try self.e.draft(follow, depth, &l.held);
            l.ms[1][depth].n += 1;
            l.ms[1][depth].ns += now() - t0;
            l.held_n = depth;
        }
    }

    /// Every stream of a shared round drafts one depth (shared_depth.zig), cut to the stream's room.
    fn sharedDepthsFn(ptr: *anyopaque, whos: []const lanes.depth.Who, out: []i64) void {
        const d: i64 = @intCast(of(ptr).round.pick(of(ptr).drafts));
        for (whos, out) |w, *o| o.* = if (w.finished or w.forced) 0 else @min(d, @max(0, w.draft_room - 1));
    }

    /// The stream left the rounds: its sequence freed (slot 0 stays for the next stream).
    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = of(ptr);
        const kv = self.lanes.fetchRemove(s) orelse return;
        self.e.release(kv.value.slot);
        if (self.lanes.count() == 0) self.e.idle() catch |err| std.log.err("the other ranks' idle step: {s}", .{@errorName(err)});
    }
};

/// A stand-in stream key: claim hashes the address and never reads through it.
fn key(i: usize) *const lanes.Stream {
    return @ptrFromInt(i * 4096);
}

/// Slots claimed over map buckets still holding slot 0 from cleared entries (a release build leaves a new value as is).
pub fn slotCheck(gpa: std.mem.Allocator) !void {
    var ll: Lanes = .{ .e = undefined, .slot_rows = false };
    defer ll.lanes.deinit(gpa);
    for (1..9) |i| try ll.lanes.put(gpa, key(i), .{ .slot = 0 });
    ll.lanes.clearRetainingCapacity();
    const want = [_]struct { k: usize, slot: u32 }{ .{ .k = 1, .slot = 0 }, .{ .k = 2, .slot = 1 }, .{ .k = 1, .slot = 0 }, .{ .k = 3, .slot = 2 } };
    for (want) |w| if ((try ll.claim(gpa, key(w.k))).slot != w.slot) return error.SlotTaken;
    if (!ll.lanes.remove(key(1))) return error.SlotTaken;
    if ((try ll.claim(gpa, key(4))).slot != 0 or (try ll.claim(gpa, key(5))).slot != 3) return error.SlotTaken;
}

test "a new stream takes the lowest free slot, a known one keeps its own, a released one's goes to the next" {
    try slotCheck(std.testing.allocator);
}

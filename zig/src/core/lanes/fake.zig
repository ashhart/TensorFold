//! A host-only test backend whose tokens depend on all fed history, so a rollback or position mistake changes them.
const std = @import("std");
const Allocator = std.mem.Allocator;
const be = @import("backend.zig");
const Stream = @import("stream.zig").Stream;
const Sampling = @import("sampling.zig").Sampling;
const keyBits = @import("sampling.zig").keyBits;
const accept = @import("accept.zig");
const Row = @import("logprob.zig").Row;
const grammar = @import("grammar.zig");

pub const vocab = 97;

/// The fake target's draw after `history` at `position` (keyed noise when sampled).
pub fn next(history: []const u32, s: ?Sampling, position: u64) u32 {
    var sum: u64 = 0;
    for (history) |t| sum +%= t;
    var token = (sum *% 7 +% history.len *% 3) % vocab;
    if (s) |st| token = (token + keyBits(st.seed, position, 0) % 5) % vocab;
    return @intCast(token);
}

/// The fake target's row after `history` for `pick`, a function of the history as logits are; best ids from the pick.
pub fn rowAt(history: []const u32, pick: u32, count: u8) Row {
    var sum: u64 = 0;
    for (history) |t| sum +%= t;
    const base = -@as(f32, @floatFromInt(sum % 50)) / 64.0;
    var r: Row = .{ .token = pick, .logprob = base, .count = count };
    for (0..count) |i| {
        r.ids[i] = @intCast((pick + i) % vocab);
        r.logprobs[i] = base - @as(f32, @floatFromInt(i));
    }
    return r;
}

const Lane = struct {
    history: std.ArrayList(u32) = .empty, // the stream's cache: prompt and fed tokens
    held: std.ArrayList(u32) = .empty, // drafts for the next round
    base: usize = 0, // the history length before the last verify
    rows: std.ArrayList(u32) = .empty, // the last verify's row tokens
    filled: usize = 0, // prompt chunks a stepped prefill has run
    filling: bool = false,
    restored: u32 = 0, // prompt rows a kept state stood in for
};

/// Where a lane's caches come from: taken before its prompt goes in, given back once it is released.
pub const Reserve = struct {
    ctx: *anyopaque,
    take: *const fn (ctx: *anyopaque, s: *Stream) anyerror!void,
    give: *const fn (ctx: *anyopaque, s: *Stream) void,
};

pub const Fake = struct {
    /// A ring slot: the draw it holds (null: free) and whether it still blocks a queued draw.
    const Slot = struct { handle: ?u64 = null, blocking: bool = false };

    gpa: Allocator,
    lanes: std.AutoHashMapUnmanaged(*Stream, Lane) = .empty,
    drawn: std.ArrayList(u32) = .empty, // handle -> token
    rounds: u64 = 0,
    begun_why: ?@import("why.zig").Why = null, // the reason `begin` reports its resume stopped short (#3686)
    cycle_after: ?usize = null,
    probe_prompt: usize = 0,
    pattern: []const u32 = &.{ 11, 12, 13 },
    answer_cycles: bool = false,
    prefill_chunks: usize = 0,
    prefill_count: usize = 0,
    fail_pieces: usize = 0, // the next this many `piece` calls fail with error.Unbound
    many_passes: usize = 0, // prefill_many calls that took their streams (batched())
    many_streams: usize = 0, // streams those calls prefilled
    prefill_hook: ?*const fn (ctx: *anyopaque, s: *Stream, chunk: usize) void = null,
    prefill_hook_ctx: ?*anyopaque = null,
    release_hook: ?*const fn (ctx: *anyopaque, s: *Stream) void = null, // after a stream's release, as a backend ending another
    release_hook_ctx: ?*anyopaque = null,
    refuse_sampled: bool = false, // prefill refuses a sampled stream with error.SamplingRefused
    refuse_restores: bool = false, // a kept state is refused as a backend refuses one: reuse_failed, prefilled from 0
    refuse_restore_at: ?u32 = null, // refuse a restore of this length; a shorter one of the same prompt still restores
    ranked: bool = false, // the head gives its held chain back (alternatives)
    memory_lanes: ?usize = null, // prefill past this many live lanes fails with error.LaneMemory (no room yet)
    reserve: ?Reserve = null, // a new lane's caches come from here first (LaneMemory: no room yet); release gives them back
    fail_round: ?u64 = null, // this round's verify fails with error.GpuFailed, as a round the GPU fails does
    ring_len: ?usize = null, // a finite ring of draws (GLM's): a slot still holding an unread draw refuses the next one
    ring: std.ArrayList(Slot) = .empty, // the ring's slots (the draw each holds)
    ring_at: usize = 0, // the slot the next draw takes
    fail_read: ?u64 = null, // this handle's read fails with error.GpuFailed, as a failed buffer's does
    fail_queue: ?u64 = null, // a queue at this position fails with error.GpuFailed before it feeds or draws
    last_rows: usize = 0, // the last verify's rows, for test clocks
    last_sampled: bool = false, // and whether one of its streams drew keyed samples
    pieces_run: usize = 0, // prompt pieces run (`pieceBackend`)
    joins: usize = 0, // prompts whose last token joined a round (`joinBackend`)
    drafts_calls: usize = 0, // `draft` calls, and the most requests one took
    drafts_most: usize = 0,
    fail_runs: usize = 0, // the next this many `pieces` calls fail with error.Unbound (`runBackend`)
    runs: usize = 0, // `pieces` calls that ran
    image_words: bool = false, // an image row feeds a word of its image's identity, as a tower's row would
    image_rows: usize = 0, // image rows fed (`image_words`): the rows a tower had to make
    gpu_charge: ?f64 = null, // each verify and step charges its streams this many GPU seconds, as a timed backend does
    piece_wait_ms: u64 = 0, // each piece leaves this many ms of GPU work pending
    step_wait_ms: u64 = 0, // each decode step (read or verify) waits this many ms, and for pending piece work first
    final_wait_ms: u64 = 0, // a prompt's last pass (its decoder replay and last token) waits this many ms
    pending_piece_ms: u64 = 0, // piece GPU work not yet waited for
    wait_io: ?std.Io = null, // the clock those waits sleep on (null: no waits)
    head_accepts: ?usize = null, // head drafts a round right before one wrong (null: one in five wrong)
    keep_calls: usize = 0, // backend keep calls, including fully accepted lone windows when opted in
    full_keeps: usize = 0, // of those, windows kept whole (every row accepted): main never makes these

    pub fn deinit(x: *Fake) void {
        var it = x.lanes.valueIterator();
        while (it.next()) |l| freeLane(x.gpa, l);
        x.lanes.deinit(x.gpa);
        x.drawn.deinit(x.gpa);
        x.ring.deinit(x.gpa);
    }

    fn freeLane(gpa: Allocator, l: *Lane) void {
        l.history.deinit(gpa);
        l.held.deinit(gpa);
        l.rows.deinit(gpa);
    }

    pub fn backend(x: *Fake) be.Backend {
        return .{ .ptr = x, .vtable = &.{ .prefill = prefill, .first = first, .first_masked = firstMasked, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .features = features, .release = release, .first_row = firstRow, .alternatives = alternatives, .held = heldDrafts, .reports_fill = true }, .chunk_invariant = true };
    }

    /// The same target taking several prompts in one pass (`prefill_many`).
    pub fn batched(x: *Fake) be.Backend {
        return .{ .ptr = x, .vtable = &.{ .prefill = prefill, .prefill_many = prefillMany, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .features = features, .release = release, .first_row = firstRow, .reports_fill = true }, .chunk_invariant = true };
    }

    fn prefillMany(ptr: *anyopaque, ss: []const *Stream) anyerror!bool {
        const x = self(ptr);
        if (x.memory_lanes) |n| if (x.lanes.count() + ss.len > n) return false; // not all at once: one at a time instead
        for (ss, 0..) |s, i| prefill(ptr, s) catch |err| { // none left prefilled, as the contract says
            for (ss[0 .. i + 1]) |done| if (x.lanes.fetchRemove(done)) |kv| {
                var l = kv.value;
                freeLane(x.gpa, &l);
            };
            return err;
        };
        x.many_passes += 1;
        x.many_streams += ss.len;
        return true;
    }

    /// The same target filling its prompt a chunk a call (`prefill_chunks`), as a backend with `prefill_step`.
    pub fn stepped(x: *Fake) be.Backend {
        return .{ .ptr = x, .vtable = &.{ .prefill = prefill, .prefill_step = prefillStep, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .features = features, .release = release, .first_row = firstRow, .reports_fill = true }, .chunk_invariant = true };
    }

    pub fn batchedSteps(x: *Fake) be.Backend {
        return .{ .ptr = x, .vtable = &.{ .prefill = prefill, .prefill_step = prefillStep, .prefill_many = prefillMany, .many_rows = 8, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .features = features, .release = release, .first_row = firstRow, .reports_fill = true }, .chunk_invariant = true };
    }

    /// The backend with prompts in pieces (begin / piece / finish) beside whole prompts.
    pub fn pieceBackend(x: *Fake) be.Backend {
        return .{ .ptr = x, .vtable = &.{ .prefill = prefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release, .begin = begin, .piece = piece, .finish = finish }, .chunk_invariant = true };
    }

    /// `pieceBackend` whose prompts may leave their last token to the stream's first round (Config.join_tail).
    pub fn joinBackend(x: *Fake) be.Backend {
        return .{ .ptr = x, .vtable = &.{ .prefill = prefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release, .begin = begin, .piece = piece, .finish = finish, .join = join }, .chunk_invariant = true };
    }

    /// `joinBackend` that takes a round's pieces in one call (Config.piece_runs): a piece at a time, or a failure.
    pub fn runBackend(x: *Fake) be.Backend {
        return .{ .ptr = x, .vtable = &.{ .prefill = prefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release, .begin = begin, .piece = piece, .finish = finish, .join = join, .pieces = pieces }, .chunk_invariant = true };
    }

    fn pieces(ptr: *anyopaque, list: []const be.Backend.Piece) anyerror!void {
        const x = self(ptr);
        if (x.fail_runs > 0) {
            x.fail_runs -= 1;
            return error.Unbound;
        }
        x.runs += 1;
        for (list) |p| try piece(ptr, p.stream, p.start, p.end, p.save);
    }

    fn join(ptr: *anyopaque, s: *Stream) anyerror!bool {
        const x = self(ptr);
        if (x.lane(s).history.items.len + 1 != s.prompt_len) return error.PositionMismatch;
        x.joins += 1;
        return true;
    }

    fn begin(ptr: *anyopaque, s: *Stream) anyerror!be.Backend.Begun {
        const x = self(ptr);
        const got = try x.lanes.getOrPut(x.gpa, s);
        if (got.found_existing) freeLane(x.gpa, got.value_ptr);
        got.value_ptr.* = .{};
        return .{ .why = x.begun_why };
    }

    fn piece(ptr: *anyopaque, s: *Stream, start: u64, end: u64, snapshot: bool) anyerror!void {
        _ = snapshot;
        const x = self(ptr);
        if (x.fail_pieces > 0) {
            x.fail_pieces -= 1;
            return error.Unbound;
        }
        const h = &x.lane(s).history;
        if (h.items.len != start or end + 1 > s.prompt_len) return error.PositionMismatch;
        for (start..end) |at| try h.append(x.gpa, x.word(s, at));
        x.pieces_run += 1;
        if (x.piece_wait_ms > 0) x.pending_piece_ms += x.piece_wait_ms;
    }

    /// Wait for the pending piece work and then `ms` more, as waiting for a GPU stream does.
    fn waitGpu(x: *Fake, ms: u64) void {
        const total = x.pending_piece_ms + ms;
        x.pending_piece_ms = 0;
        const io = x.wait_io orelse return;
        if (total > 0) std.Io.sleep(io, .fromMilliseconds(@intCast(total)), .awake) catch {};
    }

    /// What a planner's Rounds.sync does: wait for the pieces only.
    pub fn syncPending(x: *Fake) void {
        x.waitGpu(0);
    }

    fn finish(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const h = &x.lane(s).history;
        if (h.items.len + 1 != s.prompt_len) return error.PositionMismatch;
        try h.append(x.gpa, x.word(s, s.prompt_len - 1));
        if (x.final_wait_ms > 0) x.waitGpu(x.final_wait_ms);
    }

    /// What prompt row `at` feeds: its token, or with `image_words` inside an image a word of that image and row.
    fn word(x: *Fake, s: *const Stream, at: usize) u32 {
        if (x.image_words) for (s.images) |img| if (at >= img.at and at < @as(usize, img.at) + img.tokens) {
            x.image_rows += 1;
            const row: u64 = at - img.at;
            return 0x4000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(img.hash, std.mem.asBytes(&row)) & 0x3fff_ffff));
        };
        return s.prompt()[at];
    }

    fn self(ptr: *anyopaque) *Fake {
        return @ptrCast(@alignCast(ptr));
    }

    fn lane(x: *Fake, s: *Stream) *Lane {
        return x.lanes.getPtr(s).?;
    }

    fn draw(x: *Fake, l: *Lane, s: *Stream, position: u64, blocking: bool) !u64 {
        if (position != l.history.items.len) return error.PositionMismatch;
        try x.drawn.append(x.gpa, x.targetNext(l.history.items, s.sampling, position));
        const h = x.drawn.items.len - 1;
        try x.ringTake(h, blocking);
        return h;
    }

    /// GLM's ring: a draw takes a slot until its handle is read; a queued draw on a taken slot refuses.
    fn ringTake(x: *Fake, h: u64, blocking: bool) !void {
        const len = x.ring_len orelse return;
        if (x.ring.items.len != len) try x.ring.resize(x.gpa, len);
        const slot = &x.ring.items[x.ring_at];
        if (blocking and slot.blocking) return error.HandleOutOfStep;
        slot.* = .{ .handle = h, .blocking = blocking };
        x.ring_at = (x.ring_at + 1) % len;
    }

    /// The slot a draw's handle took (its token is free again).
    fn ringFree(x: *Fake, h: u64) void {
        for (x.ring.items) |*slot| if (slot.handle == h) {
            slot.* = .{};
            return;
        };
    }

    /// The queued draws the ring still holds unread (a released stream's draw stays one).
    pub fn ringHeld(x: *const Fake) usize {
        var n: usize = 0;
        for (x.ring.items) |slot| if (slot.blocking) {
            n += 1;
        };
        return n;
    }

    fn targetNext(x: *Fake, history: []const u32, sampling: ?Sampling, position: u64) u32 {
        if (x.cycle_after) |start| if (history.len >= x.probe_prompt) {
            const reply = history[x.probe_prompt..];
            if (std.mem.indexOfScalar(u32, reply, 91)) |close| {
                if (reply.len == close + 1) return 92;
                const after = reply.len - close - 2;
                if (x.answer_cycles) {
                    const answer = [_]u32{ 21, 22, 23 };
                    return answer[after % 3];
                }
                const answer = [_]u32{ 40, 41, 42, 96 };
                return answer[@min(after, 3)];
            }
            if (reply.len >= start) return x.pattern[(reply.len - start) % x.pattern.len];
        };
        return next(history, sampling, position);
    }

    fn value(x: *Fake, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| x.drawn.items[h],
            .value => |v| v,
        };
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        if (x.refuse_sampled and s.sampling != null) return error.SamplingRefused;
        if (x.memory_lanes) |n| if (!x.lanes.contains(s) and x.lanes.count() >= n) return error.LaneMemory;
        const got = try x.newLane(s);
        if (got.found_existing) freeLane(x.gpa, got.value_ptr);
        got.value_ptr.* = .{};
        const chunks = if (x.prefill_chunks == 0) 1 else x.prefill_chunks;
        for (0..chunks) |chunk| {
            x.prefill_count += 1;
            s.fill_at.store(@intCast(s.prompt_len * (chunk + 1) / chunks), .monotonic);
            if (x.prefill_hook) |hook| hook(x.prefill_hook_ctx.?, s, chunk);
            if (s.isCancelled()) return error.Cancelled;
            if (s.yields()) return error.Yielded;
        }
        try x.fillPrompt(got.value_ptr, s);
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const x = self(ptr);
        if (x.refuse_sampled and s.sampling != null) return error.SamplingRefused;
        if (x.memory_lanes) |n| if (!x.lanes.contains(s) and x.lanes.count() >= n) return error.LaneMemory;
        const got = try x.newLane(s);
        if (got.found_existing and !got.value_ptr.filling) freeLane(x.gpa, got.value_ptr);
        if (!got.found_existing or !got.value_ptr.filling) got.value_ptr.* = .{ .filling = true };
        const l = got.value_ptr;
        x.prefill_count += 1;
        if (x.prefill_hook) |hook| hook(x.prefill_hook_ctx.?, s, l.filled);
        if (s.isCancelled()) return error.Cancelled;
        l.filled += 1;
        const chunks: usize = @intCast(chunksFor(s.prompt_len, x.prefill_chunks, max_rows));
        const at = @min(@as(u64, @intCast(s.prompt_len)), s.prompt_len * l.filled / @as(u64, @intCast(chunks)));
        s.fill_at.store(@intCast(at), .monotonic);
        try x.seed(l, s); // the kept rows are held from the first step, as the steps' features are asked for them
        try x.grow(l, s, at);
        if (l.filled < chunks) return false;
        l.filling = false;
        try x.fillPrompt(l, s);
        return true;
    }

    /// The pass's chunk count: the configured one, more when the caller caps each chunk's rows.
    fn chunksFor(prompt_len: u64, configured: usize, max_rows: u32) usize {
        if (max_rows == 0) return @max(1, configured);
        return @max(@max(1, configured), (prompt_len + max_rows - 1) / max_rows);
    }

    /// The stream's lane, its caches reserved first when it has none yet.
    fn newLane(x: *Fake, s: *Stream) !std.AutoHashMapUnmanaged(*Stream, Lane).GetOrPutResult {
        const r = x.reserve orelse return x.lanes.getOrPut(x.gpa, s);
        if (x.lanes.contains(s)) return x.lanes.getOrPut(x.gpa, s);
        try r.take(r.ctx, s);
        return x.lanes.getOrPut(x.gpa, s) catch |e| {
            r.give(r.ctx, s);
            return e;
        };
    }

    /// The pass's end: the cache holds the prompt, from a kept state where one was restored.
    fn fillPrompt(x: *Fake, l: *Lane, s: *Stream) !void {
        try x.seed(l, s);
        s.cached = l.restored;
        try x.grow(l, s, s.prompt().len);
    }

    /// The kept state's tokens, which stand in for the prompt's first `at`, into an empty history.
    fn seed(x: *Fake, l: *Lane, s: *Stream) !void {
        const saved = s.reuse.saved orelse return; // the host drops it once the pass has restored it
        if (l.history.items.len > 0) return;
        if (x.refuse_restores or x.refuse_restore_at == s.reuse.at) {
            s.reuse_failed = true;
            return;
        }
        const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        try l.history.appendSlice(x.gpa, kept.items);
        l.restored = s.reuse.at;
    }

    /// The prompt's tokens into the lane's history up to `to`, a mark's hook at each one passed.
    fn grow(x: *Fake, l: *Lane, s: *Stream, to: usize) !void {
        const h = &l.history;
        if (to <= h.items.len) return;
        for (h.items.len..to) |row| {
            try h.append(x.gpa, x.word(s, row));
            const at = row + 1;
            if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(at)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(at));
        }
    }

    /// A copy of the stream's cache at `at` tokens (the prompt pass stands there), for core/prompt_cache.zig.
    pub fn save(x: *Fake, s: *Stream, at: u32) !*anyopaque {
        const l = x.lane(s);
        if (l.history.items.len != at) return error.NotAtMark;
        const kept = try x.gpa.create(std.ArrayList(u32));
        kept.* = .empty;
        try kept.appendSlice(x.gpa, l.history.items);
        return kept;
    }

    pub fn drop(x: *Fake, saved: *anyopaque) void {
        const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        kept.deinit(x.gpa);
        x.gpa.destroy(kept);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        return x.draw(x.lane(s), s, position, false);
    }

    fn firstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        const x = self(ptr);
        const h = try x.draw(x.lane(s), s, position, false);
        x.drawn.items[h] = try allowed(x.drawn.items[h], mask);
        return h;
    }

    /// Structured output's draw: the first allowed token from the target's own (a function of the row and its bits).
    fn allowed(token: u32, mask: []const u32) !u32 {
        if (mask.len == 0) return token;
        for (0..vocab) |i| {
            const t: u32 = @intCast((token + i) % vocab);
            if (grammar.allows(mask, t)) return t;
        }
        return error.NoAllowedToken;
    }

    fn alternatives(ptr: *anyopaque, s: *Stream, out: []be.Alternative) anyerror!usize {
        const x = self(ptr);
        if (!x.ranked) return 0;
        const held = x.lane(s).held.items;
        const n = @min(out.len, held.len);
        for (out[0..n], held[0..n]) |*o, t| o.* = .{ .tokens = .{ t, (t + 1) % vocab, (t + 2) % vocab, (t + 3) % vocab }, .probs = .{ 0.5, 0.2, 0.1, 0.1 } };
        return n;
    }

    fn heldDrafts(ptr: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        const h = self(ptr).lane(s).held.items;
        if (out.len > h.len) return error.NotHeld;
        @memcpy(out, h[0..out.len]);
    }

    fn firstRow(ptr: *anyopaque, s: *Stream) anyerror!Row {
        const x = self(ptr);
        const h = x.lane(s).history.items;
        return rowAt(h, x.targetNext(h, s.sampling, h.len), s.logprobs.?);
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        if (x.fail_queue == position) return error.GpuFailed;
        const l = x.lane(s);
        try l.history.append(x.gpa, x.value(feed));
        if (x.gpu_charge) |g| s.chargeGpu(g);
        return x.draw(l, s, position, true);
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const x = self(ptr);
        x.waitGpu(x.step_wait_ms);
        x.ringFree(handle);
        if (x.fail_read == handle) return error.GpuFailed;
        return x.drawn.items[handle];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        x.waitGpu(x.step_wait_ms);
        x.rounds += 1;
        if (x.fail_round == x.rounds) return error.GpuFailed;
        x.last_rows = 0;
        x.last_sampled = false;
        if (x.gpu_charge) |g| for (windows) |w| w.stream.chargeGpu(g);
        for (windows, out) |w, o| {
            x.last_rows += w.rows();
            x.last_sampled = x.last_sampled or w.stream.sampling != null;
            const l = x.lane(w.stream);
            l.base = l.history.items.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            try l.rows.appendSlice(x.gpa, l.held.items[0..w.held]);
            try l.rows.appendSlice(x.gpa, w.tokens);
            @memcpy(o.drafts, l.rows.items[1..]);
            const parents = if (w.parents) |ps| try x.gpa.dupe(i32, ps) else try accept.rowParents(x.gpa, l.rows.items.len, null);
            defer x.gpa.free(parents);
            for (0..l.rows.items.len) |r| {
                // each row reads the cache and its own path from the pending row
                l.history.shrinkRetainingCapacity(l.base);
                var path: std.ArrayList(u32) = .empty;
                defer path.deinit(x.gpa);
                var at: i32 = @intCast(r);
                while (at >= 0) : (at = parents[@intCast(at)]) try path.insert(x.gpa, 0, l.rows.items[@intCast(at)]);
                try l.history.appendSlice(x.gpa, path.items);
                if (w.positions[r] != l.history.items.len) return error.PositionMismatch;
                o.sampled[r] = x.targetNext(l.history.items, w.stream.sampling, w.positions[r]);
                if (w.masks.len > 0) {
                    const words = w.masks.len / l.rows.items.len;
                    o.sampled[r] = try allowed(o.sampled[r], w.masks[r * words ..][0..words]);
                }
                if (o.rows.len > 0) o.rows[r] = rowAt(l.history.items, o.sampled[r], w.stream.logprobs.?);
            }
            l.history.shrinkRetainingCapacity(l.base);
            try l.history.appendSlice(x.gpa, l.rows.items); // a chain keeps every row unless rolled back
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        x.keep_calls += 1;
        for (windows, paths) |w, path| {
            if (path.len == w.rows()) x.full_keeps += 1;
            const l = x.lane(w.stream);
            l.history.shrinkRetainingCapacity(l.base);
            for (path) |r| try l.history.append(x.gpa, l.rows.items[r]);
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        x.drafts_calls += 1;
        x.drafts_most = @max(x.drafts_most, requests.len);
        for (requests) |r| {
            const l = x.lane(r.stream);
            // the head reads the last verify's kept rows (a shared round drafts before its rollback)
            var guess: std.ArrayList(u32) = .empty;
            defer guess.deinit(x.gpa);
            if (r.rows) |path| {
                try guess.appendSlice(x.gpa, l.history.items[0..l.base]);
                for (path) |row| try guess.append(x.gpa, l.rows.items[row]);
            } else try guess.appendSlice(x.gpa, l.history.items);
            if (r.position != guess.items.len + 1) return error.PositionMismatch;
            const pending = if (r.first) |feed| x.value(feed) else r.follow[r.follow.len - 1];
            l.held.clearRetainingCapacity();
            try guess.append(x.gpa, pending);
            for (0..r.depth) |j| {
                const at = r.position + j;
                var t = x.targetNext(guess.items, r.stream.sampling, at);
                const wrong = if (x.head_accepts) |k| j == k else (at *% 2654435761 + j) % 5 == 0;
                if (wrong) t = (t + 1) % vocab; // a wrong guess now and then, or after exactly `head_accepts`
                try l.held.append(x.gpa, t);
                try guess.append(x.gpa, t);
            }
        }
    }

    /// A row's "state" is its token (one u32 a row, whatever the taps): enough for a drafter to rebuild the history.
    fn features(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        _ = taps;
        const l = self(ptr).lane(s);
        if (start + count > l.history.items.len) return error.RowsNotHeld;
        return .{ .buffer = @intFromPtr(l.history.items.ptr), .offset = start * 4, .rows = count, .row_bytes = 4, .space = .host, .dtype = .u32 };
    }

    /// The stream's cache rows (prompt and fed tokens), as a backend's state digest would cover them; null: no lane.
    pub fn cache(x: *const Fake, s: *Stream) ?[]const u32 {
        const l = x.lanes.getPtr(s) orelse return null;
        return l.history.items;
    }

    /// A digest of `rows` as cache state, so a stream's digest after any rounds compares with a fresh run's.
    pub fn digest(rows: []const u32) u64 {
        return std.hash.Wyhash.hash(0x2138, std.mem.sliceAsBytes(rows));
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        const x = self(ptr);
        if (x.lanes.fetchRemove(s)) |kv| {
            var l = kv.value;
            freeLane(x.gpa, &l);
            if (x.reserve) |r| r.give(r.ctx, s);
        }
        if (x.release_hook) |hook| hook(x.release_hook_ctx.?, s);
    }
};

/// Round times from a fixed cost model, so tests decide depth the same way every run.
pub const FixedClock = struct {
    calls: u64 = 0,

    pub fn clock(c: *FixedClock) be.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }

    fn start(_: *anyopaque) void {}

    fn elapsed(ptr: *anyopaque, _: be.Mark) f64 {
        const c: *FixedClock = @ptrCast(@alignCast(ptr));
        c.calls += 1;
        return 6.0 + @as(f64, @floatFromInt(c.calls % 7)) * 0.5;
    }
};

//! A stream's way into the rounds: its prompt pass whole or a chunk a round, then its first token and drafts.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const be = @import("backend.zig");
const ev = @import("events.zig");
const win = @import("windows.zig");
const trail = @import("trail.zig");
const Stream = sm.Stream;
const Feed = be.Feed;
const LogRow = @import("logprob.zig").Row;
const f = ev.f;
const str = trail.str;
const int = trail.int;

/// Prefill a stream, draw its first token and ask for its first drafts; it takes part from the next round.
pub fn add(e: *Engine, s: *Stream) !void {
    return addCommitted(e, s, null);
}

pub fn addCommitted(e: *Engine, s: *Stream, hook: ?be.Committed) !void {
    return addNoted(e, s, hook, null);
}

/// `addCommitted`, with `done` set once the prompt pass completes, before the first token can fail.
fn addNoted(e: *Engine, s: *Stream, hook: ?be.Committed, done: ?*bool) !void {
    try e.settle(); // no prompt work beside a pipelined round in flight
    _ = e.arena.reset(.retain_capacity);
    try trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) });
    e.backend.prefill(s) catch |err| {
        if (err == error.Cancelled) e.backend.release(s); // the host finishes a cancelled stream without the core
        return err;
    };
    if (done) |d| d.* = true;
    try openedCommitted(e, s, .rule, hook);
}

/// How a stream's first drafts are sized: the depth rule, or the head's whole reach under node probabilities.
pub const Reach = enum { rule, head };

/// `add` for several streams, in passes `many_streams` wide; `errs[i]`: its error; `done[i]`: its prompt ran.
pub fn addStreams(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool) void {
    _ = addStreamsBatched(e, ss, errs, done);
}

/// `addStreams` plus the number of prompts accepted by the backend's batched forward, before first-token errors.
pub fn addStreamsBatched(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool) usize {
    for (errs) |*x| x.* = null;
    for (done) |*d| d.* = false;
    e.settle() catch |err| {
        for (errs) |*x| x.* = err;
        return 0;
    };
    const many = e.backend.vtable.prefill_many orelse {
        addEach(e, ss, errs, done);
        return 0;
    };
    const width: usize = if (e.backend.vtable.many_streams == 0) ss.len else e.backend.vtable.many_streams;
    var at: usize = 0;
    var batched: usize = 0;
    while (at < ss.len) : (at += width) {
        const n = @min(width, ss.len - at);
        // the last pass's first tokens may have queued a round
        if (at > 0) e.settle() catch |err| {
            for (errs[at..]) |*x| x.* = err;
            return batched;
        };
        if (addPass(e, many, ss[at..][0..n], errs[at..][0..n], done[at..][0..n])) batched += n;
    }
    return batched;
}

/// One batched prompt pass over `ss` (a lone stream, a refusal or an error: each goes alone).
fn addPass(e: *Engine, many: *const fn (ptr: *anyopaque, ss: []const *Stream) anyerror!bool, ss: []const *Stream, errs: []?anyerror, done: []bool) bool {
    if (ss.len < 2) {
        addEach(e, ss, errs, done);
        return false;
    }
    _ = e.arena.reset(.retain_capacity);
    for (ss) |s| trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) }) catch {};
    const together = many(e.backend.ptr, ss) catch |err| blk: { // one stream's refusal is its own: each goes alone
        std.log.warn("{d} prompts together: {s}; each goes alone", .{ ss.len, @errorName(err) });
        break :blk false;
    };
    if (!together) {
        for (ss) |s| {
            s.cached = 0;
            s.reuse_failed = false;
            s.fill_at.store(if (s.reuse.saved != null) s.reuse.at else 0, .release);
        }
        addEach(e, ss, errs, done);
        return false;
    }
    for (done) |*d| d.* = true;
    for (ss, errs) |s, *x| opened(e, s) catch |err| { // a stream cancelled in the pass gets no first token
        x.* = err;
    };
    return true;
}

/// Whether `s` may join a batched prompt pass: `many_rows` (512 while decoding), resumed with `many_resumed`.
pub fn batchable(e: *const Engine, s: *const Stream) bool {
    const n = e.backend.vtable.many_rows;
    const limit = if (e.live.items.len > 0) @min(n, 512) else n;
    const rows = if (s.reuse.saved != null) s.prompt_len -| s.reuse.at else s.prompt_len;
    return limit > 0 and rows <= limit and s.images.len == 0 and (s.reuse.saved == null or e.backend.vtable.many_resumed);
}

fn addEach(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool) void {
    for (ss, errs, done) |s, *x, *d| addNoted(e, s, null, d) catch |err| {
        x.* = err;
    };
}

/// After the prompt pass: the first token drawn and committed, the first drafts asked; rounds from the next.
pub fn opened(e: *Engine, s: *Stream) !void {
    return openedWith(e, s, .rule);
}

/// `opened` with its first drafts sized by `reach` (a family planner's prompts in pieces: `.head`).
pub fn openedWith(e: *Engine, s: *Stream, reach: Reach) !void {
    return openedCommitted(e, s, reach, null);
}

fn openedCommitted(e: *Engine, s: *Stream, reach: Reach, hook: ?be.Committed) !void {
    try e.settle(); // no prompt work beside a pipelined round in flight
    if (s.promptOnly()) {
        if (s.isCancelled()) {
            e.backend.release(s);
            return error.Cancelled;
        }
        s.cache_len = s.prompt_len;
        s.pending = null;
        return;
    }
    if (e.backend.first_before_draft and e.cfg.family_mtp and s.drafts) return @import("open_first.zig").opened(e, s, reach, hook);
    if (s.isCancelled()) { // cancelled in its last chunk: no first token
        e.backend.release(s);
        return error.Cancelled;
    }
    return openedActive(e, s, reach, hook) catch |err| {
        // Requeue paths on LaneMemory never call discard; release an already-prefilled lane before returning it.
        if (err == error.LaneMemory and s.pending == null) e.release(s);
        return err;
    };
}

fn openedActive(e: *Engine, s: *Stream, reach: Reach, hook: ?be.Committed) !void {
    _ = hook;
    try e.live.ensureUnusedCapacity(e.gpa, 1);
    s.context.shrinkRetainingCapacity(s.prompt_len);
    s.rows.clearRetainingCapacity();
    s.pending = null;
    s.cache_len = s.prompt_len;
    const position: u64 = s.prompt_len;
    const drawn = try e.drawFirst(s, position);
    var owner: @import("first_draw.zig").Draw = .{ .handle = drawn };
    defer owner.discard(e.backend);
    var feed: Feed = .{ .handle = drawn };
    if (try e.forcedNext(s)) |t| {
        _ = try owner.read(e.backend);
        feed = .{ .value = t };
    }
    var asked: ?u32 = null;
    var queued_inflight = false;
    errdefer if (queued_inflight) if (s.inflight) |h| {
        _ = e.backend.read(h) catch 0;
        s.inflight = null;
    };
    if (e.cfg.family_mtp and s.drafts) {
        // the head reads the prompt's last row and the first token, and drafts the one after it
        const wanted = try firstDepth(e, s, reach);
        const requests = try @import("root_copy.zig").prepare(e, &.{.{ .stream = s, .follow = &.{}, .first = feed, .rows = null, .start = s.prompt_len, .position = position + 1, .depth = wanted }});
        var d = requests[0].depth;
        asked = d;
        try e.backend.draftIn(e.arena.allocator(), requests);
        if (e.backend.proposals()) d = requests[0].heldDepth(e.backend);
        s.dropHeld(e.gpa);
        s.next = .{ .count = d };
        if (d > 0) if (e.backend.vtable.tree) |tree| if (try tree(e.backend.ptr, s, e.gpa)) |held| {
            s.next = held; // a tree head's first drafts as host tokens, as every later round's
        };
    } else if (e.cfg.pipelined and s.logprobs == null and s.grammar == null and !(s.drafts and s.draft_hint != null)) {
        try e.queueNext(s, feed);
        queued_inflight = true;
    }
    const value = if (feed == .handle) try owner.read(e.backend) else feed.value;
    if (asked) |d| try trail.event(e, &.{ f("ev", str("draft")), f("stream", str(s.id)), f("depth", int(d)), f("position", int(position + 1)), f("follow", .{ .u32s = &.{value} }), f("rows", .null) });
    if (e.log != null) {
        const first = if (feed == .handle) value else try owner.read(e.backend);
        try trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(first)), f("token", int(value)) });
    }
    var first_row: [1]LogRow = undefined;
    if (s.logprobs != null) first_row[0] = (try e.backend.firstRow(s)).forToken(value);
    if ((e.cfg.k.entropy_depth or s.entropy_gov != null) and s.logprobs != null) @import("entropy_depth.zig").observeRows(e, s, &first_row);
    _ = try s.commit(e.gpa, &.{value}, if (s.logprobs != null) &first_row else &.{});
    s.pending = value;
    if (s.finished) {
        // The host will not discard a finished stream if tracing fails.
        defer e.release(s);
        try trail.resolve(e);
        try trail.finish(e, s);
        return;
    }
    try trail.resolve(e);
    e.live.appendAssumeCapacity(s);
}

/// The first drafts' depth for `reach`: none ahead of shared rounds too wide to hold drafts (Config.shared_most).
pub fn firstDepth(e: *Engine, s: *Stream, reach: Reach) !u32 {
    if (e.cfg.shared_most > 0 and e.live.items.len + @max(1, e.arriving.*) > e.cfg.shared_most) return 0;
    var who = win.who(s);
    if ((!e.cfg.family_streams or e.live.items.len == 0) and who.ctx_bucket == 0 and
        e.cfg.k.fixed_draft_block and !e.cfg.node_probabilities and !e.cfg.opening_costs.empty())
        who.first_costs = &e.cfg.opening_costs;
    who.draft_room -= 1; // the first token, committed right after this depth is read, takes one of the room
    const d = try @import("entropy_depth.zig").governFirst(e, s, &who, reach == .head and e.cfg.node_probabilities);
    if (!try @import("block_pay.zig").payAlone(e, s, who.draft_room, d, e.live.items.len + @max(1, e.arriving.*))) return 0;
    return d;
}

/// Whether the backend can run a prompt pass a chunk at a time between rounds (`fillStream`).
pub fn fills(e: *const Engine) bool {
    return e.backend.vtable.prefill_step != null;
}

/// One chunk of a stream's prompt pass; true once the stream is opened and joins the next round.
pub fn fillStream(e: *Engine, s: *Stream, first: bool) !bool {
    return fillStreamCommitted(e, s, first, null, 0);
}

/// One chunk of a stream's prompt pass, at most `max_rows` rows (0: the engine's own cut); true once opened.
pub fn fillStreamCommitted(e: *Engine, s: *Stream, first: bool, hook: ?be.Committed, max_rows: u32) !bool {
    try e.settle(); // no prompt work beside a pipelined round in flight
    _ = e.arena.reset(.retain_capacity);
    if (first) try trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) });
    const chunk = e.backend.vtable.prefill_step orelse return error.NoPrefillSteps;
    const done = chunk(e.backend.ptr, s, max_rows) catch |err| {
        if (err == error.Cancelled) e.backend.release(s); // the host finishes a cancelled stream without the core
        return err;
    };
    if (!done) return false;
    try openedCommitted(e, s, .rule, hook);
    return true;
}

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

/// Streams a backend prefills in one pass at most (default OFF preserves 16; TF_THOR_V15_PREFILL_MANY=1 unlocks 64).
pub const max_together = 16;
pub const max_together_v15 = 64;
pub const v15_prefill_many_env = "TF_THOR_V15_PREFILL_MANY";

pub fn v15PrefillManyEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn v15PrefillManyEnabled() bool {
    const v = if (std.c.getenv(v15_prefill_many_env)) |p| std.mem.span(p) else null;
    return v15PrefillManyEnabledFor(v);
}

pub fn maxTogetherFor(v15_many: bool) usize {
    return if (v15_many) max_together_v15 else max_together;
}

pub fn maxTogether() usize {
    return maxTogetherFor(v15PrefillManyEnabled());
}

/// `add` for several streams, in one pass when the backend takes them; `errs[i]`: its error; `done[i]`: its prompt ran.
pub fn addStreams(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool) void {
    for (errs) |*x| x.* = null;
    for (done) |*d| d.* = false;
    const many = e.backend.vtable.prefill_many orelse return addEach(e, ss, errs, done);
    if (ss.len < 2 or ss.len > maxTogether()) return addEach(e, ss, errs, done);
    _ = e.arena.reset(.retain_capacity);
    for (ss) |s| trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) }) catch {};
    const together = many(e.backend.ptr, ss) catch |err| blk: { // one stream's refusal is its own: each goes alone
        std.log.warn("{d} prompts together: {s}; each goes alone", .{ ss.len, @errorName(err) });
        break :blk false;
    };
    if (!together) return addEach(e, ss, errs, done);
    for (done) |*d| d.* = true;
    for (ss, errs) |s, *x| opened(e, s) catch |err| { // a stream cancelled in the pass gets no first token
        x.* = err;
    };
}

/// Pure helper for `batchable` (host-testable across default OFF and V15-C1 ON).
pub fn batchableFor(many_rows: u32, s: *const Stream, v15_many: bool) bool {
    if (many_rows == 0 or s.images.len != 0) return false;
    if (!v15_many) return s.prompt_len <= many_rows and s.reuse.saved == null;
    if (s.reuse.marks.len != 0) return false;
    if (s.reuse.saved != null) {
        return s.prompt_len > s.reuse.at and s.prompt_len - s.reuse.at <= many_rows;
    }
    return s.prompt_len <= many_rows;
}

/// Whether `s` may join a batched prompt pass beside chunked fills: short, text only, nothing kept to resume from
/// (or under TF_THOR_V15_PREFILL_MANY=1, a resumed suffix of <= many_rows tokens with no marks).
pub fn batchable(e: *const Engine, s: *const Stream) bool {
    return batchableFor(e.backend.vtable.many_rows, s, v15PrefillManyEnabled());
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
    s.context.shrinkRetainingCapacity(s.prompt_len);
    s.rows.clearRetainingCapacity();
    s.pending = null;
    s.cache_len = s.prompt_len;
    const position: u64 = s.prompt_len;
    const drawn = try e.drawFirst(s, position);
    var feed: Feed = .{ .handle = drawn };
    if (try e.forcedNext(s)) |t| feed = .{ .value = t };
    var asked: ?u32 = null;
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
    } else if (e.cfg.pipelined and s.logprobs == null and s.grammar == null) {
        try e.queueNext(s, feed);
    }
    const value = try e.readFeed(feed);
    if (asked) |d| try trail.event(e, &.{ f("ev", str("draft")), f("stream", str(s.id)), f("depth", int(d)), f("position", int(position + 1)), f("follow", .{ .u32s = &.{value} }), f("rows", .null) });
    if (e.log != null) {
        const first = if (feed == .handle) value else try e.backend.read(drawn);
        try trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(first)), f("token", int(value)) });
    }
    var first_row: [1]LogRow = undefined;
    if (s.logprobs != null) first_row[0] = (try e.backend.firstRow(s)).forToken(value);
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
    try e.live.append(e.gpa, s);
}

/// The first drafts' depth for `reach`.
pub fn firstDepth(e: *Engine, s: *Stream, reach: Reach) !u32 {
    var who = win.who(s);
    const d = if (reach == .head and e.cfg.node_probabilities) try e.rule.headDepth(&who, null, win.probe(e)) else try e.rule.depth(who);
    const cap = if (e.live.items.len > 0) e.cfg.sharedCapFor(e.live.items.len + 1) else 0;
    return @intCast(if (cap > 0) @min(d, cap) else d); // joins a shared round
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

test "V15-C1 prefill_many intake policy: default OFF keeps 16/no-reuse, ON unlocks 64 and resumed suffix <= many_rows" {
    try std.testing.expect(!v15PrefillManyEnabledFor(null));
    try std.testing.expect(!v15PrefillManyEnabledFor("0"));
    try std.testing.expect(v15PrefillManyEnabledFor("1"));
    try std.testing.expect(v15PrefillManyEnabledFor("true"));
    try std.testing.expectEqual(@as(usize, 16), maxTogetherFor(false));
    try std.testing.expectEqual(@as(usize, 64), maxTogetherFor(true));

    var saved_token: u8 = 0;
    const marks = [_]u32{64};
    var s: Stream = undefined;
    s.images = &.{};
    s.prompt_len = 2500;
    s.reuse = .{ .saved = &saved_token, .at = 2048, .marks = &.{} };

    // Legacy OFF rejects any resumed stream.
    try std.testing.expect(!batchableFor(512, &s, false));
    // V15 ON allows resumed stream when prompt_len - at <= many_rows and marks is empty.
    try std.testing.expect(batchableFor(512, &s, true));
    // Rejects when marks are non-empty or suffix exceeds many_rows or at >= prompt_len.
    s.reuse.marks = &marks;
    try std.testing.expect(!batchableFor(512, &s, true));
    s.reuse.marks = &.{};
    s.prompt_len = 2048 + 513;
    try std.testing.expect(!batchableFor(512, &s, true));
    s.prompt_len = 2048;
    try std.testing.expect(!batchableFor(512, &s, true));
    // Fresh stream checks prompt_len <= many_rows.
    s.reuse = .{};
    s.prompt_len = 512;
    try std.testing.expect(batchableFor(512, &s, false));
    try std.testing.expect(batchableFor(512, &s, true));
    s.prompt_len = 513;
    try std.testing.expect(!batchableFor(512, &s, true));
}

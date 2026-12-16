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

/// Streams a backend prefills in one pass at most (default OFF preserves 16; V15/V16.1/V16.3 unlocks 64).
pub const max_together = 16;
pub const max_together_v15 = 64;
pub const v15_prefill_many_env = "TF_THOR_V15_PREFILL_MANY";
pub const v161_prefill_many_env = "TF_THOR_V161_PREFILL_MANY";
pub const v163_prefill_many_env = "TF_THOR_V163_PREFILL_MANY";

pub fn v15PrefillManyEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn v161PrefillManyEnabledFor(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn v163PrefillManyEnabledFor(v: ?[]const u8) bool {
    return v161PrefillManyEnabledFor(v);
}

pub fn v15PrefillManyEnabled() bool {
    const v = if (std.c.getenv(v15_prefill_many_env)) |p| std.mem.span(p) else null;
    return v15PrefillManyEnabledFor(v);
}

pub fn v161PrefillManyEnabled() bool {
    const v = if (std.c.getenv(v161_prefill_many_env)) |p| std.mem.span(p) else null;
    return v161PrefillManyEnabledFor(v);
}

pub fn v163PrefillManyEnabled() bool {
    const v = if (std.c.getenv(v163_prefill_many_env)) |p| std.mem.span(p) else null;
    return v163PrefillManyEnabledFor(v);
}

pub fn prefillManyPolicyEnabledFor(v15_v: ?[]const u8, v161_v: ?[]const u8) bool {
    return v161PrefillManyEnabledFor(v161_v) or v15PrefillManyEnabledFor(v15_v);
}

pub fn prefillManyPolicyAllFor(v15_v: ?[]const u8, v161_v: ?[]const u8, v163_v: ?[]const u8) bool {
    return v163PrefillManyEnabledFor(v163_v) or prefillManyPolicyEnabledFor(v15_v, v161_v);
}

pub fn maxTogetherFor(many_enabled: bool) usize {
    return if (many_enabled) max_together_v15 else max_together;
}

pub fn maxTogether() usize {
    return maxTogetherFor(v163PrefillManyEnabled() or v161PrefillManyEnabled() or v15PrefillManyEnabled());
}

/// `add` for several streams, in one pass when the backend takes them; `errs[i]`: its error; `done[i]`: its prompt ran.
/// `done_or_opts` accepts either `[]bool` (legacy callers) or `.{ .done = []bool, .committed = ?be.Committed }` so hosts
/// can deliver committed first tokens immediately before batched initial drafting runs under V16.1/V16.3.
pub fn addStreams(e: *Engine, ss: []const *Stream, errs: []?anyerror, done_or_opts: anytype) void {
    const T = @TypeOf(done_or_opts);
    switch (@typeInfo(T)) {
        .@"struct" => addStreamsCommitted(e, ss, errs, done_or_opts.done, done_or_opts.committed),
        else => addStreamsCommitted(e, ss, errs, done_or_opts, null),
    }
}

pub fn addStreamsCommitted(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool, hook: ?be.Committed) void {
    const v163_many = v163PrefillManyEnabled();
    addStreamsWithPolicy(e, ss, errs, done, hook, v161PrefillManyEnabled() or v163_many, v163_many);
}

pub fn addStreamsWith(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool, hook: ?be.Committed, v161_many: bool) void {
    addStreamsWithPolicy(e, ss, errs, done, hook, v161_many, false);
}

pub fn addStreamsWithPolicy(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool, hook: ?be.Committed, v161_many: bool, v163_many: bool) void {
    for (errs) |*x| x.* = null;
    for (done) |*d| d.* = false;
    const fallback_hook: ?be.Committed = if (v163_many) hook else null;
    const many = e.backend.vtable.prefill_many orelse return addEach(e, ss, errs, done, fallback_hook);
    if (ss.len < 2 or ss.len > maxTogetherFor(v163_many or v161_many or v15PrefillManyEnabled())) return addEach(e, ss, errs, done, fallback_hook);
    _ = e.arena.reset(.retain_capacity);
    for (ss) |s| trail.event(e, &.{ f("ev", str("add")), f("stream", str(s.id)) }) catch {};
    const together = many(e.backend.ptr, ss) catch |err| blk: { // one stream's refusal is its own: each goes alone
        std.log.warn("{d} prompts together: {s}; each goes alone", .{ ss.len, @errorName(err) });
        break :blk false;
    };
    if (!together) return addEach(e, ss, errs, done, fallback_hook);
    for (done) |*d| d.* = true;
    if (!v161_many and !v163_many) {
        for (ss, errs) |s, *x| opened(e, s) catch |err| { // a stream cancelled in the pass gets no first token
            x.* = err;
        };
        return;
    }
    openedMany(e, ss, errs, hook);
}

/// Pure helper for `batchable` (host-testable across default OFF and V15/V16.1 ON).
pub fn batchableFor(many_rows: u32, s: *const Stream, many_enabled: bool) bool {
    return batchableForPolicy(many_rows, s, many_enabled, false);
}

/// Pure helper for `batchable` with explicit `allow_marks` (V16.3 allows short prompts with prompt-cache marks).
pub fn batchableForPolicy(many_rows: u32, s: *const Stream, many_enabled: bool, allow_marks: bool) bool {
    if (many_rows == 0 or s.images.len != 0) return false;
    if (!many_enabled) return s.prompt_len <= many_rows and s.reuse.saved == null;
    if (!allow_marks and s.reuse.marks.len != 0) return false;
    if (s.reuse.saved != null) {
        return s.prompt_len > s.reuse.at and s.prompt_len - s.reuse.at <= many_rows;
    }
    return s.prompt_len <= many_rows;
}

/// Whether `s` may join a batched prompt pass beside chunked fills: short, text only, nothing kept to resume from
/// (under V15/V16.1: resumed suffix <= many_rows with no marks; under V16.3: short suffix <= many_rows even with marks).
pub fn batchable(e: *const Engine, s: *const Stream) bool {
    const v163 = v163PrefillManyEnabled();
    return batchableForPolicy(e.backend.vtable.many_rows, s, v163 or v161PrefillManyEnabled() or v15PrefillManyEnabled(), v163);
}

fn addEach(e: *Engine, ss: []const *Stream, errs: []?anyerror, done: []bool, hook: ?be.Committed) void {
    for (ss, errs, done) |s, *x, *d| {
        const early_hook = !s.promptOnly() and e.backend.first_before_draft and e.cfg.family_mtp and s.drafts;
        addNoted(e, s, hook, d) catch |err| {
            x.* = err;
            continue;
        };
        if (hook) |h| if (!early_hook) h.call(h.ptr);
    }
}

/// V16.1 batched post-prefill open: commit every first token, immediately invoke the delivery hook,
/// then draft all continuing drafting streams in ONE batched `draftIn` call sized for `total_live`.
fn openedMany(e: *Engine, ss: []const *Stream, errs: []?anyerror, hook: ?be.Committed) void {
    std.debug.assert(ss.len <= max_together_v15);
    var values: [max_together_v15]u32 = undefined;
    var active: [max_together_v15]bool = @splat(false);
    var live_adding: usize = 0;

    // Phase 1: Draw and commit the first token for every stream in the batch.
    for (ss, errs, 0..) |s, *x, i| {
        commitOpenedOne(e, s, &values[i], &active[i]) catch |err| {
            x.* = err;
            continue;
        };
        if (active[i]) live_adding += 1;
    }

    // Phase 2: Deliver all committed first tokens to clients BEFORE any initial drafting runs.
    if (hook) |h| h.call(h.ptr);

    // Phase 3: Re-check cancels, size uniform initial drafts for full concurrency, and draft in ONE batched call.
    const total_live = e.live.items.len + live_adding;
    var draft_idx: [max_together_v15]usize = undefined;
    var draft_reqs: [max_together_v15]be.DraftRequest = undefined;
    var n_draft: usize = 0;
    var live_idx: [max_together_v15]usize = undefined;
    var n_live_ready: usize = 0;

    for (ss, errs, 0..) |s, *x, i| {
        if (!active[i]) continue;
        if (s.isCancelled()) {
            e.release(s);
            x.* = error.Cancelled;
            active[i] = false;
            continue;
        }
        if (e.cfg.family_mtp and s.drafts) {
            const wanted = firstDepthFor(e, s, .rule, total_live) catch |err| {
                x.* = err;
                active[i] = false;
                continue;
            };
            const position: u64 = s.prompt_len;
            draft_idx[n_draft] = i;
            draft_reqs[n_draft] = .{
                .stream = s,
                .follow = &.{},
                .first = .{ .value = values[i] },
                .rows = null,
                .start = s.prompt_len,
                .position = position + 1,
                .depth = wanted,
            };
            n_draft += 1;
        } else if (e.cfg.pipelined and s.logprobs == null and s.grammar == null) {
            e.queueNext(s, .{ .value = values[i] }) catch |err| {
                x.* = err;
                active[i] = false;
                continue;
            };
            live_idx[n_live_ready] = i;
            n_live_ready += 1;
        } else {
            live_idx[n_live_ready] = i;
            n_live_ready += 1;
        }
    }

    if (e.live.ensureUnusedCapacity(e.gpa, n_live_ready + n_draft)) |_| {
        for (live_idx[0..n_live_ready]) |i| e.live.appendAssumeCapacity(ss[i]);
    } else |err| {
        for (live_idx[0..n_live_ready]) |i| errs[i] = err;
        for (draft_idx[0..n_draft]) |i| errs[i] = err;
        return;
    }

    if (n_draft == 0) return;

    const prepared = @import("root_copy.zig").prepare(e, draft_reqs[0..n_draft]) catch |err| {
        for (draft_idx[0..n_draft]) |i| errs[i] = err;
        return;
    };
    if (e.backend.draftIn(e.arena.allocator(), prepared)) |_| {
        for (draft_idx[0..n_draft], prepared) |i, req| {
            const s = ss[i];
            const position: u64 = s.prompt_len;
            const held_depth = req.heldDepth(e.backend);
            s.dropHeld(e.gpa);
            s.next = .{ .count = held_depth };
            if (held_depth > 0) if (e.backend.vtable.tree) |tree| {
                if (tree(e.backend.ptr, s, e.gpa)) |held_opt| {
                    if (held_opt) |held| s.next = held;
                } else |err| {
                    errs[i] = err;
                    continue;
                }
            };
            trail.event(e, &.{
                f("ev", str("draft")),
                f("stream", str(s.id)),
                f("depth", int(req.depth)),
                f("position", int(position + 1)),
                f("follow", .{ .u32s = &.{values[i]} }),
                f("rows", .null),
            }) catch |err| {
                errs[i] = err;
                continue;
            };
            e.live.appendAssumeCapacity(s);
        }
    } else |err| {
        for (draft_idx[0..n_draft]) |i| {
            const s = ss[i];
            if (err == error.Cancelled) e.release(s);
            errs[i] = err;
        }
    }
}

fn commitOpenedOne(e: *Engine, s: *Stream, out_value: *u32, out_active: *bool) !void {
    out_active.* = false;
    if (s.promptOnly()) {
        if (s.isCancelled()) {
            e.backend.release(s);
            return error.Cancelled;
        }
        s.cache_len = s.prompt_len;
        s.pending = null;
        return;
    }
    if (s.isCancelled()) {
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
    const value = try e.readFeed(feed);
    if (e.log != null) {
        const actual = if (feed == .handle) value else try e.backend.read(drawn);
        try trail.event(e, &.{ f("ev", str("first")), f("stream", str(s.id)), f("position", int(position)), f("drawn", int(actual)), f("token", int(value)) });
    }
    var row: [1]LogRow = undefined;
    if (s.logprobs != null) row[0] = (try e.backend.firstRow(s)).forToken(value);
    _ = try s.commit(e.gpa, &.{value}, if (s.logprobs != null) &row else &.{});
    s.pending = value;
    if (s.finished) {
        // The host will not discard a finished stream if tracing fails.
        defer e.release(s);
        try trail.resolve(e);
        try trail.finish(e, s);
        return;
    }
    try trail.resolve(e);
    out_value.* = value;
    out_active.* = true;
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

/// The first drafts' depth for `reach`, sized for `e.live.items.len + 1` streams.
pub fn firstDepth(e: *Engine, s: *Stream, reach: Reach) !u32 {
    return firstDepthFor(e, s, reach, e.live.items.len + 1);
}

/// The first drafts' depth for `reach` when joining a concurrent batch of `total_live` streams.
pub fn firstDepthFor(e: *Engine, s: *Stream, reach: Reach, total_live: usize) !u32 {
    var who = win.who(s);
    const d = if (reach == .head and e.cfg.node_probabilities) try e.rule.headDepth(&who, null, win.probe(e)) else try e.rule.depth(who);
    const cap = if (total_live > 1) e.cfg.sharedCapFor(total_live) else 0;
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

test "V16.1 TF_THOR_V161_PREFILL_MANY standalone gating preserves V15 OFF/ON invariance" {
    try std.testing.expect(!v161PrefillManyEnabledFor(null));
    try std.testing.expect(!v161PrefillManyEnabledFor("0"));
    try std.testing.expect(!v161PrefillManyEnabledFor("false"));
    try std.testing.expect(v161PrefillManyEnabledFor("1"));
    try std.testing.expect(v161PrefillManyEnabledFor("true"));
    try std.testing.expect(v161PrefillManyEnabledFor("TRUE"));
    try std.testing.expect(v161PrefillManyEnabledFor("on"));
    try std.testing.expect(v161PrefillManyEnabledFor("ON"));

    try std.testing.expect(!prefillManyPolicyEnabledFor(null, null));
    try std.testing.expect(!prefillManyPolicyEnabledFor("0", "0"));
    try std.testing.expect(prefillManyPolicyEnabledFor("1", null));
    try std.testing.expect(prefillManyPolicyEnabledFor(null, "1"));
    try std.testing.expect(prefillManyPolicyEnabledFor("0", "on"));
}

test "V16.1 addStreams batches draftIn into 1 call, delivers first tokens before drafting, and keeps Plain === Spec parity" {
    const a = std.testing.allocator;
    const Config = @import("config.zig").Config;
    const fake = @import("fake.zig");

    const Probe = struct {
        target: fake.Fake = .{ .gpa = a },
        table: be.Backend.VTable = undefined,
        hooks: usize = 0,
        draft_calls: usize = 0,
        draft_batch_len: usize = 0,
        depths: [8]u32 = @splat(0),
        hooks_seen_in_draft: usize = 0,
        committed_seen_in_draft: usize = 0,
        releases: usize = 0,
        fail_draft: bool = false,
        cancel_after_hook_stream: ?*Stream = null,

        fn backend(p: *@This()) be.Backend {
            p.table = p.target.batched().vtable.*;
            p.table.draft = draft;
            p.table.release = release;
            return .{ .ptr = &p.target, .vtable = &p.table, .first_before_draft = true };
        }
        fn self(ptr: *anyopaque) *@This() {
            const t: *fake.Fake = @ptrCast(@alignCast(ptr));
            return @fieldParentPtr("target", t);
        }
        fn draft(ptr: *anyopaque, reqs: []const be.DraftRequest) anyerror!void {
            const p = self(ptr);
            p.draft_calls += 1;
            p.draft_batch_len = @max(p.draft_batch_len, reqs.len);
            p.hooks_seen_in_draft = p.hooks;
            var committed: usize = 0;
            for (reqs, 0..) |r, i| {
                if (i < p.depths.len) p.depths[i] = r.depth;
                if (r.stream.emitted().len == 1) committed += 1;
            }
            p.committed_seen_in_draft = committed;
            if (p.fail_draft) return error.InitialDraftFailed;
            try p.target.backend().draft(reqs);
        }
        fn release(ptr: *anyopaque, s: *Stream) void {
            const p = self(ptr);
            p.releases += 1;
            p.target.backend().release(s);
        }
        fn onHook(ptr: *anyopaque) void {
            const p: *@This() = @ptrCast(@alignCast(ptr));
            p.hooks += 1;
        }
        fn isCancelled(ptr: *anyopaque) bool {
            const p: *@This() = @ptrCast(@alignCast(ptr));
            return p.hooks > 0 and p.cancel_after_hook_stream != null;
        }
    };

    const p0 = [_]u32{ 3, 1, 4 };
    const p1 = [_]u32{ 2, 7, 1, 8 };
    const p2 = [_]u32{ 5, 9, 2, 6, 5 };
    const p3 = [_]u32{ 8, 9, 7 };
    const prompts = [_][]const u32{ &p0, &p1, &p2, &p3 };

    // 1. V16.1 ON: 4 drafting streams -> 1 batched draftIn(len=4), uniform sharedCapFor(4)=3, hook fires BEFORE draftIn!
    const high_prior = [_]f64{ 0.99, 0.99, 0.99, 0.99, 0.99 };
    {
        var probe: Probe = .{};
        defer probe.target.deinit();
        var cfg = try Config.init(a, .{
            .exact_width = 16,
            .hidden_rows = true,
            .mtp = true,
            .speculate = true,
            .drafts = 15,
            .draft_prior = &high_prior,
            .shared_depth_ladder = .{ 15, 3, 2, 2, 2, 2 },
        }, 16, 15);
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(a, &cfg, probe.backend(), clock.clock());
        defer e.deinit();

        var streams: [4]Stream = undefined;
        var ptrs: [4]*Stream = undefined;
        for (&streams, &ptrs, prompts) |*s, *sp, pr| {
            s.* = try Stream.init(a, .{ .id = "s", .prompt = pr, .max_new = 8, .drafts = true });
            sp.* = s;
        }
        defer for (&streams) |*s| s.deinit(a);

        var errs: [4]?anyerror = undefined;
        var done: [4]bool = undefined;
        addStreamsWith(&e, &ptrs, &errs, &done, .{ .ptr = &probe, .call = Probe.onHook }, true);

        try std.testing.expectEqual(@as(usize, 1), probe.target.many_passes);
        try std.testing.expectEqual(@as(usize, 1), probe.hooks);
        try std.testing.expectEqual(@as(usize, 1), probe.draft_calls);
        try std.testing.expectEqual(@as(usize, 4), probe.draft_batch_len);
        try std.testing.expectEqual(@as(usize, 1), probe.hooks_seen_in_draft);
        try std.testing.expectEqual(@as(usize, 4), probe.committed_seen_in_draft);
        try std.testing.expectEqual(@as(usize, 4), e.activeCount());
        for (errs, done, &streams, prompts, 0..) |err, d, *s, pr, i| {
            try std.testing.expect(err == null);
            try std.testing.expect(d);
            try std.testing.expectEqual(@as(u32, 3), probe.depths[i]); // uniform sharedCapFor(4) = ladder[1] = 3, NOT 5/15!
            try std.testing.expectEqual(@as(usize, 1), s.emitted().len);
            try std.testing.expectEqual(fake.next(pr, null, pr.len), s.emitted()[0]);
        }
        for (&streams) |*s| e.discard(s);
        try std.testing.expectEqual(@as(usize, 4), probe.releases);
    }

    // 2. Legacy OFF (v161_many = false): preserves exact serial opened(e, s) behavior (4 serial draftIn calls, hook unused).
    {
        var probe: Probe = .{};
        defer probe.target.deinit();
        var cfg = try Config.init(a, .{
            .exact_width = 16,
            .hidden_rows = true,
            .mtp = true,
            .speculate = true,
            .drafts = 15,
            .draft_prior = &high_prior,
            .shared_depth_ladder = .{ 15, 3, 2, 2, 2, 2 },
        }, 16, 15);
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(a, &cfg, probe.backend(), clock.clock());
        defer e.deinit();

        var streams: [4]Stream = undefined;
        var ptrs: [4]*Stream = undefined;
        for (&streams, &ptrs, prompts) |*s, *sp, pr| {
            s.* = try Stream.init(a, .{ .id = "s", .prompt = pr, .max_new = 8, .drafts = true });
            sp.* = s;
        }
        defer for (&streams) |*s| s.deinit(a);

        var errs: [4]?anyerror = undefined;
        var done: [4]bool = undefined;
        addStreamsWith(&e, &ptrs, &errs, &done, .{ .ptr = &probe, .call = Probe.onHook }, false);

        try std.testing.expectEqual(@as(usize, 0), probe.hooks);
        try std.testing.expectEqual(@as(usize, 4), probe.draft_calls);
        try std.testing.expectEqual(@as(usize, 1), probe.draft_batch_len);
        for (&streams) |*s| e.discard(s);
        try std.testing.expectEqual(@as(usize, 4), probe.releases);
    }

    // 3. Plain mode + terminal (max_new=1 & EOS) + post-delivery cancel: 0 drafts for Plain/terminal/cancelled, exact Plain === Spec!
    {
        var probe: Probe = .{};
        defer probe.target.deinit();
        var cfg = try Config.init(a, .{
            .exact_width = 16,
            .hidden_rows = true,
            .mtp = true,
            .speculate = true,
            .drafts = 7,
        }, 16, 7);
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(a, &cfg, probe.backend(), clock.clock());
        defer e.deinit();

        const eos_tok = fake.next(&p2, null, p2.len);
        var s_plain = try Stream.init(a, .{ .id = "plain", .prompt = &p0, .max_new = 8, .drafts = false });
        defer s_plain.deinit(a);
        var s_max1 = try Stream.init(a, .{ .id = "max1", .prompt = &p1, .max_new = 1, .drafts = true });
        defer s_max1.deinit(a);
        var s_eos = try Stream.init(a, .{ .id = "eos", .prompt = &p2, .max_new = 8, .eos = &.{eos_tok}, .drafts = true });
        defer s_eos.deinit(a);
        var s_canc = try Stream.init(a, .{
            .id = "canc",
            .prompt = &p3,
            .max_new = 8,
            .drafts = true,
            .cancel_check = .{ .ptr = &probe, .check = Probe.isCancelled },
        });
        defer s_canc.deinit(a);
        probe.cancel_after_hook_stream = &s_canc;

        const ptrs = [_]*Stream{ &s_plain, &s_max1, &s_eos, &s_canc };
        var errs: [4]?anyerror = undefined;
        var done: [4]bool = undefined;
        addStreamsWith(&e, &ptrs, &errs, &done, .{ .ptr = &probe, .call = Probe.onHook }, true);

        try std.testing.expect(errs[0] == null);
        try std.testing.expect(errs[1] == null);
        try std.testing.expect(errs[2] == null);
        try std.testing.expectEqual(@as(?anyerror, error.Cancelled), errs[3]);
        try std.testing.expectEqual(@as(usize, 0), probe.draft_calls);
        try std.testing.expect(s_max1.finished);
        try std.testing.expect(s_eos.finished);
        try std.testing.expectEqual(@as(usize, 1), e.activeCount()); // only s_plain stays live
        try std.testing.expectEqual(@as(usize, 3), probe.releases); // s_max1, s_eos, s_canc released once each
        try std.testing.expectEqual(fake.next(&p0, null, p0.len), s_plain.emitted()[0]);
        e.discard(&s_plain);
        try std.testing.expectEqual(@as(usize, 4), probe.releases);
    }

    // 4. Backward-compatible `addStreams(ss, errs, done)` ([]bool) compiles and runs cleanly.
    {
        var probe: Probe = .{};
        defer probe.target.deinit();
        var cfg = try Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 8, 0);
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(a, &cfg, probe.backend(), clock.clock());
        defer e.deinit();
        var s0 = try Stream.init(a, .{ .id = "a", .prompt = &p0, .max_new = 2, .drafts = false });
        defer s0.deinit(a);
        var s1 = try Stream.init(a, .{ .id = "b", .prompt = &p1, .max_new = 2, .drafts = false });
        defer s1.deinit(a);
        const ptrs = [_]*Stream{ &s0, &s1 };
        var errs: [2]?anyerror = undefined;
        var done: [2]bool = undefined;
        e.addStreams(&ptrs, &errs, &done);
        try std.testing.expect(errs[0] == null and errs[1] == null);
        try std.testing.expect(done[0] and done[1]);
        e.discard(&s0);
        e.discard(&s1);
    }
}

test "V16.3 TF_THOR_V163_PREFILL_MANY policy allows short prompts with reuse.marks while keeping default OFF invariant" {
    try std.testing.expect(!v163PrefillManyEnabledFor(null));
    try std.testing.expect(!v163PrefillManyEnabledFor("0"));
    try std.testing.expect(!v163PrefillManyEnabledFor("false"));
    try std.testing.expect(v163PrefillManyEnabledFor("1"));
    try std.testing.expect(v163PrefillManyEnabledFor("true"));
    try std.testing.expect(v163PrefillManyEnabledFor("ON"));

    try std.testing.expect(!prefillManyPolicyAllFor(null, null, null));
    try std.testing.expect(!prefillManyPolicyAllFor("0", "0", "0"));
    try std.testing.expect(prefillManyPolicyAllFor(null, null, "1"));

    var saved_token: u8 = 0;
    const marks = [_]u32{ 15, 59 };
    const img = [_]sm.Image{.{ .pixels = &.{}, .gh = 1, .gw = 1, .at = 0, .tokens = 1 }};
    var s: Stream = undefined;
    s.images = &.{};
    s.prompt_len = 60;
    s.reuse = .{ .saved = &saved_token, .at = 15, .marks = &marks };

    // Default OFF and V15/V16.1 (allow_marks=false) reject non-empty reuse.marks (100% V16.2 invariant).
    try std.testing.expect(!batchableForPolicy(512, &s, false, false));
    try std.testing.expect(!batchableForPolicy(512, &s, true, false));
    // V16.3 (allow_marks=true) admits short resumed suffix (45 <= 512) even with reuse.marks.len >= 1!
    try std.testing.expect(batchableForPolicy(512, &s, true, true));

    // Fresh short prompt with fork/tail marks also admitted under V16.3, rejected when > many_rows.
    s.reuse = .{ .saved = null, .at = 0, .marks = &marks };
    try std.testing.expect(batchableForPolicy(512, &s, true, true));
    s.prompt_len = 513;
    try std.testing.expect(!batchableForPolicy(512, &s, true, true));

    // Resumed suffix > many_rows rejected even under V16.3.
    s.prompt_len = 2048 + 513;
    s.reuse = .{ .saved = &saved_token, .at = 2048, .marks = &marks };
    try std.testing.expect(!batchableForPolicy(512, &s, true, true));

    // Images always rejected even under V16.3.
    s.prompt_len = 60;
    s.reuse = .{ .saved = null, .at = 0, .marks = &marks };
    s.images = &img;
    try std.testing.expect(!batchableForPolicy(512, &s, true, true));
}

test "V16.3 addEach fallback delivers hook immediately per stream before next prefill while default OFF keeps hook null" {
    const a = std.testing.allocator;
    const Config = @import("config.zig").Config;
    const fake = @import("fake.zig");

    const Probe = struct {
        target: fake.Fake = .{ .gpa = a },
        table: be.Backend.VTable = undefined,
        prefills: usize = 0,
        hooks: usize = 0,
        hooks_seen_at_prefill: [4]usize = @splat(0),
        hooks_seen_at_draft: [4]usize = @splat(0),
        drafts: usize = 0,

        fn backend(p: *@This()) be.Backend {
            p.table = p.target.batched().vtable.*;
            p.table.prefill_many = refuseMany;
            p.table.prefill = prefillOne;
            p.table.draft = draftOne;
            return .{ .ptr = &p.target, .vtable = &p.table, .first_before_draft = true };
        }
        fn self(ptr: *anyopaque) *@This() {
            const t: *fake.Fake = @ptrCast(@alignCast(ptr));
            return @fieldParentPtr("target", t);
        }
        fn refuseMany(_: *anyopaque, _: []const *Stream) anyerror!bool {
            return false;
        }
        fn prefillOne(ptr: *anyopaque, s: *Stream) anyerror!void {
            const p = self(ptr);
            if (p.prefills < p.hooks_seen_at_prefill.len) p.hooks_seen_at_prefill[p.prefills] = p.hooks;
            p.prefills += 1;
            try p.target.backend().prefill(s);
        }
        fn draftOne(ptr: *anyopaque, reqs: []const be.DraftRequest) anyerror!void {
            const p = self(ptr);
            if (p.drafts < p.hooks_seen_at_draft.len) p.hooks_seen_at_draft[p.drafts] = p.hooks;
            p.drafts += 1;
            try p.target.backend().draft(reqs);
        }
        fn onHook(ptr: *anyopaque) void {
            const p: *@This() = @ptrCast(@alignCast(ptr));
            p.hooks += 1;
        }
    };

    const p0 = [_]u32{ 3, 1, 4 };
    const p1 = [_]u32{ 2, 7, 1, 8 };
    const p2 = [_]u32{ 5, 9, 2, 6 };
    const prompts = [_][]const u32{ &p0, &p1, &p2 };

    // 1. V16.3 ON (v163_many=true): when prefill_many returns false, addEach fires hook immediately per stream
    // BEFORE its own draftIn AND BEFORE the next stream's prefill runs!
    {
        var probe: Probe = .{};
        defer probe.target.deinit();
        var cfg = try Config.init(a, .{
            .exact_width = 16,
            .hidden_rows = true,
            .mtp = true,
            .speculate = true,
            .drafts = 7,
        }, 16, 7);
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(a, &cfg, probe.backend(), clock.clock());
        defer e.deinit();

        var streams: [3]Stream = undefined;
        var ptrs: [3]*Stream = undefined;
        for (&streams, &ptrs, prompts, 0..) |*s, *sp, pr, i| {
            // Mix drafting (0, 2) and plain (1) to verify both early_hook and post-addNoted delivery.
            s.* = try Stream.init(a, .{ .id = "fb", .prompt = pr, .max_new = 4, .drafts = (i != 1) });
            sp.* = s;
        }
        defer for (&streams) |*s| s.deinit(a);

        var errs: [3]?anyerror = undefined;
        var done: [3]bool = undefined;
        addStreamsWithPolicy(&e, &ptrs, &errs, &done, .{ .ptr = &probe, .call = Probe.onHook }, true, true);

        try std.testing.expectEqual(@as(usize, 3), probe.prefills);
        try std.testing.expectEqual(@as(usize, 3), probe.hooks);
        // Before stream 0 prefill: 0 hooks; before stream 1 prefill: 1 hook; before stream 2 prefill: 2 hooks!
        try std.testing.expectEqual(@as(usize, 0), probe.hooks_seen_at_prefill[0]);
        try std.testing.expectEqual(@as(usize, 1), probe.hooks_seen_at_prefill[1]);
        try std.testing.expectEqual(@as(usize, 2), probe.hooks_seen_at_prefill[2]);
        // Drafting streams 0 and 2 fired hook BEFORE their own draftIn (1 and 3 respectively)!
        try std.testing.expectEqual(@as(usize, 2), probe.drafts);
        try std.testing.expectEqual(@as(usize, 1), probe.hooks_seen_at_draft[0]);
        try std.testing.expectEqual(@as(usize, 3), probe.hooks_seen_at_draft[1]);
        for (errs, done, &streams) |err, d, *s| {
            try std.testing.expect(err == null);
            try std.testing.expect(d);
            e.discard(s);
        }
    }

    // 2. V16.3 OFF (v163_many=false): addEach keeps legacy null hook behavior (0 hooks fired on fallback).
    {
        var probe: Probe = .{};
        defer probe.target.deinit();
        var cfg = try Config.init(a, .{
            .exact_width = 16,
            .hidden_rows = true,
            .mtp = true,
            .speculate = true,
            .drafts = 7,
        }, 16, 7);
        defer cfg.deinit(a);
        var clock: fake.FixedClock = .{};
        var e = Engine.init(a, &cfg, probe.backend(), clock.clock());
        defer e.deinit();

        var streams: [3]Stream = undefined;
        var ptrs: [3]*Stream = undefined;
        for (&streams, &ptrs, prompts) |*s, *sp, pr| {
            s.* = try Stream.init(a, .{ .id = "leg", .prompt = pr, .max_new = 4, .drafts = true });
            sp.* = s;
        }
        defer for (&streams) |*s| s.deinit(a);

        var errs: [3]?anyerror = undefined;
        var done: [3]bool = undefined;
        addStreamsWithPolicy(&e, &ptrs, &errs, &done, .{ .ptr = &probe, .call = Probe.onHook }, true, false);

        try std.testing.expectEqual(@as(usize, 3), probe.prefills);
        try std.testing.expectEqual(@as(usize, 0), probe.hooks);
        for (&streams) |*s| e.discard(s);
    }
}

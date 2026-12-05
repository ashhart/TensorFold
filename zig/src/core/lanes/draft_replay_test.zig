//! Draft replay: a request replayed from a kept state taken mid-reply re-accepts its drafts and always moves on.
const std = @import("std");
const Config = @import("config.zig").Config;
const Model = @import("config.zig").Model;
const Cost = @import("config.zig").Cost;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const Drafted = @import("drafted.zig").Drafted;
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const fixture = @import("drafted_test.zig");
const dr = @import("drafter.zig");

const gpa = std.testing.allocator;

/// Paths that resume from kept state: MTP (the target's head) and DFlash2's seam (a fake drafter behind Drafted).
const Path = enum { mtp, dflash2 };

/// One step of a run: where the reply stood, what the step emitted, drafted and accepted.
const Step = struct { at: usize, gained: usize, drafted: u64, accepted: u64 };

/// The drafter in front of the fake one, keeping each held round's position and drafts until a step verifies them.
const Seen = struct {
    inner: dr.Drafter,
    position: u64 = 0,
    rounds: std.ArrayList(Held) = .empty,

    const Held = struct { position: u64, drafts: []u32 };

    fn deinit(x: *Seen) void {
        for (x.rounds.items) |r| gpa.free(r.drafts);
        x.rounds.deinit(gpa);
    }

    /// The oldest held round, the next a verify reads; the caller frees its drafts.
    fn take(x: *Seen) ?Held {
        return if (x.rounds.items.len == 0) null else x.rounds.orderedRemove(0);
    }

    fn drafter(x: *Seen) dr.Drafter {
        return .{ .ptr = x, .vtable = &.{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release } };
    }
    fn self(ptr: *anyopaque) *Seen {
        return @ptrCast(@alignCast(ptr));
    }
    fn taps(ptr: *anyopaque) []const u32 {
        const i = self(ptr).inner;
        return i.vtable.taps(i.ptr);
    }
    fn facts(ptr: *anyopaque) dr.Facts {
        const i = self(ptr).inner;
        return i.vtable.facts(i.ptr);
    }
    fn open(ptr: *anyopaque, s: *sm.Stream) anyerror!void {
        const i = self(ptr).inner;
        return i.vtable.open(i.ptr, s);
    }
    fn absorb(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const i = self(ptr).inner;
        return i.vtable.absorb(i.ptr, items);
    }
    fn hold(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const x = self(ptr);
        if (items.len != 1) return error.OneStreamOnly;
        x.position = items[0].position;
        return x.inner.vtable.hold(x.inner.ptr, items);
    }
    fn held(ptr: *anyopaque, streams: []const *sm.Stream, out: []const []u32) anyerror!void {
        const x = self(ptr);
        try x.inner.vtable.held(x.inner.ptr, streams, out);
        try x.rounds.append(gpa, .{ .position = x.position, .drafts = try gpa.dupe(u32, out[0]) });
    }
    fn release(ptr: *anyopaque, s: *sm.Stream) void {
        const i = self(ptr).inner;
        i.vtable.release(i.ptr, s);
    }
};

/// Exact verification: drafts are accepted while each equals the plain decode at `position + j`, none after a miss.
fn leading(plain: []const u32, position: u64, drafts: []const u32) u64 {
    for (drafts, 0..) |d, j| {
        const at = position + j;
        if (at >= plain.len or plain[at] != d) return j;
    }
    return drafts.len;
}

/// A kept state between two steps: its first `at` rows of `context`, the prompt and the reply so far.
const Point = struct { saved: *anyopaque, at: u32, context: []u32 };

const Run = struct {
    tokens: []u32,
    steps: []Step,
    cached: u32,
    fn deinit(r: Run) void {
        gpa.free(r.tokens);
        gpa.free(r.steps);
    }
};

const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
const max_new = 28;

var costs: [16]Cost = undefined;

fn model(path: Path) Model {
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    return switch (path) {
        .mtp => .{ .exact_width = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = true, .batch_rows = 32, .max_streams = 8, .draft_streams = true },
        .dflash2 => fixture.base(),
    };
}

/// One run to its end: restored from `saved`, keeping the cache per step in `points`, handed back after `handback`.
const Opts = struct {
    ask: []const u32 = &prompt,
    new: usize = max_new,
    saved: ?*anyopaque = null, // a kept state of the ask's first `at` tokens, restored by the prompt pass
    at: u32 = 0,
    points: ?*std.ArrayList(Point) = null,
    plain: []const u32, // the plain decode's context: each round's drafts are judged against it
    handback: ?usize = null, // after this step the stream leaves the rounds and comes back: held drafts dropped
};

fn run(path: Path, o: Opts) !Run {
    const ask = o.ask;
    const new = o.new;
    const plain = o.plain;
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var head: fixture.FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var strict: fixture.Strict = .{ .inner = target.backend() };
    defer strict.deinit();
    var seen: Seen = .{ .inner = head.drafter() };
    defer seen.deinit();
    var wrapped = try Drafted.init(gpa, strict.backend(), seen.drafter());
    defer wrapped.deinit();
    var cfg = try Config.init(gpa, if (path == .dflash2) wrapped.facts(model(path)) else model(path), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, if (path == .dflash2) wrapped.backend() else target.backend(), clock.clock());
    defer engine.deinit();
    var lookup = try SuffixLookup.init(gpa, .{ .min_match = 1000 }); // no copies: every draft is the path's own
    defer lookup.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "r", .prompt = ask, .max_new = @intCast(new), .eos = &.{}, .drafts = true, .proposer = lookup.proposer(), .reuse = .{ .saved = o.saved, .at = o.at } });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    var steps: std.ArrayList(Step) = .empty;
    errdefer steps.deinit(gpa);
    while (engine.activeCount() > 0) {
        if (steps.items.len > new + 2) return error.ReplayStalled; // a bounded number of rounds, never a loop
        const before = s.emitted().len;
        const drafted = s.drafted;
        const accepted = s.accepted;
        try engine.step();
        const gained = s.emitted().len - before;
        if (before > 0 and gained == 0 and engine.activeCount() > 0) return error.PositionStuck; // the position moves
        try steps.append(gpa, .{ .at = ask.len + before, .gained = gained, .drafted = s.drafted - drafted, .accepted = s.accepted - accepted });
        if (path == .dflash2 and s.drafted > drafted) { // the round's own drafts, accepted exactly as far as they hold
            const round = seen.take() orelse return error.NoHeldRound;
            defer gpa.free(round.drafts);
            try std.testing.expectEqual(s.drafted - drafted, round.drafts.len);
            try std.testing.expectEqual(leading(plain, round.position, round.drafts), s.accepted - accepted);
        }
        if (o.handback == steps.items.len - 1 and engine.activeCount() > 0) { // the fault: a replay mid-reply
            try std.testing.expect(engine.detach(&s));
            for (seen.rounds.items) |r| gpa.free(r.drafts);
            seen.rounds.clearRetainingCapacity(); // dropped with the round state; the drafter drafts anew
            if (path == .dflash2) try wrapped.adopt(&s);
            try engine.adopt(&s);
        }
        const list = o.points orelse continue;
        const rows = target.cache(&s) orelse continue; // released at its end
        if (s.emitted().len >= new) continue;
        try std.testing.expectEqualSlices(u32, s.context.items[0..rows.len], rows); // only accepted rows are kept
        try list.append(gpa, .{ .saved = try target.save(&s, @intCast(rows.len)), .at = @intCast(rows.len), .context = try gpa.dupe(u32, s.context.items) });
    }
    return .{ .tokens = try gpa.dupe(u32, s.emitted()), .steps = try steps.toOwnedSlice(gpa), .cached = s.cached };
}

/// fake.next's one-token decode after the prompt: the reference every replay must equal.
fn decode() ![]u32 {
    var h: std.ArrayList(u32) = .empty;
    defer h.deinit(gpa);
    try h.appendSlice(gpa, &prompt);
    while (h.items.len - prompt.len < max_new) try h.append(gpa, fake.next(h.items, null, h.items.len));
    return gpa.dupe(u32, h.items[prompt.len..]);
}

fn freePoints(points: *std.ArrayList(Point)) void {
    var any: fake.Fake = .{ .gpa = gpa };
    defer any.deinit();
    for (points.items) |p| {
        any.drop(p.saved);
        gpa.free(p.context);
    }
    points.deinit(gpa);
}

fn replayAll(path: Path) !void {
    const want = try decode();
    defer gpa.free(want);
    const plain = try std.mem.concat(gpa, u32, &.{ &prompt, want }); // the context every run must build
    defer gpa.free(plain);
    var points: std.ArrayList(Point) = .empty;
    defer freePoints(&points);
    const whole = try run(path, .{ .points = &points, .plain = plain });
    defer whole.deinit();
    try std.testing.expectEqualSlices(u32, want, whole.tokens);
    var after_accepts: usize = 0;
    var reaccepted: u64 = 0;
    for (points.items) |p| {
        const done = p.context.len - prompt.len;
        // the uninterrupted run had accepted drafts before this kept state: the replay the fault forces from it
        var accepted_before: u64 = 0;
        for (whole.steps) |st| if (st.at < p.at) {
            accepted_before += st.accepted;
        };
        if (accepted_before > 0) after_accepts += 1;
        const replay = try run(path, .{ .ask = p.context, .new = max_new - done, .saved = p.saved, .at = p.at, .plain = plain });
        defer replay.deinit();
        const fresh = try run(path, .{ .ask = p.context, .new = max_new - done, .plain = plain });
        defer fresh.deinit();
        // every kept row stands, none verified again; the reply is the plain decode's from there on
        try std.testing.expectEqual(p.at, replay.cached);
        try std.testing.expectEqualSlices(u32, want[done..], replay.tokens);
        try std.testing.expectEqualSlices(u32, want[done..], fresh.tokens);
        for (replay.steps) |st| reaccepted += st.accepted;
        // MTP drafts from restored rows, so its rounds equal a fresh run's; `run` checks the drafter's rounds itself
        if (path == .mtp) try expectSameRounds(fresh.steps, replay.steps);
    }
    try std.testing.expect(after_accepts >= 3); // replays from kept states taken after drafts were accepted
    // MTP drafts again from restored rows; the fake drafter cannot (no state for them), so its re-accepts come below
    if (path == .mtp) try std.testing.expect(reaccepted > 0);
    // a hand-back after every step that follows an accepted draft: the held drafts dropped, the drafter absorbs again
    var accepted: u64 = 0;
    var handbacks: usize = 0;
    for (whole.steps, 0..) |st, i| {
        accepted += st.accepted;
        if (accepted == 0 or i + 1 >= whole.steps.len) continue;
        const back = try run(path, .{ .plain = plain, .handback = i });
        defer back.deinit();
        try std.testing.expectEqualSlices(u32, want, back.tokens);
        var again: u64 = 0;
        for (back.steps[i + 1 ..]) |later| again += later.accepted;
        try std.testing.expect(again > 0); // drafts after the hand-back are accepted again
        handbacks += 1;
    }
    try std.testing.expect(handbacks >= 3);
}

fn expectSameRounds(want: []const Step, got: []const Step) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try std.testing.expectEqual(w, g);
}

test "draft replay: MTP replayed from any kept state re-accepts the same drafts, equals the plain decode, never stalls" {
    try replayAll(.mtp);
}

test "draft replay: a DFlash2-style drafter replayed from any kept state re-accepts drafts and never stalls" {
    try replayAll(.dflash2);
}

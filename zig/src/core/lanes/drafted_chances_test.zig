//! A drafter that prices its chains (Facts.chances): verify rows go by its chances and replies stay one-token decode.
const std = @import("std");
const Config = @import("config.zig").Config;
const Model = @import("config.zig").Model;
const Cost = @import("config.zig").Cost;
const Engine = @import("engine.zig").Engine;
const be = @import("backend.zig");
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const dr = @import("drafter.zig");
const depth = @import("depth.zig");
const Table = @import("table.zig").Table;
const Drafted = @import("drafted.zig").Drafted;
const dt = @import("drafted_test.zig");

const gpa = std.testing.allocator;
const most_streams = 8;

/// drafted_test's drafter with a chance for each held draft: `sure` where its guess is right, `unsure` where wrong.
const Priced = struct {
    head: dt.FakeDrafter,
    sure: f64 = 0.7,
    unsure: f64 = 0.7,
    dull: [2]u64 = .{ 0, 0 }, // positions whose drafts have a chance of 0.4 each
    vtable: dr.Drafter.VTable = undefined,
    inner_hold: *const fn (*anyopaque, []const dr.Hold) anyerror!void = undefined,
    at: std.AutoHashMapUnmanaged(*sm.Stream, u64) = .empty, // each stream's last hold's position
    asked: u32 = 0,

    fn of(ptr: *anyopaque) *Priced {
        return @fieldParentPtr("head", @as(*dt.FakeDrafter, @ptrCast(@alignCast(ptr))));
    }

    fn hold(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const p = of(ptr);
        for (items) |it| {
            try p.at.put(gpa, it.stream, it.position);
        }
        try p.inner_hold(ptr, items);
        if (rated) |r| for (items) |it| {
            const lane = p.head.lanes.getPtr(it.stream).?;
            var chain: std.ArrayList(u32) = .empty;
            defer chain.deinit(gpa);
            try chain.appendSlice(gpa, lane.history.items);
            try chain.append(gpa, it.pending);
            for (lane.held.items, 0..) |*guess, j| {
                if (r.sure) guess.* = fake.next(chain.items, it.stream.sampling, it.position + j);
                if (r.wrong == j) guess.* = (guess.* + 1) % fake.vocab;
                try chain.append(gpa, guess.*);
            }
        };
    }

    /// The running product along the chain, as the DSpark confidence head's survivals are.
    fn chances(ptr: *anyopaque, s: *sm.Stream, out: []f64) anyerror!bool {
        const p = of(ptr);
        if (s.sampling != null) return false;
        const lane = p.head.lanes.getPtr(s) orelse return false;
        if (out.len > lane.held.items.len) return error.TooFewDrafts;
        const position = p.at.get(s) orelse return error.NoHold;
        p.asked += 1;
        var reach: f64 = 1;
        for (out, 0..) |*o, j| {
            const at = position + j;
            const wrong = (at *% 2654435761 + j) % 5 == 0; // drafted_test's wrong guesses
            reach *= if (at >= p.dull[0] and at < p.dull[1]) 0.4 else if (wrong) p.unsure else p.sure;
            o.* = reach;
        }
        return true;
    }

    fn drafter(p: *Priced) dr.Drafter {
        const base_ = p.head.drafter();
        p.vtable = base_.vtable.*;
        p.inner_hold = base_.vtable.hold;
        p.vtable.hold = hold;
        p.vtable.chances = chances;
        return .{ .ptr = &p.head, .vtable = &p.vtable };
    }

    fn deinit(p: *Priced) void {
        p.at.deinit(gpa);
        p.head.deinit();
    }
};

/// Every shared verify's window rows: whether one round gave its streams unequal rows (a ragged verify).
const Seen = struct {
    var inner: *const fn (*anyopaque, []const be.Window, []be.Verified) anyerror!void = undefined;
    var ragged: u32 = 0;
    var rows: u64 = 0;
    var deep: u32 = 0; // windows beyond the shallow grant
    var paid: u32 = 0; // windows of one draft: a probe keeps two, so the price gave these
    var kept: u32 = 0; // rounds in a row whose first window holds two drafts
    var longest: u32 = 0;

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        for (windows) |w| deep += @intFromBool(w.rows() > 3);
        for (windows) |w| paid += @intFromBool(w.rows() == 2);
        kept = if (windows[0].rows() == 3) kept + 1 else 0;
        longest = @max(longest, kept);
        for (windows) |w| {
            rows += w.rows();
            if (w.rows() != windows[0].rows()) {
                ragged += 1;
                break;
            }
        }
        return inner(ptr, windows, out);
    }
};

var costs: [16]Cost = undefined;

fn base() Model {
    const row_ms = if (rated) |r| r.row_ms else 0.8;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + row_ms * @as(f64, @floatFromInt(w)) };
    return .{ .exact_width = 16, .gpu_tokens = true, .window_costs = &costs, .hidden_rows = true, .batch_rows = 32, .max_streams = most_streams };
}

const Run = struct {
    tokens: [most_streams][64]u32 = undefined,
    lens: [most_streams]usize = @splat(0),
    drafted: u64 = 0,
    holds: u32 = 0,
    asked: u32 = 0,
    ragged: u32 = 0,
    rows: u64 = 0,
    deep: u32 = 0,
    paid: u32 = 0,
    longest: u32 = 0,
};

/// The drafter's Facts.slack for following runs; fresh reservations still cap each hold.
var slack: u32 = 0;

/// Who is priced by the drafter's chances: every stream (Facts.chances), a lone one (lone_chances) or none.
var asks: enum { all, lone, none } = .all;

/// Sampled streams, which get no chances: their depths' first rates and last grant, with keep_probes or without.
const Rated = struct {
    keep: bool,
    prior: []const f64 = &.{0.05},
    granted: u32 = 0,
    wrong: ?usize = null, // the draft of each chain that is never right
    sure: bool = false, // the others always are
    row_ms: f64 = 0.8, // a row's cost beside a round's 5 ms
    learning: bool = false, // shared rounds measure the plain width: no spare rows
    reserve: bool = true, // shared rounds reserve their heads' rows (Drafted's own setting)
    others: bool = true, // the streams after the first draft too
};
var rated: ?Rated = null; // null: greedy

/// A drafter as ERNIE 5.5's: every depth runs one block of 2 ms, priced beside a plain round, with dull positions.
var block: ?struct { keep: bool, dull: [2]u64 } = null;

/// The drafter's chances: equal everywhere, or knowing its wrong guesses (a confidence head that ranks well).
const Head = enum { flat, knows };

/// Each prompt decoded together (one stream: alone); `floor` null: the chances price rows, else a fixed window.
fn run(prompts: []const []const u32, drafts: bool, floor: ?f64, head: Head) !Run {
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var p: Priced = .{ .head = .{ .facts_ = .{ .depth = 9, .step_ms = 0.5, .batched = true, .chances = asks == .all, .lone_chances = asks == .lone, .confidence_floor = floor, .slack = slack } } };
    if (rated) |r| {
        p.head.facts_.keep_probes = r.keep;
        p.head.facts_.prior = r.prior;
    }
    if (block) |b| {
        p.head.facts_.fixed_block = true;
        p.head.facts_.batched = false;
        p.head.facts_.keep_probes = b.keep;
        p.dull = b.dull;
    }
    if (head == .knows) {
        p.sure = 0.95;
        p.unsure = 0.05;
    }
    defer p.deinit();
    var strict: dt.Strict = .{ .inner = target.backend() };
    defer strict.deinit();
    var seen = strict.backend();
    var table = seen.vtable.*;
    Seen.inner = table.verify;
    Seen.ragged = 0;
    Seen.rows = 0;
    Seen.deep = 0;
    Seen.paid = 0;
    Seen.kept = 0;
    Seen.longest = 0;
    table.verify = Seen.verify;
    seen.vtable = &table;
    var wrapped = try Drafted.init(gpa, seen, p.drafter());
    defer wrapped.deinit();
    var cfg = try Config.init(gpa, if (drafts) wrapped.facts(base()) else base(), 16, 15);
    defer cfg.deinit(gpa);
    if (rated) |r| cfg.allocate_shared_drafts = cfg.allocate_shared_drafts and r.reserve;
    if (block != null) cfg.timed = false; // the prices below stay
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, if (drafts) wrapped.backend() else target.backend(), clock.clock());
    defer engine.deinit();
    if (block != null) {
        const price = &engine.rule.shared_price;
        for (0..2) |_| try price.observeHeadFor(gpa, prompts.len, 0, prompts.len, 0, 0, false, true, true);
        try price.observeHeadFor(gpa, prompts.len, 0, prompts.len + 4, 0, 2, false, false, false);
    }
    var streams: [most_streams]sm.Stream = undefined;
    const n = prompts.len;
    for (prompts, streams[0..n], 0..) |prompt, *s, i| {
        s.* = try sm.Stream.init(gpa, .{
            .id = "s",
            .prompt = prompt,
            .max_new = 48,
            .eos = if (block == null) &.{96} else &.{},
            .drafts = drafts and (i == 0 or rated == null or rated.?.others),
            .sampling = if (rated != null) .{ .seed = 7, .temperature = 1.0, .top_p = 0.95 } else null,
        });
    }
    defer for (streams[0..n]) |*s| s.deinit(gpa);
    for (streams[0..n]) |*s| try engine.addStream(s);
    if (rated) |r| {
        for (streams[0..n]) |*s| s.granted = r.granted;
        engine.rule.row_cost.all.clock = @intFromBool(r.learning);
    }
    while (engine.activeCount() > 0) try engine.step();
    var out: Run = .{ .holds = p.head.holds, .asked = p.asked, .ragged = Seen.ragged, .rows = Seen.rows };
    out.deep = Seen.deep;
    out.paid = Seen.paid;
    out.longest = Seen.longest;
    for (streams[0..n], 0..) |*s, i| {
        out.lens[i] = s.emitted().len;
        @memcpy(out.tokens[i][0..out.lens[i]], s.emitted());
        out.drafted += s.drafted;
    }
    return out;
}

fn expectSame(a: Run, b: Run, n: usize) !void {
    for (0..n) |i| try std.testing.expectEqualSlices(u32, a.tokens[i][0..a.lens[i]], b.tokens[i][0..b.lens[i]]);
}

/// `n` streams of unequal prompts, each a prefix of drafted_test's long prompt.
fn unequal(buf: *[most_streams][]const u32, n: usize) []const []const u32 {
    for (buf[0..n], 0..) |*p, i| p.* = dt.long[0 .. 11 + i];
    return buf[0..n];
}

test "a drafter's chances price its chain's rows, and drafted replies equal one-token decode alone and shared" {
    const sets = [_][]const []const u32{ &.{&dt.p1}, &.{ &dt.p1, &dt.long, &dt.p1 } };
    for (sets) |ps| {
        const plain = try run(ps, false, null, .flat);
        const priced = try run(ps, true, null, .flat);
        try expectSame(plain, priced, ps.len);
        try std.testing.expect(priced.asked > 0 and priced.drafted > 0); // the window allocator read the chances
        const fixed = try run(ps, true, 0, .flat);
        try expectSame(plain, fixed, ps.len);
        try std.testing.expect(fixed.drafted > priced.drafted); // a fixed window verifies every draft the rows fit
    }
}

test "lone_chances: a lone stream's rows go by the drafter's chances, two streams' never do" {
    defer asks = .all;
    const two = [_][]const u32{ &dt.p1, &dt.p1 }; // the same reply twice: neither is left alone
    for ([_]usize{ 1, 2 }) |n| {
        const plain = try run(two[0..n], false, null, .knows);
        asks = .lone;
        const got = try run(two[0..n], true, null, .knows);
        try expectSame(plain, got, n);
        try std.testing.expect(got.drafted > 0 and (got.asked > 0) == (n == 1));
    }
}

test "lone_chances: a hold is whole or none, and a stream whose blocks do not pay rests" {
    var costs_: Table = .{};
    defer costs_.deinit(gpa);
    for (1..11) |w| try costs_.put(gpa, @intCast(w), 5 + 0.8 * @as(f64, @floatFromInt(w)));
    const empty: Table = .{};
    var rule: depth.Rule = .{ .gpa = gpa, .k = .{ .lone_chances = true, .fixed_draft_block = true }, .prior = &.{0.8}, .most_drafts = 9, .family_costs = &costs_, .shared_costs = &empty, .mtp_step_ms = 0.5, .plain_guard = true, .node_probabilities = false, .batch_rows = 32 };
    defer rule.deinit();
    var state: ?depth.State = null;
    defer if (state) |*st| st.deinit(gpa);
    var who: depth.Who = .{ .state = &state, .draft_room = 4, .finished = false, .forced = false };
    try std.testing.expectEqual(3, try rule.depth(who)); // the reply's last tokens
    who.draft_room = 64;
    const gain = @import("block_gain.zig");
    for ([_]usize{ 0, 1 }) |again| {
        try gain.landed(&rule, who, 4, 4); // three plain rounds saved: they pay for two misses after it, not for three
        for ([_]usize{ 0, 1, 1 }) |miss| {
            try std.testing.expectEqual(9, try rule.depth(who));
            try gain.landed(&rule, who, 1 + miss, 1); // no row verified costs the block's own time
        }
        for ([_]usize{ 7, 15 }) |rest| { // then a probe, after a wait that doubles until one pays
            for (0..rest) |_| try std.testing.expectEqual(0, try rule.depth(who));
            try std.testing.expectEqual(9, try rule.depth(who));
            if (rest == 7) try gain.landed(&rule, who, 2, 1 + again);
            if (again == 1) break;
        }
    }
    try std.testing.expectEqual(9, try rule.depth(who));
}

test "lone_chances: a lone reply whose first drafts never land holds a few blocks, their rows verified or priced away" {
    defer asks = .all;
    defer rated = null;
    asks = .lone;
    for ([_][]const f64{ &.{0.9}, &.{0.05} }) |prior| {
        rated = .{ .keep = false, .prior = prior, .wrong = 0 };
        const plain = try run(&.{&dt.p1}, false, null, .flat);
        const got = try run(&.{&dt.p1}, true, null, .flat);
        try expectSame(plain, got, 1);
        try std.testing.expect(got.holds > 1 and got.holds * 6 < got.lens[0]);
        try std.testing.expectEqual(prior[0] == 0.9, got.drafted > 0);
    }
}

test "at 1, 4 and 8 streams the scheduled and the fixed verify equal one-token decode; shared rounds are ragged" {
    var buf: [most_streams][]const u32 = undefined;
    for ([_]usize{ 1, 4, 8 }) |n| {
        const ps = unequal(&buf, n);
        const plain = try run(ps, false, null, .flat);
        const scheduled = try run(ps, true, null, .knows);
        try expectSame(plain, scheduled, n);
        const fixed = try run(ps, true, 0, .knows);
        try expectSame(plain, fixed, n);
        try std.testing.expect(scheduled.asked > 0 and scheduled.drafted > 0);
        // a confident head's survivals cut each stream's chain where its guess goes wrong: fewer drafts verified
        try std.testing.expect(scheduled.drafted < fixed.drafted);
        if (n > 1) try std.testing.expect(scheduled.ragged > 0); // streams' verify lengths differ within a round
    }
}

test "the drafter's chances reach the lane facts: rows by chances and holds by grants, or a fixed window" {
    var p: Priced = .{ .head = .{ .facts_ = .{ .depth = 9, .step_ms = 0.5, .chances = true } } };
    defer p.deinit();
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var wrapped: Drafted = .{ .gpa = gpa, .target = target.backend(), .drafter = p.drafter() };
    defer wrapped.deinit();
    const m = wrapped.facts(base());
    try std.testing.expect(m.draft_probabilities and m.granted_depth and m.draft_confidence == null);
    var cfg = try Config.init(gpa, m, 16, 15);
    defer cfg.deinit(gpa);
    try std.testing.expectEqual(@as(i64, 2), cfg.k.draft_slack); // the depth rule's own
    try std.testing.expect(cfg.k.grant_slack == 1 and cfg.k.short_slack == 0); // a granted width's own
    try std.testing.expect(!cfg.k.keep_probes);
    p.head.facts_.slack = 1;
    p.head.facts_.keep_probes = true;
    var one = try Config.init(gpa, wrapped.facts(base()), 16, 15);
    defer one.deinit(gpa);
    try std.testing.expectEqual(@as(i64, 1), one.k.draft_slack); // a drafter's own slack past its grant
    try std.testing.expect(one.k.grant_slack == 1 and one.k.short_slack == 1); // short or not
    try std.testing.expect(one.k.keep_probes);
    p.head.facts_.confidence_floor = 0;
    const f = wrapped.facts(base());
    try std.testing.expect(!f.draft_probabilities and !f.granted_depth and f.draft_confidence.? == 0);
    p.head.facts_.chances = false;
    const none = wrapped.facts(base());
    try std.testing.expect(!none.draft_probabilities and none.draft_confidence == null);
}

test "a granted depth: the deepest chain first, then the grant plus its slack, and after a grant of none a probe" {
    const empty: Table = .{};
    var rule: depth.Rule = .{ .gpa = gpa, .prior = &.{0.8}, .most_drafts = 9, .family_costs = &empty, .shared_costs = &empty, .mtp_step_ms = 0.5, .plain_guard = true, .node_probabilities = true, .granted_depth = true, .batch_rows = 32 };
    defer rule.deinit();
    var st: ?depth.State = null;
    defer if (st) |*s| s.deinit(gpa);
    const No = struct {
        fn copy(_: *anyopaque, _: *const depth.Who) bool {
            return false;
        }
    };
    var unused: u8 = 0;
    const probe: depth.Probe = .{ .ptr = &unused, .copy = No.copy };
    var who: depth.Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    try std.testing.expectEqual(@as(i64, 9), try rule.headDepth(&who, null, probe));
    who.granted = 3;
    try std.testing.expectEqual(@as(i64, 4), try rule.headDepth(&who, null, probe)); // every held draft granted: one more
    who.grant_short = true;
    try std.testing.expectEqual(@as(i64, 3), try rule.headDepth(&who, null, probe)); // drafts left unverified: the grant
    who.grant_short = false;
    who.granted = 8;
    try std.testing.expectEqual(@as(i64, 9), try rule.headDepth(&who, null, probe));
    rule.k.grant_slack = 2; // a drafter's slack sets both
    rule.k.short_slack = 2;
    who.grant_short = true;
    who.granted = 3;
    try std.testing.expectEqual(@as(i64, 5), try rule.headDepth(&who, null, probe));
    who.granted = 0;
    var drafted: usize = 0;
    for (0..8) |_| drafted += @intFromBool(try rule.headDepth(&who, null, probe) > 0);
    try std.testing.expectEqual(@as(usize, 1), drafted); // one probe of draft_slack drafts in the first eight rounds
}

test "keep_probes: a sampled stream whose rates pay for no draft drafts again once its verified probes land" {
    var buf: [most_streams][]const u32 = undefined;
    defer rated = null;
    for ([_]usize{ 1, 2, 4 }) |n| {
        const ps = unequal(&buf, n);
        const row_ms: f64 = if (n < 4) 0.8 else 0.6; // a rate that pays for a row is higher in a wider round
        rated = .{ .keep = false, .row_ms = row_ms };
        const plain = try run(ps, false, null, .flat);
        const stuck = try run(ps, true, null, .flat);
        rated = .{ .keep = true, .row_ms = row_ms };
        const kept = try run(ps, true, null, .flat);
        try expectSame(plain, stuck, n);
        try expectSame(plain, kept, n);
        try std.testing.expect(stuck.drafted == 0 and kept.paid + kept.deep > n); // the price grants drafts again
    }
}

test "keep_probes: sampled streams whose drafts are priced at none after a positive grant draft again" {
    var buf: [most_streams][]const u32 = undefined;
    defer rated = null;
    for ([_]usize{ 2, 4 }) |n| {
        const ps = unequal(&buf, n);
        rated = .{ .keep = false, .granted = 3, .sure = true };
        const plain = try run(ps, false, null, .flat);
        const stuck = try run(ps, true, null, .flat);
        rated.?.keep = true;
        const again = try run(ps, true, null, .flat);
        try expectSame(plain, stuck, n);
        try expectSame(plain, again, n);
        try std.testing.expect(stuck.drafted == 0 and again.paid + again.deep > n);
    }
}

test "keep_probes: two streams that a dull stretch stops, its verify still granting drafts, draft again after it" {
    defer block = null;
    var buf: [most_streams][]const u32 = undefined;
    const ps = unequal(&buf, 2);
    block = .{ .keep = false, .dull = .{ 0, 0 } };
    const plain = try run(ps, false, null, .flat);
    var got: [2][2]Run = undefined;
    for (&got, [_]bool{ false, true }) |*g, keep| for (g, [_][2]u64{ .{ 0, 0 }, .{ 20, 27 } }) |*r, dull| {
        block = .{ .keep = keep, .dull = dull };
        r.* = try run(ps, true, null, .flat);
        try expectSame(plain, r.*, 2);
    };
    try std.testing.expectEqual(got[0][0].drafted, got[1][0].drafted); // nothing stops, nothing changes
    try std.testing.expect(got[1][1].drafted > 2 * got[0][1].drafted);
}

test "keep_probes: a sampled stream whose probes miss keeps the grant its price gave, and waits longer each time" {
    var buf: [most_streams][]const u32 = undefined;
    defer rated = null;
    for ([_]bool{ true, false, true, false }, [_]bool{ true, true, false, false }) |reserve, others| for ([_]usize{ 1, 2, 4 }) |n| {
        rated = .{ .keep = true, .wrong = 0, .reserve = reserve, .others = others };
        const missed = try run(unequal(&buf, n), true, null, .flat);
        try expectSame(try run(unequal(&buf, n), false, null, .flat), missed, n);
        var want: u64 = 0; // count only probes reached before the reply ends; four streams wait 16 rounds at most
        for (missed.lens[0..if (others) n else 1]) |len| want += if (len > 40 and n == 4) 6 else if (len > 24) 4 else if (len > 8) 2 else 0;
        try std.testing.expectEqual(48, missed.lens[0]);
        try std.testing.expectEqual(want, missed.drafted);
    };
}

test "keep_probes: probes that go on landing stay bounded while no price pays for a row" {
    var buf: [most_streams][]const u32 = undefined;
    defer rated = null;
    for ([_]?usize{ 1, null }) |wrong| for ([_]usize{ 1, 2, 4 }) |n| { // the second draft always misses, or none does
        rated = .{ .keep = true, .wrong = wrong, .sure = true, .row_ms = 100 };
        const lands = try run(unequal(&buf, n), true, null, .flat);
        try expectSame(try run(unequal(&buf, n), false, null, .flat), lands, n);
        try std.testing.expectEqual(8, lands.longest);
    };
}

test "keep_probes: a round that measures the plain shared width keeps no probe rows" {
    var buf: [most_streams][]const u32 = undefined;
    defer rated = null;
    for ([_]usize{ 2, 4 }) |n| {
        rated = .{ .keep = true, .learning = true };
        const learning = try run(unequal(&buf, n), true, null, .flat);
        try expectSame(try run(unequal(&buf, n), false, null, .flat), learning, n);
        try std.testing.expectEqual(0, learning.drafted);
    }
}

test "chance-priced holds preserve one-token replies across stream counts and slack choices" {
    var buf: [most_streams][]const u32 = undefined;
    defer slack = 0;
    for ([_]usize{ 1, 4, 8 }) |n| {
        const ps = unequal(&buf, n);
        const plain = try run(ps, false, null, .flat);
        for ([_]Head{ .flat, .knows }) |head| {
            slack = 0;
            const narrow = try run(ps, true, null, head);
            slack = 2;
            const two = try run(ps, true, null, head);
            slack = 9;
            const whole = try run(ps, true, null, head);
            try expectSame(plain, narrow, n);
            try expectSame(plain, two, n);
            try expectSame(plain, whole, n);
            try std.testing.expect(narrow.drafted > 0);
        }
    }
}

test "hold budgeting queries a stateful copy proposer once for a granted depth" {
    const empty: Table = .{};
    var rule: depth.Rule = .{ .gpa = gpa, .prior = &.{0.8}, .most_drafts = 9, .family_costs = &empty, .shared_costs = &empty, .mtp_step_ms = 1, .plain_guard = true, .node_probabilities = true, .granted_depth = true, .batch_rows = 32 };
    defer rule.deinit();
    var state: ?depth.State = null;
    defer if (state) |*s| s.deinit(gpa);
    var whos = [_]depth.Who{.{ .state = &state, .draft_room = 64, .finished = false, .forced = false, .granted = 1 }};
    const Changing = struct {
        fn copy(ptr: *anyopaque, _: *const depth.Who) bool {
            const calls: *usize = @ptrCast(@alignCast(ptr));
            calls.* += 1;
            return calls.* > 1;
        }
    };
    var calls: usize = 0;
    var out: [1]i64 = undefined;
    try rule.budgets(&whos, .{ .ptr = &calls, .copy = Changing.copy }, false, &out);
    try std.testing.expectEqual(@as(usize, 1), calls);
    try std.testing.expectEqual(@as(i64, 2), out[0]);
}

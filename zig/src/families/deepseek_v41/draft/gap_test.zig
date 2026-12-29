//! TF_DSV41_GAP=collect on the CPU twin: every window, pass, ingest, warm and kept state equals the run without it.
const std = @import("std");
const lanes = @import("lanes");
const twin = @import("twin.zig");
const ln = @import("lanes.zig");
const iface = @import("iface.zig");
const gap = @import("gap.zig");
const dspark = @import("dspark.zig");

const gpa = std.testing.allocator;

/// The twin's target and pass with every call written to `calls` but the keeps and collects, whose place may move.
const Spy = struct {
    tw: *twin.Twin,
    t: iface.Target,
    p: iface.Pass,
    calls: std.Io.Writer.Allocating,
    keeps: u64 = 0,
    round: u64 = 0, // the engine's steps so far
    begun: u64 = 0, // the round the running pass began in
    running: bool = false,
    just_begun: bool = false, // true right after `begin` until any other target/pass event
    across: u64 = 0, // passes collected in a later step than they began in
    warm_beside: u64 = 0, // warm calls issued while a pass was running
    warm_right_after_begin: u64 = 0, // warm calls issued immediately after `begin` (`spec_warm`)
    keep_beside: u64 = 0, // keep calls issued while a pass was running
    kept_before_taps: bool = false, // true if `taps` was read on a slot already kept (would lose `Batch.pend`)
    slot_pend: [16]bool = @splat(false),

    fn self(ptr: *anyopaque) *Spy {
        return @ptrCast(@alignCast(ptr));
    }

    fn say(s: *Spy, comptime fmt: []const u8, args: anytype) !void {
        try s.calls.writer.print(fmt ++ "\n", args);
    }

    fn target(s: *Spy) iface.Target {
        return .{ .ptr = s, .vtable = &.{ .prefill = prefill, .window = window, .keep = keep, .taps = taps, .release = release, .history = history, .first_mask = firstMask, .warm = warm } };
    }

    fn pass(s: *Spy) iface.Pass {
        const device: *const iface.Pass.VTable = &.{ .ingest = ingest, .propose = propose, .reset = reset, .markov = markov, .begin = begin, .collect = collect };
        const host: *const iface.Pass.VTable = &.{ .ingest = ingest, .propose = propose, .reset = reset, .markov = markov };
        return .{ .ptr = s, .vtable = if (s.p.vtable.begin != null) device else host };
    }

    fn prefill(ptr: *anyopaque, slot: u32, ids: []const u32, smp: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const s = self(ptr);
        s.just_begun = false;
        s.slot_pend[slot] = true; // prefill leaves prompt taps readable before first ingest
        try s.say("prefill {d} {any} at {d}", .{ slot, ids, draw });
        return s.t.prefill(slot, ids, smp, draw);
    }
    fn window(ptr: *anyopaque, segments: []const iface.Segment, choices: [][]u32) anyerror!void {
        const s = self(ptr);
        s.just_begun = false;
        for (segments) |g| {
            s.slot_pend[g.slot] = true;
            try s.say("window {d} at {d}: {any} keyed {any}", .{ g.slot, g.start, g.tokens, g.draws });
        }
        try s.t.window(segments, choices);
    }
    fn keep(ptr: *anyopaque, slot: u32, path: []const u32) anyerror!void {
        const s = self(ptr);
        s.just_begun = false;
        if (s.running) s.keep_beside += 1;
        s.slot_pend[slot] = false;
        s.keeps += 1;
        try s.t.keep(slot, path);
    }
    fn taps(ptr: *anyopaque, slot: u32) iface.Taps {
        const s = self(ptr);
        if (!s.slot_pend[slot]) s.kept_before_taps = true;
        return s.t.taps(slot);
    }
    /// What a session save at this release would hold: the slot's committed rows.
    fn release(ptr: *anyopaque, slot: u32) void {
        const s = self(ptr);
        const x = &s.tw.slots[slot];
        std.debug.assert(!s.running); // a pass still reads the slot's rings
        s.say("release {d}: {d} rows {x}", .{ slot, x.k.items.len / s.tw.dims.dim, bytesHash(&.{ x.k.items, x.v.items, x.hist.items }) }) catch @panic("spy");
        s.t.release(slot);
    }
    fn history(ptr: *anyopaque, slot: u32, start: u64, rows: u32) ?iface.Taps {
        return self(ptr).t.history(slot, start, rows);
    }
    fn firstMask(ptr: *anyopaque, slot: u32, bits: []const u32) void {
        self(ptr).t.firstMask(slot, bits) catch unreachable;
    }
    fn warm(ptr: *anyopaque, asks: []const iface.Warm) void {
        const s = self(ptr);
        if (s.running and asks.len > 0) s.warm_beside += 1;
        if (s.just_begun and asks.len > 0) s.warm_right_after_begin += 1;
        s.just_begun = false;
        for (asks) |a| s.say("warm {d} at {d}: {any}", .{ a.slot, a.start, a.ids }) catch @panic("spy");
    }

    fn ingest(ptr: *anyopaque, slot: u32, start: u64, tp: iface.Taps, rows: []const u32) anyerror!void {
        const s = self(ptr);
        try s.say("ingest {d} at {d}: {any}", .{ slot, start, rows });
        try s.p.ingest(slot, start, tp, rows);
    }
    fn asked(s: *Spy, asks: []const iface.Ask) !void {
        for (asks) |a| try s.say("pass {d} at {d} after {d}: {any}", .{ a.slot, a.start, a.anchor, a.params });
    }
    fn propose(ptr: *anyopaque, asks: []const iface.Ask, out: []iface.Proposal) anyerror!void {
        const s = self(ptr);
        try s.asked(asks);
        try s.p.propose(asks, out);
    }
    fn reset(ptr: *anyopaque, slot: u32) void {
        self(ptr).p.reset(slot);
    }
    fn markov(ptr: *anyopaque) ?dspark.Markov {
        return self(ptr).p.markov();
    }
    fn begin(ptr: *anyopaque, asks: []const iface.Ask) anyerror!void {
        const s = self(ptr);
        try s.asked(asks);
        s.begun = s.round;
        s.running = true;
        s.just_begun = true;
        try s.p.vtable.begin.?(s.p.ptr, asks);
    }
    fn collect(ptr: *anyopaque, out: []iface.Proposal) anyerror!void {
        const s = self(ptr);
        s.across += @intFromBool(s.round != s.begun);
        s.running = false;
        s.just_begun = false;
        try s.p.vtable.collect.?(s.p.ptr, out);
    }
};

fn bytesHash(parts: []const []const f32) u64 {
    var h = std.hash.Wyhash.init(0);
    for (parts) |p| h.update(std.mem.sliceAsBytes(p));
    return h.final();
}

/// `close`: what ends the thinking at `budget`, its first token in the place of the target's.
const Case = struct { prompt: []const u32, sampling: ?lanes.Sampling = null, max_new: u32 = 40, budget: u32 = 0, close: []const u32 = &.{ 1, 2 } };

/// What happens between rounds, drawn from `seed`: nothing (0), or joins, cancels, settles and handovers too.
const Script = struct { cases: []const Case, seed: u64 = 0, slots: u32 = 1, timed: bool = false, device: bool = true, spec_on: bool = true };

const Played = struct {
    calls: []const u8,
    out: [][]u32,
    rings: u64,
    kept: [16]u64,
    drafted: u64,
    accepted: u64,
    spec: @import("spec.zig").Stats,
    keeps: u64,
    across: u64,
    warm_beside: u64,
    warm_right_after_begin: u64,
    keep_beside: u64,
    kept_before_taps: bool,
    gap: ?gap.Rounds,

    fn deinit(p: Played) void {
        gpa.free(p.calls);
        for (p.out) |o| gpa.free(o);
        gpa.free(p.out);
    }
};

fn play(sc: Script, set: gap.Settings) !Played {
    const tw = try twin.Twin.init(gpa, .{}, sc.slots);
    defer tw.deinit();
    const d = try twin.Drafter.init(gpa, tw, sc.slots);
    defer d.deinit();
    d.check_ring = true;
    var spy: Spy = .{ .tw = tw, .t = tw.target(), .p = if (sc.device) d.passAsync() else d.pass(), .calls = .init(gpa) };
    defer spy.calls.deinit();
    var c = try @import("lanes_test.zig").servedCosts(gpa);
    defer c.deinit(gpa);
    const x = try ln.Lanes.init(gpa, spy.target(), spy.pass(), c, .{ .shape = d.shape, .slots = sc.slots, .spec = .{ .on = sc.spec_on, .nucleus = sc.spec_on }, .gap = set });
    defer x.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cfg = try lanes.Config.init(gpa, try x.model(arena.allocator(), 64), 16, 15);
    defer cfg.deinit(gpa);
    cfg.timed = sc.timed; // served: depths come from the cost tables
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(gpa, &cfg, x.backend(), clock.clock());
    defer e.deinit();
    x.attach(&e);
    const streams = try gpa.alloc(lanes.Stream, sc.cases.len);
    defer gpa.free(streams);
    for (sc.cases, streams) |cs, *s| s.* = try lanes.Stream.init(gpa, .{ .id = "s", .prompt = cs.prompt, .max_new = cs.max_new, .sampling = cs.sampling, .drafts = true, .think_budget = cs.budget, .think_close = if (cs.budget > 0) cs.close else &.{}, .think_end = if (cs.budget > 0) 2 else -1 });
    defer for (streams) |*s| s.deinit(gpa);
    var prng = std.Random.DefaultPrng.init(sc.seed);
    const r = prng.random();
    var next: usize = 0;
    while (next < streams.len or e.activeCount() > 0) {
        const act = if (sc.seed == 0) 0 else r.uintLessThan(u32, 20);
        const live = e.live.items.len;
        if (next < streams.len and live < sc.slots and (live == 0 or act == 1 or act == 2)) {
            try e.addStream(&streams[next]); // a second writer joins
            next += 1;
        } else if (act == 3 and live > 0) {
            e.discard(e.live.items[r.uintLessThan(usize, live)]); // its client left
        } else if (act == 4) {
            try e.settle(); // the host's warm or readout work between two rounds
        } else if (act == 5 and live > 0) {
            const s = e.live.items[r.uintLessThan(usize, live)];
            if (e.detach(s)) try e.adopt(s);
        }
        try e.step();
        spy.round += 1;
    }
    const out = try gpa.alloc([]u32, streams.len);
    for (out, streams) |*o, *s| o.* = try gpa.dupe(u32, s.emitted());
    var rings = std.hash.Wyhash.init(0);
    for (d.rings, d.tags) |ring, tags| {
        rings.update(std.mem.sliceAsBytes(tags));
        for (tags, 0..) |tag, i| if (tag >= 0) rings.update(std.mem.sliceAsBytes(ring[i * tw.dims.dim ..][0..tw.dims.dim]));
    }
    var kept: [16]u64 = @splat(0);
    for (x.policy.depth.stats.kept, kept[0..x.policy.depth.stats.kept.len]) |k, *o| o.* = k;
    return .{ .calls = try gpa.dupe(u8, spy.calls.written()), .out = out, .rings = rings.final(), .kept = kept, .drafted = e.drafted, .accepted = e.accepted, .spec = if (x.spec) |sp| sp.stats else .{}, .keeps = spy.keeps, .across = spy.across, .warm_beside = spy.warm_beside, .warm_right_after_begin = spy.warm_right_after_begin, .keep_beside = spy.keep_beside, .kept_before_taps = spy.kept_before_taps, .gap = x.gap };
}

/// The script without the switch, counted only, and with `collect`: the last one's counters.
fn same(sc: Script) !gap.Rounds {
    const off = try play(sc, .{});
    defer off.deinit();
    try std.testing.expectEqual(@as(u64, 0), off.across + off.warm_beside);
    try std.testing.expect(off.gap == null);
    var last: gap.Rounds = undefined;
    for ([_]gap.Settings{ .{ .count = true }, .{ .collect = true } }) |set| {
        const on = try play(sc, set);
        defer on.deinit();
        // windows, keyed positions, passes, ingests, warms, saves
        try std.testing.expectEqualStrings(off.calls, on.calls);
        for (off.out, on.out) |a, b| try std.testing.expectEqualSlices(u32, a, b);
        try std.testing.expectEqual(off.rings, on.rings);
        try std.testing.expectEqual(off.kept, on.kept);
        try std.testing.expectEqual(off.drafted, on.drafted);
        try std.testing.expectEqual(off.accepted, on.accepted);
        try std.testing.expectEqualDeep(off.spec, on.spec);
        last = on.gap.?;
        try std.testing.expectEqual(off.keeps + last.kept, on.keeps);
        if (!set.collect) try std.testing.expectEqual(@as(u64, 0), on.across + on.warm_beside + last.moved + last.kept + last.warmed);
        if (set.collect) try std.testing.expectEqual(last.moved + last.warmed, on.warm_beside);
        if (set.collect and sc.seed == 0 and sc.slots == 1) try std.testing.expectEqual(last.moved, on.across);
        try std.testing.expect(on.across <= last.moved);
    }
    return last;
}

const p1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4 };
const p2 = [_]u32{ 2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5 };
const p3 = [_]u32{ 10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30 };
const w1: lanes.Sampling = .{ .seed = 5, .temperature = 1.0, .top_k = 20, .top_p = 1.0 };
const hot: lanes.Sampling = .{ .seed = 11, .temperature = 0.8, .top_k = 0, .top_p = 0.9 };

test "collect, one writer: the next round takes the pass, whole windows are kept beside it, nothing else changes" {
    for ([_]?lanes.Sampling{ null, w1, hot }) |s| {
        const g = try same(.{ .cases = &.{ .{ .prompt = &p1, .sampling = s, .max_new = 90 }, .{ .prompt = &p2, .sampling = s, .max_new = 50 } } });
        // A sampled pass can keep every moved window. The greedy trace must also exercise a partial keep.
        if (s == null) try std.testing.expect(g.kept < g.moved);
        try std.testing.expect(g.moved > 10 and g.kept > 0 and g.kept <= g.moved);
        try std.testing.expect(g.lone >= g.landed and g.landed >= g.left and g.left >= g.named);
        try std.testing.expect(g.choice.n + g.choice.over > 10 and g.wait.n + g.wait.over == g.choice.n + g.choice.over);
        try std.testing.expect(g.stayed.get(.ended) + g.stayed.get(.no_pass) > 0); // each reply's last round
    }
}

test "collect: a cut commit, a timed engine, a pass that runs at once and shared rounds keep today's order" {
    // a close of two forces the next round; a close of one leaves a pass begun on the token it replaced
    const forced = try same(.{ .cases = &.{.{ .prompt = &p1, .sampling = w1, .max_new = 60, .budget = 14 }} });
    try std.testing.expect(forced.moved > 0 and forced.stayed.get(.undrafted) > 0 and forced.stayed.get(.other_pass) == 0);
    const cut = try same(.{ .cases = &.{.{ .prompt = &p1, .sampling = w1, .max_new = 60, .budget = 14, .close = &.{2} }} });
    try std.testing.expect(cut.moved > 0 and cut.stayed.get(.other_pass) == 1);
    const timed = try same(.{ .cases = &.{.{ .prompt = &p1, .sampling = w1 }}, .timed = true });
    try std.testing.expect(timed.moved == 0 and timed.stayed.get(.timed) > 0);
    const host = try same(.{ .cases = &.{.{ .prompt = &p1, .sampling = w1 }}, .device = false });
    try std.testing.expect(host.moved == 0 and host.stayed.get(.no_pass) > 0);
    var shared: u64 = 0;
    var shared_warm: u64 = 0;
    for (1..20) |seed| {
        const g = try same(.{ .cases = &.{ .{ .prompt = &p1, .sampling = w1 }, .{ .prompt = &p2 }, .{ .prompt = &p3, .sampling = hot } }, .seed = seed, .slots = 3 });
        shared += g.stayed.get(.shared);
        shared_warm += g.warmed;
    }
    try std.testing.expect(shared > 0 and shared_warm > 0);
}

test "collect: joins, cancels, handovers and host work between any two rounds leave the same calls, rings and saves" {
    var moved: u64 = 0;
    var kept: u64 = 0;
    var warmed: u64 = 0;
    const cases = [_]Case{ .{ .prompt = &p1, .sampling = w1 }, .{ .prompt = &p2, .sampling = hot, .max_new = 25 }, .{ .prompt = &p3, .max_new = 30 }, .{ .prompt = &p2, .sampling = w1, .max_new = 35, .budget = 12 }, .{ .prompt = &p1, .max_new = 3 } };
    for (1..151) |seed| {
        const g = try same(.{ .cases = &cases, .seed = seed, .slots = 1 + @as(u32, @intCast(seed % 3)) });
        moved += g.moved;
        kept += g.kept;
        warmed += g.warmed;
    }
    try std.testing.expect(moved > 1000 and kept > 100 and warmed > 100);
}

/// Bit-exact tokens, drafts, depths, drafter rings and spec stats under any `TF_DSV41_GAP` word or combination.
fn bitExact(sc: Script, set: gap.Settings) !Played {
    const off = try play(sc, .{});
    defer off.deinit();
    const on = try play(sc, set);
    errdefer on.deinit();
    for (off.out, on.out) |a, b| try std.testing.expectEqualSlices(u32, a, b);
    try std.testing.expectEqual(off.rings, on.rings);
    try std.testing.expectEqual(off.kept, on.kept);
    try std.testing.expectEqual(off.drafted, on.drafted);
    try std.testing.expectEqual(off.accepted, on.accepted);
    try std.testing.expectEqualDeep(off.spec, on.spec);
    if (!set.spec_warm) try std.testing.expectEqualStrings(off.calls, on.calls);
    const g = on.gap.?;
    try std.testing.expectEqual(g.spec_warm_issued, g.spec_warm_used + g.spec_warm_missed);
    return on;
}

test "shared_keep and spec_warm: each word alone and combined stay bit-exact across 1 and N writers" {
    const multi = [_]Case{
        .{ .prompt = &p1, .sampling = w1, .max_new = 55 },
        .{ .prompt = &p2, .sampling = null, .max_new = 45 },
        .{ .prompt = &p3, .sampling = hot, .max_new = 50 },
    };
    const sc: Script = .{ .cases = &multi, .seed = 7, .slots = 3 };
    // shared_keep alone: overlaps shared keep beside DSpark without touching lone collect or adding warms
    {
        const on = try bitExact(sc, .{ .shared_keep = true });
        defer on.deinit();
        const g = on.gap.?;
        try std.testing.expect(g.shared_kept > 0 and on.keep_beside > 0 and g.moved == 0 and g.spec_warm_issued == 0);
    }
    // spec_warm alone: warms right after `begin`, accounts for hits and misses cleanly
    {
        const on = try bitExact(sc, .{ .spec_warm = true });
        defer on.deinit();
        const g = on.gap.?;
        try std.testing.expect(g.spec_warm_issued > 0 and g.spec_warm_used > 0 and on.warm_right_after_begin > 0);
        try std.testing.expect(g.moved == 0 and g.shared_kept == 0);
    }
    // combinations: collect+shared_keep, collect+spec_warm, shared_keep+spec_warm, 1 (all)
    for ([_]u64{ 6, 10, 12, 15 }) |word| {
        const set = gap.Settings.of(word);
        const on = try bitExact(sc, set);
        defer on.deinit();
        const g = on.gap.?;
        if (set.shared_keep) try std.testing.expect(g.shared_kept > 0);
        if (set.spec_warm) try std.testing.expect(g.spec_warm_issued > 0 and g.spec_warm_used > 0);
        if (set.collect) try std.testing.expect(g.moved > 0);
    }
    // spec_warm wrong guess (thinking budget cut): mismatch invalidated and re-warmed cleanly, bit-exact
    {
        const cut_sc: Script = .{ .cases = &.{.{ .prompt = &p1, .sampling = w1, .max_new = 50, .budget = 14, .close = &.{2} }}, .slots = 1 };
        const on = try bitExact(cut_sc, gap.Settings.of(15));
        defer on.deinit();
        const g = on.gap.?;
        try std.testing.expect(g.spec_warm_mismatch > 0 and g.spec_warm_ended > 0 and g.spec_warm_used > 0);
    }
}

test "TF_DSV41_GAP=1 with SPEC_DRAFT=0: clean fallback, no early keep before taps, bit-exact 1 and N writers" {
    const solo = [_]Case{.{ .prompt = &p1, .sampling = w1, .max_new = 50 }};
    const multi = [_]Case{ .{ .prompt = &p1, .sampling = w1, .max_new = 45 }, .{ .prompt = &p2, .max_new = 40 } };
    for ([_]Script{ .{ .cases = &solo, .slots = 1, .spec_on = false }, .{ .cases = &multi, .seed = 3, .slots = 2, .spec_on = false } }) |sc| {
        const off = try play(sc, .{});
        defer off.deinit();
        const on = try play(sc, gap.Settings.of(15));
        defer on.deinit();
        for (off.out, on.out) |a, b| try std.testing.expectEqualSlices(u32, a, b);
        try std.testing.expectEqual(off.rings, on.rings);
        try std.testing.expectEqual(off.kept, on.kept);
        try std.testing.expectEqual(off.drafted, on.drafted);
        try std.testing.expectEqual(off.accepted, on.accepted);
        const g = on.gap.?;
        try std.testing.expectEqual(@as(u64, 0), g.moved + g.kept + g.shared_kept + g.spec_warm_issued);
        // off has base partial keeps before taps; `on` must add no new early keep before taps
        try std.testing.expectEqual(off.keeps, on.keeps);
        if (sc.slots > 1) try std.testing.expect(g.shared_keep_fallback > 0);
    }
}

test "TF_DSV41_GAP=1: detach+adopt, cancel, and 2nd writer join mid-deferred step settle spec cleanly" {
    const tw = try twin.Twin.init(gpa, .{}, 3);
    defer tw.deinit();
    const d = try twin.Drafter.init(gpa, tw, 3);
    defer d.deinit();
    d.check_ring = true;
    var spy: Spy = .{ .tw = tw, .t = tw.target(), .p = d.passAsync(), .calls = .init(gpa) };
    defer spy.calls.deinit();
    var c = try @import("lanes_test.zig").servedCosts(gpa);
    defer c.deinit(gpa);
    const x = try ln.Lanes.init(gpa, spy.target(), spy.pass(), c, .{ .shape = d.shape, .slots = 3, .spec = .{ .on = true, .nucleus = true }, .gap = gap.Settings.of(15) });
    defer x.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cfg = try lanes.Config.init(gpa, try x.model(arena.allocator(), 64), 16, 15);
    defer cfg.deinit(gpa);
    cfg.timed = false; // served: depths come from the cost tables
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(gpa, &cfg, x.backend(), clock.clock());
    defer e.deinit();
    x.attach(&e);
    // 1. Mid-deferred detach + adopt MUST settle the in-flight pass (`!x.spec.?.begun`)
    var s1 = try lanes.Stream.init(gpa, .{ .id = "s1", .prompt = &p1, .max_new = 40, .sampling = w1, .drafts = true });
    defer s1.deinit(gpa);
    try e.addStream(&s1);
    try e.step();
    try std.testing.expect(e.late.begun and x.spec.?.begun);
    try std.testing.expect(e.detach(&s1));
    try std.testing.expect(!e.late.begun and e.late.request == null and !x.spec.?.begun);
    try std.testing.expectEqual(@as(u64, 1), x.gap.?.early_flushed);
    try e.adopt(&s1);
    // 2. Step 1 after adopt has no held drafts (dropRoundState); step 2 defers, then a 2nd writer joins
    try e.step();
    try e.step();
    try std.testing.expect(e.late.begun and x.spec.?.begun);
    var s2 = try lanes.Stream.init(gpa, .{ .id = "s2", .prompt = &p2, .max_new = 35, .sampling = w1, .drafts = true });
    defer s2.deinit(gpa);
    try e.addStream(&s2);
    try std.testing.expect(!e.late.begun and e.late.request == null and !x.spec.?.begun);
    try std.testing.expectEqual(@as(u64, 2), x.gap.?.early_flushed);
    while (e.activeCount() > 0) try e.step();
    // 3. Mid-deferred cancel leaves zero trace on slot/spec/warm marks
    var s3 = try lanes.Stream.init(gpa, .{ .id = "s3", .prompt = &p3, .max_new = 40, .sampling = w1, .drafts = true });
    defer s3.deinit(gpa);
    try e.addStream(&s3);
    try e.step();
    try std.testing.expect(e.late.begun and x.spec.?.begun);
    e.discard(&s3);
    try std.testing.expect(!e.late.begun and e.late.request == null and !x.spec.?.begun and !x.spec.?.live);
    for (x.gap.?.warmed_slots) |wm| try std.testing.expect(wm == null);
    try std.testing.expectEqual(x.gap.?.spec_warm_issued, x.gap.?.spec_warm_used + x.gap.?.spec_warm_missed);
    // Verify s1 and s2 match serial reference bit-for-bit
    const ref = try twin.Twin.init(gpa, .{}, 1);
    defer ref.deinit();
    const want1 = try ref.serial(0, &p1, 40, w1, null);
    defer gpa.free(want1);
    const want2 = try ref.serial(0, &p2, 35, w1, null);
    defer gpa.free(want2);
    try std.testing.expectEqualSlices(u32, want1, s1.emitted());
    try std.testing.expectEqualSlices(u32, want2, s2.emitted());
}

//! Pipelined shared rounds on a fake two-stage target: k = 1 is today's rounds, k = 2 interleaves, drains come first.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const be = @import("backend.zig");
const fake = @import("fake.zig");
const et = @import("engine_test.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const Sampling = @import("sampling.zig").Sampling;
const TwoStage = @import("stage_fake.zig").TwoStage;
const Event = @import("stage_fake.zig").Event;
const ModGrammar = @import("preempt_fake.zig").ModGrammar;
const grammar = @import("grammar.zig");

const gpa = std.testing.allocator;
const seeded: Sampling = .{ .temperature = 0.8, .seed = 7 };

const Case = struct { prompt: []const u32, max_new: u32 = 40, sampling: ?Sampling = null, drafts: bool = true, grammar: ?usize = null, logprobs: ?u8 = null };

/// Four streams, greedy and seeded, drafting and plain, ending at different rounds.
const four = [_]Case{
    .{ .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8 } },
    .{ .prompt = &.{ 9, 10, 11, 12, 13 }, .max_new = 30, .sampling = seeded },
    .{ .prompt = &.{ 20, 21, 22, 20, 21 }, .max_new = 25, .drafts = false },
    .{ .prompt = &.{ 30, 31, 32, 33, 34, 35 }, .max_new = 35, .sampling = .{ .temperature = 0.9, .seed = 11 }, .drafts = false },
};

/// The target's backend: whole prompts, a chunk a call, or in pieces.
const Shape = enum { whole, chunks, pieces };

/// An engine on a watched two-stage target and up to eight streams.
const Rig = struct {
    t: TwoStage,
    cfg: @import("config.zig").Config,
    clock: fake.FixedClock = .{},
    e: Engine = undefined,
    streams: [12]sm.Stream = undefined,
    proposers: [12]SuffixLookup = undefined,
    grammars: [12]ModGrammar = undefined,
    constraints: [12]grammar.Constraint = undefined,
    made: usize = 0,

    fn init(r: *Rig, pair: bool, k: u32, shape: Shape) !void {
        r.* = .{ .t = .init(gpa), .cfg = try et.model() };
        r.t.pair = pair;
        r.t.k = k;
        r.t.target.prefill_chunks = 3;
        r.t.base = &r.streams;
        const base = switch (shape) {
            .whole => r.t.target.backend(),
            .chunks => r.t.target.stepped(),
            .pieces => r.t.target.pieceBackend(),
        };
        r.e = Engine.init(gpa, &r.cfg, r.t.backend(base), r.clock.clock());
    }

    fn deinit(r: *Rig) void {
        r.e.deinit();
        for (r.streams[0..r.made], r.proposers[0..r.made]) |*s, *p| {
            s.deinit(gpa);
            p.deinit();
        }
        r.t.deinit();
        r.cfg.deinit(gpa);
    }

    /// A new stream for `c`, not yet in the engine.
    fn stream(r: *Rig, c: Case) !*sm.Stream {
        const i = r.made;
        r.proposers[i] = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        if (c.grammar) |salt| {
            // a matcher of its own a stream, so a group's walks take the parallel path
            r.grammars[i] = .{ .salt = salt };
            var rules = r.grammars[i].constraint().rules;
            rules.parallel_walk = true;
            r.constraints[i] = .init(rules, (fake.vocab + 31) / 32, null);
        }
        const g = if (c.grammar != null) &r.constraints[i] else null;
        r.streams[i] = sm.Stream.init(gpa, .{ .id = "s", .prompt = c.prompt, .max_new = c.max_new, .eos = &.{96}, .sampling = c.sampling, .drafts = c.drafts, .proposer = r.proposers[i].proposer(), .grammar = g, .logprobs = c.logprobs }) catch |err| {
            r.proposers[i].deinit();
            return err;
        };
        r.made += 1;
        return &r.streams[i];
    }

    fn finish(r: *Rig) !void {
        while (r.e.activeCount() > 0) try r.e.step();
        try std.testing.expectEqual(@as(usize, 0), r.e.stage.count);
    }
};

/// Every case's tokens and the target's call log, the cases added together and stepped to the end.
const Run = struct {
    tokens: [][]u32,
    log: []Event,
    misorders: usize,
    overlapped: usize,
    most: usize,
    changed: usize,
    masked: usize,
    trees: usize,

    fn deinit(x: Run) void {
        for (x.tokens) |t| gpa.free(t);
        gpa.free(x.tokens);
        gpa.free(x.log);
    }
};

fn run(pair: bool, k: u32, cases: []const Case) !Run {
    return runFilled(pair, k, cases, 0);
}

/// `run` with windows grown to `fill` rows by suffix-match branches (trees; 0: chains only).
fn runFilled(pair: bool, k: u32, cases: []const Case, fill: u32) !Run {
    var r: Rig = undefined;
    try r.init(pair, k, .whole);
    defer r.deinit();
    r.cfg.fill_lanes = fill;
    if (fill > 0) r.t.target.cycle_after = 0; // a reply that repeats, so suffix matches find branches
    for (cases) |c| try r.e.addStream(try r.stream(c));
    try r.finish();
    const tokens = try gpa.alloc([]u32, cases.len);
    var made: usize = 0;
    errdefer {
        for (tokens[0..made]) |t| gpa.free(t);
        gpa.free(tokens);
    }
    for (tokens, r.streams[0..cases.len]) |*t, *s| {
        t.* = try gpa.dupe(u32, s.emitted());
        made += 1;
    }
    return .{ .tokens = tokens, .log = try r.t.rounds(gpa), .misorders = r.t.misorders, .overlapped = r.t.overlapped, .most = r.t.most, .changed = r.t.changed, .masked = r.t.masked, .trees = r.t.trees };
}

fn expectTokens(want: Run, got: Run) !void {
    for (want.tokens, got.tokens) |w, g| try std.testing.expectEqualSlices(u32, w, g);
}

fn expectLog(want: []const Event, got: []const Event) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try std.testing.expectEqual(w.kind, g.kind);
        try std.testing.expectEqual(w.set, g.set);
    }
}

test "stage rounds: k = 1 is today's rounds, the same calls in the same order and the same tokens" {
    const two = [_]Case{ four[0], four[1] };
    for ([_][]const Case{ &four, &two }) |cases| {
        const today = try run(false, 1, cases);
        defer today.deinit();
        try std.testing.expectEqual(@as(usize, 0), today.misorders);
        // a backend without the pair runs today's path whatever its k
        const unpaired = try run(false, 2, cases);
        defer unpaired.deinit();
        try expectTokens(today, unpaired);
        try expectLog(today.log, unpaired.log);
        const piped = try run(true, 1, cases);
        defer piped.deinit();
        try expectTokens(today, piped);
        try expectLog(today.log, piped.log);
        try std.testing.expectEqual(@as(usize, 0), piped.misorders);
        try std.testing.expectEqual(@as(usize, 0), piped.overlapped);
        try std.testing.expectEqual(@as(usize, 1), piped.most);
    }
}

test "stage rounds: k = 2 concludes one group while the other is in flight, with today's tokens" {
    const today = try run(false, 1, &four);
    defer today.deinit();
    for ([_]u32{ 2, 3 }) |k| {
        const piped = try run(true, k, &four);
        defer piped.deinit();
        try expectTokens(today, piped);
        try std.testing.expectEqual(@as(usize, 0), piped.misorders);
        try std.testing.expectEqual(@as(usize, 2), piped.most);
        var completes: usize = 0;
        for (piped.log) |ev| completes += @intFromBool(ev.kind == .verify);
        // while all four decode, every completion but the first round's has the other group in flight
        try std.testing.expect(piped.overlapped * 2 > completes);
    }
}

test "stage rounds: two groups alternate, each issued before the other's round concludes" {
    var r: Rig = undefined;
    try r.init(true, 2, .whole);
    defer r.deinit();
    for (four) |c| try r.e.addStream(try r.stream(c));
    try r.e.step();
    try std.testing.expectEqual(@as(usize, 1), r.e.stage.count); // the first group issued, the second not yet
    for (0..4) |_| {
        const before = r.t.log.items.len;
        try r.e.step();
        // a step issues the idle group's round, then concludes the oldest: one group stays in flight
        const step = r.t.log.items[before..];
        try std.testing.expectEqual(.issue, step[0].kind);
        try std.testing.expectEqual(.verify, step[1].kind);
        try std.testing.expectEqual(@as(u32, 0), step[0].set & step[1].set);
        try std.testing.expectEqual(@as(usize, 1), r.e.stage.count);
    }
    try r.finish();
    try std.testing.expectEqual(@as(usize, 0), r.t.misorders);
}

/// A rig of four streams at k = 2 with a round in flight; `shape` its target.
fn flying(r: *Rig, shape: Shape) !void {
    try r.init(true, 2, shape);
    for (four) |c| try r.e.addStream(try r.stream(c));
    try r.e.step();
    try r.e.step();
    try std.testing.expectEqual(@as(usize, 1), r.e.stage.count);
}

/// The streams' tokens against today's for the same cases (the fake's draws hang on history and position only).
fn expectToday(r: *Rig, cases: []const Case) !void {
    const today = try run(false, 1, cases);
    defer today.deinit();
    for (today.tokens, r.streams[0..cases.len]) |w, *s| try std.testing.expectEqualSlices(u32, w, s.emitted());
}

test "stage rounds: a cancel drains the rounds in flight before its stream is released" {
    var r: Rig = undefined;
    try flying(&r, .whole);
    defer r.deinit();
    const victim = r.t.flying.items[0][0].stream;
    const before = r.t.log.items.len;
    r.e.discard(victim);
    try std.testing.expectEqual(@as(usize, 0), r.e.stage.count);
    try std.testing.expectEqual(@as(usize, 0), r.t.misorders);
    const after = r.t.log.items[before..];
    try std.testing.expectEqual(.verify, after[0].kind); // the round concluded first
    try std.testing.expectEqual(.release, after[after.len - 1].kind);
    try r.finish();
    try std.testing.expectEqual(@as(usize, 0), r.t.misorders);
}

test "stage rounds: a new prompt, whole, a chunk at a time or in pieces, drains the rounds in flight first" {
    const late: Case = .{ .prompt = &.{ 40, 41, 42, 43, 44, 45, 46 }, .max_new = 20, .sampling = seeded };
    const cases = four ++ [_]Case{late};
    for ([_]Shape{ .whole, .chunks, .pieces }) |shape| {
        var r: Rig = undefined;
        try flying(&r, shape);
        defer r.deinit();
        const s = try r.stream(late);
        switch (shape) {
            .whole => try r.e.addStream(s),
            .chunks => {
                var first = true;
                while (!try r.e.fillStream(s, first)) {
                    first = false;
                    try r.e.step(); // the others decode between the chunks, a round in flight at each
                    try std.testing.expectEqual(@as(usize, 1), r.e.stage.count);
                }
            },
            .pieces => {
                _ = try r.e.beginStream(s);
                try r.e.step();
                try r.e.piece(s, 0, 4, false);
                try r.e.step();
                try r.e.piece(s, 4, s.prompt_len - 1, false);
                try r.e.finishStream(s);
            },
        }
        try r.finish();
        try std.testing.expectEqual(@as(usize, 0), r.t.misorders);
        try expectToday(&r, &cases);
    }
}

test "stage rounds: a stream that ends mid-pipe is released only once the rounds in flight are in" {
    var r: Rig = undefined;
    try flying(&r, .whole);
    defer r.deinit();
    var releases: usize = 0;
    while (r.e.activeCount() > 0) {
        try r.e.step();
        // a release happens in a step only after that step's drain: nothing is in flight once a stream left
        if (r.t.count(.release) > releases) try std.testing.expectEqual(@as(usize, 0), r.e.stage.count);
        releases = r.t.count(.release);
    }
    try std.testing.expectEqual(@as(usize, 4), releases);
    try std.testing.expectEqual(@as(usize, 0), r.t.misorders);
    try expectToday(&r, &four);
}

test "stage rounds: half a pair, k = 0, a grow or a ready hook is refused by name before any round runs" {
    const Hook = struct {
        fn grow(_: *anyopaque, _: be.Window) bool {
            return true;
        }

        fn ready(_: *anyopaque, _: be.Window) anyerror!void {}
    };
    const wants = [_]anyerror{ error.StageVerifyHalf, error.StageVerifyDepth, error.StageVerifyGrow, error.StageVerifyGrow };
    for (wants, 0..) |want, case| {
        var r: Rig = undefined;
        try r.init(true, if (want == error.StageVerifyDepth) 0 else 2, .whole);
        defer r.deinit();
        if (want == error.StageVerifyHalf) r.t.vt.verify_complete = null;
        if (case == 2) r.t.vt.grow = Hook.grow;
        if (case == 3) r.t.vt.ready = Hook.ready;
        if (want == error.StageVerifyDepth) r.e.backend.rounds_in_flight = 0;
        for (four[0..2]) |c| try r.e.addStream(try r.stream(c));
        try std.testing.expectError(want, r.e.step());
        try std.testing.expectEqual(@as(usize, 0), r.t.count(.issue) + r.t.count(.verify));
        try std.testing.expectEqual(@as(usize, 0), r.e.stage.count);
    }
}

test "stage rounds: a round the target fails fails the step, and the rounds still in flight are let go in order" {
    var r: Rig = undefined;
    try flying(&r, .whole);
    defer r.deinit();
    r.t.target.fail_round = r.t.target.rounds + 1; // the round in flight fails at its completion
    try std.testing.expectError(error.GpuFailed, r.e.step());
    try std.testing.expectEqual(@as(usize, 0), r.e.stage.count);
    try std.testing.expectEqual(@as(usize, 0), r.t.flying.items.len);
    try std.testing.expectEqual(@as(usize, 0), r.t.misorders);
}

/// `gpa` with every block it hands out kept, to tell whether a slice lies in memory this allocator owns.
const Recorder = struct {
    blocks: std.ArrayList([]u8) = .empty,

    fn allocator(r: *Recorder) std.mem.Allocator {
        return .{ .ptr = r, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn owns(r: *const Recorder, bytes: []const u8) bool {
        if (bytes.len == 0) return false;
        for (r.blocks.items) |b| if (@intFromPtr(bytes.ptr) >= @intFromPtr(b.ptr) and
            @intFromPtr(bytes.ptr) < @intFromPtr(b.ptr) + b.len) return true;
        return false;
    }

    fn find(r: *Recorder, ptr: [*]u8) *[]u8 {
        for (r.blocks.items) |*b| if (b.ptr == ptr) return b;
        unreachable;
    }

    fn alloc(ptr: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
        const r: *Recorder = @ptrCast(@alignCast(ptr));
        r.blocks.ensureUnusedCapacity(gpa, 1) catch return null;
        const p = gpa.rawAlloc(len, a, ra) orelse return null;
        r.blocks.appendAssumeCapacity(p[0..len]);
        return p;
    }

    fn resize(ptr: *anyopaque, m: []u8, a: std.mem.Alignment, len: usize, ra: usize) bool {
        const r: *Recorder = @ptrCast(@alignCast(ptr));
        if (!gpa.rawResize(m, a, len, ra)) return false;
        r.find(m.ptr).* = m.ptr[0..len];
        return true;
    }

    fn remap(ptr: *anyopaque, m: []u8, a: std.mem.Alignment, len: usize, ra: usize) ?[*]u8 {
        const r: *Recorder = @ptrCast(@alignCast(ptr));
        const p = gpa.rawRemap(m, a, len, ra) orelse return null;
        r.find(m.ptr).* = p[0..len];
        return p;
    }

    fn free(ptr: *anyopaque, m: []u8, a: std.mem.Alignment, ra: usize) void {
        const r: *Recorder = @ptrCast(@alignCast(ptr));
        const b = r.find(m.ptr);
        b.* = r.blocks.items[r.blocks.items.len - 1];
        r.blocks.items.len -= 1;
        gpa.rawFree(m, a, ra);
    }
};

test "stage rounds: a round in flight keeps nothing from the step's arena, which the next step reuses" {
    var steps: Recorder = .{};
    defer steps.blocks.deinit(gpa);
    var r: Rig = undefined;
    try r.init(true, 2, .whole);
    defer r.deinit();
    r.e.arena.deinit();
    r.e.arena = .init(steps.allocator());
    for (four) |c| try r.e.addStream(try r.stream(c));
    for (0..4) |_| {
        try r.e.step();
        try std.testing.expectEqual(@as(usize, 1), r.e.stage.count);
        const o = &r.e.stage.flights[r.e.stage.first].round;
        const B = std.mem.sliceAsBytes;
        for ([_][]const u8{ B(o.entries), B(o.plans), B(o.windows), B(o.out) }) |x| try std.testing.expect(!steps.owns(x));
        for (o.windows, o.out) |w, v| {
            for ([_][]const u8{ B(w.tokens), B(w.positions), B(w.masks), B(v.sampled), B(v.drafts), B(v.rows) }) |x|
                try std.testing.expect(!steps.owns(x));
        }
    }
    try r.finish();
    try std.testing.expectEqual(@as(usize, 0), r.t.misorders);
}

/// Two groups of six: four with a grammar each (same-place matchers a salt apart), two drafting trees; some logprobs.
const grammars = blk: {
    var cs: [12]Case = undefined;
    for (&cs, 0..) |*c, i| c.* = .{ .prompt = four[i % 4].prompt, .max_new = 24, .sampling = if (i % 2 == 1) .{ .temperature = 0.8, .seed = 7 + i } else null, .drafts = i % 3 == 2 or i % 4 < 2, .grammar = if (i % 3 == 2) null else if (i < 6) i else i + 1, .logprobs = if (i % 4 == 0) 2 else null };
    break :blk cs;
};

test "stage rounds: groups walked by the parallel grammar pool keep their masks and rows through completion" {
    const today = try runFilled(false, 1, &grammars, 9);
    defer today.deinit();
    const piped = try runFilled(true, 2, &grammars, 9);
    defer piped.deinit();
    try expectTokens(today, piped);
    try std.testing.expectEqual(@as(usize, 0), piped.misorders);
    try std.testing.expectEqual(@as(usize, 0), piped.changed); // window bytes at completion as at issue
    try std.testing.expect(piped.masked > 0 and piped.trees > 0 and piped.overlapped > 0);
    var flights: Recorder = .{};
    defer flights.blocks.deinit(gpa);
    var r: Rig = undefined;
    try r.init(true, 2, .whole);
    defer r.deinit();
    r.cfg.fill_lanes = 9;
    r.t.target.cycle_after = 0;
    const Flight = std.meta.Child(@TypeOf(r.e.stage.flights));
    r.e.stage.flights = try gpa.alloc(Flight, 2);
    for (r.e.stage.flights) |*fl| fl.* = .{ .arena = .init(flights.allocator()) };
    for (grammars) |c| try r.e.addStream(try r.stream(c));
    var rows: usize = 0;
    while (r.e.activeCount() > 0) {
        try r.e.step();
        for (0..r.e.stage.count) |i| {
            // every slice a round in flight keeps is its flight's (a stream's own state aside)
            const o = &r.e.stage.flights[(r.e.stage.first + i) % 2].round;
            const B = std.mem.sliceAsBytes;
            var kept: std.ArrayList([]const u8) = .empty;
            defer kept.deinit(gpa);
            try kept.appendSlice(gpa, &.{ B(o.entries), B(o.plans), B(o.windows), B(o.out) });
            for (o.plans, o.windows, o.out) |p, w, v| {
                rows += v.rows.len;
                try kept.appendSlice(gpa, &.{ B(p.tokens), B(p.forced), B(p.parents orelse &.{}), B(p.masks), B(p.deferred_copy), B(p.graft_recalled) });
                try kept.appendSlice(gpa, &.{ B(w.tokens), B(w.parents orelse &.{}), B(w.positions), B(w.masks), B(v.sampled), B(v.drafts), B(v.rows) });
            }
            for (kept.items) |x| try std.testing.expect(x.len == 0 or flights.owns(x));
        }
    }
    try std.testing.expect(r.e.grammar_workers.pool != null); // the groups' walks took the parallel path
    try std.testing.expect(rows > 0);
    try std.testing.expectEqual(@as(usize, 0), r.t.changed);
    for (today.tokens, r.streams[0..grammars.len]) |w, *x| try std.testing.expectEqualSlices(u32, w, x.emitted());
}

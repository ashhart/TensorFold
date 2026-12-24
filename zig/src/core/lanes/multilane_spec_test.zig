//! Model.lane_depth: C = 1..32 drafting lanes match their lone and no-draft runs; planted faults are caught.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const config = @import("config.zig");
const depth = @import("depth.zig");
const fake = @import("fake.zig");
const sm = @import("stream.zig");
const be = @import("backend.zig");
const Sampling = @import("sampling.zig").Sampling;
const t = std.testing;
const gpa = t.allocator;

const most_lanes = 32;
const lane_depth = 3;
const wide_rows = most_lanes * (1 + lane_depth); // a forward holding every lane's full window
const prompt_len = 7;

/// Window costs that price every draft out: a priced round would verify its pending rows alone.
const steep = blk: {
    var out: [8]config.Cost = undefined;
    for (&out, 1..) |*c, w| c.* = .{ .width = w, .ms = 5 + 45 * @as(f64, @floatFromInt(w - 1)) };
    break :blk out;
};

const ids = blk: {
    var out: [most_lanes][]const u8 = undefined;
    for (&out, 0..) |*o, i| o.* = std.fmt.comptimePrint("lane{d}", .{i});
    break :blk out;
};

/// Lane `i`'s prompt: distinct across lanes, so one lane's rows read as another's change its tokens.
fn promptOf(buf: *[prompt_len]u32, i: usize) []const u32 {
    buf.* = .{ 3, 1, 4, 1, @intCast(5 + i % 89), @intCast(i * 7 % fake.vocab), 9 };
    return buf;
}

/// Every third lane samples (keyed by position, as a seeded request), the others decode greedily.
fn samplingOf(i: usize) ?Sampling {
    return if (i % 3 == 2) .{ .seed = 0x6c61_6e65 +% i, .temperature = 0.8, .top_p = 0.9 } else null;
}

/// Lanes end at different counts, so a shared round's cohort shrinks while the others still draft.
fn maxNewOf(i: usize) u32 {
    return @intCast(14 + i * 5 % 17);
}

/// One verify window as the target saw it: where its rows start and how many it holds.
const Win = struct { position: u64, rows: u32 };

pub const Fault = enum { none, cross_lane, skip_rollback };

const Opts = struct {
    first: usize = 0, // the first lane's index: a solo run of lane i is .{ .first = i, .lanes = 1 }
    lanes: usize,
    drafts: bool = true,
    depth: u32 = lane_depth, // Model.lane_depth (0: the priced policy main runs)
    batch_rows: u32 = wide_rows,
    shared_cap: u32 = 0, // Model.shared_mtp_cap: a shared round's head drafts a stream at most (priced rounds)
    batched: bool = false, // an external drafter's shared heads: drafted in one call at the allocated budgets
    costs: bool = false, // the steep window costs above
    fault: Fault = .none,
};

const Run = struct {
    tokens: [most_lanes][]u32 = @splat(&.{}),
    traces: [most_lanes][]Win = @splat(&.{}),
    count: usize = 0,
    rounds: u64 = 0, // target verify calls: one a step while any lane is live
    widest_rows: usize = 0, // the most rows one forward held
    widest_lanes: usize = 0, // the most windows one forward held
    drafted: u64 = 0,
    accepted: u64 = 0,

    fn deinit(r: *Run) void {
        for (r.tokens[0..r.count], r.traces[0..r.count]) |tk, tr| {
            gpa.free(tk);
            gpa.free(tr);
        }
    }
};

/// The fake target behind an observing wrapper: each lane's windows recorded, faults planted on request.
const Probe = struct {
    target: fake.Fake,
    vt: be.Backend.VTable = undefined,
    fault: Fault = .none,
    streams: []sm.Stream = &.{},
    traces: [most_lanes]std.ArrayList(Win) = @splat(.empty),
    widest_rows: usize = 0,
    widest_lanes: usize = 0,

    fn deinit(p: *Probe) void {
        for (&p.traces) |*tr| tr.deinit(gpa);
        p.target.deinit();
    }

    fn self(ptr: *anyopaque) *Probe {
        const target: *fake.Fake = @ptrCast(@alignCast(ptr));
        return @fieldParentPtr("target", target);
    }

    fn backend(p: *Probe) be.Backend {
        p.vt = p.target.backend().vtable.*;
        p.vt.verify = verify;
        p.vt.keep = keep;
        return .{ .ptr = &p.target, .vtable = &p.vt, .chunk_invariant = true };
    }

    fn laneOf(p: *const Probe, s: *const sm.Stream) usize {
        for (p.streams, 0..) |*x, i| if (x == s) return i;
        unreachable;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const p = self(ptr);
        var rows: usize = 0;
        for (windows) |w| {
            rows += w.rows();
            try p.traces[p.laneOf(w.stream)].append(gpa, .{ .position = w.positions[0], .rows = @intCast(w.rows()) });
        }
        p.widest_rows = @max(p.widest_rows, rows);
        p.widest_lanes = @max(p.widest_lanes, windows.len);
        try p.target.backend().verify(windows, out);
        // planted: the first window's rows read the last window's lane (a mixed-up slot or row offset)
        if (p.fault == .cross_lane and windows.len > 1) {
            const last = out[windows.len - 1].sampled;
            for (out[0].sampled, 0..) |*v, r| v.* = last[@min(r, last.len - 1)];
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const p = self(ptr);
        // planted: a shared round leaves rejected drafts in its caches (the rollback never runs)
        if (p.fault == .skip_rollback and windows.len > 1) return;
        return p.target.backend().keep(windows, paths);
    }
};

/// A lane's cache must be its prompt and committed tokens (the pending one not yet fed), never a rejected draft.
fn checkCache(target: *const fake.Fake, s: *sm.Stream) !void {
    const cache = target.cache(s) orelse return;
    const prompt = s.prompt();
    const emitted = s.emitted();
    if (cache.len > prompt.len + emitted.len) return error.CacheMismatch;
    for (cache, 0..) |row, at| {
        const want = if (at < prompt.len) prompt[at] else emitted[at - prompt.len];
        if (row != want) return error.CacheMismatch;
    }
}

fn model(o: Opts) config.Model {
    return .{
        .exact_width = 8,
        .mtp = true,
        .speculate = true,
        .drafts = 4,
        .lane_depth = o.depth,
        .copy_drafts = false,
        .hidden_rows = true,
        .batch_rows = o.batch_rows,
        .shared_mtp_cap = o.shared_cap,
        .draft_streams = o.batched,
        .allocate_shared_drafts = o.batched,
        .window_costs = if (o.costs) &steep else &.{},
    };
}

/// Lanes first..first+lanes added together and served to the end, each step's caches checked.
fn cohort(o: Opts) !Run {
    var cfg = try config.Config.init(gpa, model(o), 8, 7);
    defer cfg.deinit(gpa);
    cfg.timed = false;
    var probe: Probe = .{ .target = .{ .gpa = gpa }, .fault = o.fault };
    defer probe.deinit();
    var clock: fake.FixedClock = .{};
    var e = Engine.init(gpa, &cfg, probe.backend(), clock.clock());
    defer e.deinit();
    var bufs: [most_lanes][prompt_len]u32 = undefined;
    var streams: [most_lanes]sm.Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| {
        if (!s.finished) e.discard(s);
        s.deinit(gpa);
    };
    for (0..o.lanes) |k| {
        const i = o.first + k;
        streams[k] = try sm.Stream.init(gpa, .{
            .id = ids[i],
            .prompt = promptOf(&bufs[k], i),
            .max_new = maxNewOf(i),
            .sampling = samplingOf(i),
            .drafts = o.drafts,
        });
        made += 1;
    }
    probe.streams = streams[0..o.lanes];
    for (streams[0..o.lanes]) |*s| try e.addStream(s);
    var steps: usize = 0;
    while (e.activeCount() > 0) : (steps += 1) {
        if (steps > 4096) return error.NoProgress;
        try e.step();
        for (streams[0..o.lanes]) |*s| try checkCache(&probe.target, s);
    }
    var run: Run = .{ .rounds = probe.target.rounds, .widest_rows = probe.widest_rows, .widest_lanes = probe.widest_lanes };
    errdefer run.deinit();
    for (streams[0..o.lanes], 0..) |*s, k| {
        run.tokens[k] = try gpa.dupe(u32, s.emitted());
        run.traces[k] = &.{};
        run.count += 1;
        run.traces[k] = try gpa.dupe(Win, probe.traces[k].items);
        run.drafted += s.drafted;
        run.accepted += s.accepted;
    }
    return run;
}

/// Each lane's lone runs: drafted at the lane depth, and with drafts off (the `--no-drafts` serving path).
const Refs = struct {
    drafted: [most_lanes][]u32 = @splat(&.{}),
    plain: [most_lanes][]u32 = @splat(&.{}),
    traces: [most_lanes][]Win = @splat(&.{}),
    rounds: [most_lanes]u64 = @splat(0),
    made: usize = 0,

    fn init() !Refs {
        var r: Refs = .{};
        errdefer r.deinit();
        for (0..most_lanes) |i| {
            var lone = try cohort(.{ .first = i, .lanes = 1 });
            defer lone.deinit();
            var plain = try cohort(.{ .first = i, .lanes = 1, .drafts = false });
            defer plain.deinit();
            if (lone.accepted == 0) return error.LaneNeverAcceptedADraft;
            r.drafted[i] = try gpa.dupe(u32, lone.tokens[0]);
            r.plain[i] = &.{};
            r.traces[i] = &.{};
            r.made += 1;
            r.plain[i] = try gpa.dupe(u32, plain.tokens[0]);
            r.traces[i] = try gpa.dupe(Win, lone.traces[0]);
            r.rounds[i] = lone.rounds;
        }
        return r;
    }

    fn deinit(r: *Refs) void {
        for (0..r.made) |i| {
            gpa.free(r.drafted[i]);
            gpa.free(r.plain[i]);
            gpa.free(r.traces[i]);
        }
    }
};

fn sameWindows(a: []const Win, b: []const Win) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (x.position != y.position or x.rows != y.rows) return false;
    return true;
}

/// The batch-invariance verdict for one cohort run against the lone references of its lanes.
fn check(run: *const Run, refs: *const Refs, first: usize, windows: bool) !void {
    for (0..run.count) |k| {
        const i = first + k;
        if (!std.mem.eql(u32, refs.plain[i], refs.drafted[i])) return error.DraftsChangedLoneTokens;
        if (!std.mem.eql(u32, refs.drafted[i], run.tokens[k])) return error.LaneTokenMismatch;
        if (windows and !sameWindows(refs.traces[i], run.traces[k])) return error.LaneWindowMismatch;
    }
}

/// Each window holds its pending row and min(lane_depth, room - 1) drafts: every lane drafts in every round.
fn checkEveryRoundDrafts(trace: []const Win, lane: usize) !void {
    if (trace.len == 0) return error.LaneNeverRan;
    for (trace) |w| {
        const emitted: i64 = @as(i64, @intCast(w.position)) - prompt_len; // row 0 is keyed at cache_len + 1
        const room = @as(i64, maxNewOf(lane)) - emitted;
        const want = 1 + std.math.clamp(room - 1, 0, lane_depth);
        if (w.rows != want) return error.LaneSkippedDrafts;
    }
}

test "multi-lane drafts: C = 1..32 lanes commit their lone and no-draft tokens and keep their lone windows" {
    var refs = try Refs.init();
    defer refs.deinit();
    var longest: u64 = 0;
    for (refs.rounds) |r| longest = @max(longest, r);
    for (1..most_lanes + 1) |c| {
        var run = try cohort(.{ .lanes = c });
        defer run.deinit();
        try check(&run, &refs, 0, true);
        for (run.traces[0..c], 0..) |tr, i| try checkEveryRoundDrafts(tr, i);
        // every lane holds a window in every step: the cohort ends when its longest lane does alone
        var most: u64 = 0;
        for (refs.rounds[0..c]) |r| most = @max(most, r);
        try t.expectEqual(most, run.rounds);
        try t.expectEqual(c, run.widest_lanes);
        try t.expect(run.widest_rows <= wide_rows);
        try t.expect(run.widest_rows > c or c == 1);
        try t.expect(run.accepted > 0);
    }
    try t.expect(longest > 0);
}

test "multi-lane drafts: cohorts of lanes first..31 match their own lanes' lone runs and windows" {
    var refs = try Refs.init();
    defer refs.deinit();
    for ([_]usize{ 2, 7, 16, 31 }) |first| {
        const c = most_lanes - first;
        var run = try cohort(.{ .first = first, .lanes = c });
        defer run.deinit();
        try check(&run, &refs, first, true);
        for (run.traces[0..c], first..) |tr, i| try checkEveryRoundDrafts(tr, i);
    }
}

test "multi-lane drafts: no-draft cohorts of 1..32 lanes commit the same tokens as the drafted lanes alone" {
    var refs = try Refs.init();
    defer refs.deinit();
    for ([_]usize{ 1, 2, 3, 8, 16, 31, 32 }) |c| {
        var run = try cohort(.{ .lanes = c, .drafts = false });
        defer run.deinit();
        try check(&run, &refs, 0, false);
        try t.expectEqual(@as(u64, 0), run.drafted);
        try t.expectEqual(c, run.widest_rows);
    }
}

test "multi-lane drafts: rows short of every lane's window take turns, never cut a lane's window" {
    var refs = try Refs.init();
    defer refs.deinit();
    for ([_]u32{ 32, 48, 100 }) |rows| {
        var run = try cohort(.{ .lanes = most_lanes, .batch_rows = rows });
        defer run.deinit();
        try check(&run, &refs, 0, true);
        try t.expect(run.widest_rows <= rows);
        try t.expect(run.widest_lanes < most_lanes);
        var most: u64 = 0;
        for (refs.rounds) |r| most = @max(most, r);
        try t.expect(run.rounds > most);
        for (run.traces[0..most_lanes], 0..) |tr, i| try checkEveryRoundDrafts(tr, i);
    }
}

test "multi-lane drafts: the priced policy keeps tokens but its windows follow the cohort (what lane_depth lifts)" {
    var refs = try Refs.init();
    defer refs.deinit();
    var run = try cohort(.{ .lanes = most_lanes, .depth = 0, .batch_rows = 32 });
    defer run.deinit();
    try check(&run, &refs, 0, false);
    // 32 lanes in 32 rows: every shared window is its pending row alone, no lane drafts while all are live
    try t.expectEqual(@as(usize, 32), run.widest_rows);
    var plain_first: usize = 0;
    for (run.traces[0..most_lanes]) |tr| plain_first += @intFromBool(tr.len > 1 and tr[1].rows == 1);
    try t.expectEqual(@as(usize, most_lanes), plain_first);
    try t.expectError(error.LaneWindowMismatch, check(&run, &refs, 0, true));
}

test "multi-lane drafts: a shared head cap neither cuts a lane's first drafts nor its later ones" {
    var refs = try Refs.init();
    defer refs.deinit();
    for ([_]usize{ 2, 32 }) |c| {
        var run = try cohort(.{ .lanes = c, .shared_cap = 1 });
        defer run.deinit();
        try check(&run, &refs, 0, true);
        for (run.traces[0..c], 0..) |tr, i| try checkEveryRoundDrafts(tr, i);
    }
}

test "multi-lane drafts: batched heads and draft-pricing cost tables leave every lane its lone windows" {
    var refs = try Refs.init();
    defer refs.deinit();
    for ([_][2]bool{ .{ true, false }, .{ false, true }, .{ true, true } }) |mode| {
        for ([_]usize{ 2, 9, 32 }) |c| {
            var run = try cohort(.{ .lanes = c, .batched = mode[0], .costs = mode[1] });
            defer run.deinit();
            try check(&run, &refs, 0, true);
            for (run.traces[0..c], 0..) |tr, i| try checkEveryRoundDrafts(tr, i);
        }
    }
}

fn noCopy(_: *anyopaque, _: *const depth.Who) bool {
    return false;
}

test "multi-lane drafts: a lane's head depth ignores the rule's mode and budget, within the lane's room" {
    var table: @import("table.zig").Table = .{};
    defer table.deinit(gpa);
    var unused: u8 = 0;
    const probe: depth.Probe = .{ .ptr = &unused, .copy = noCopy };
    for ([_]bool{ false, true }) |nodes| {
        var rule: depth.Rule = .{
            .gpa = gpa,
            .k = .{ .lane_depth = lane_depth },
            .prior = &.{0.6},
            .most_drafts = 4,
            .family_costs = &table,
            .shared_costs = &table,
            .mtp_step_ms = 0,
            .plain_guard = false,
            .node_probabilities = nodes,
            .granted_depth = nodes,
            .confidence_floor = if (nodes) 0.5 else null,
            .batch_rows = 32,
        };
        defer rule.deinit();
        var state: ?depth.State = null;
        defer if (state) |*st| st.deinit(gpa);
        for ([_]i64{ 0, 1, 2, 3, 4, 40 }) |room| {
            for ([_]?i64{ null, 0, 1, 4 }) |budget| {
                var who: depth.Who = .{ .state = &state, .draft_room = room, .finished = false, .forced = false, .granted = 1 };
                const want = std.math.clamp(room - 1, 0, lane_depth);
                try t.expectEqual(want, try rule.headDepth(&who, budget, probe));
                try t.expectEqual(want, try rule.depth(who));
                who.forced = true;
                try t.expectEqual(@as(i64, 0), try rule.headDepth(&who, budget, probe));
            }
        }
    }
}

test "multi-lane drafts: planted cross-lane contamination is caught at every cohort of two or more" {
    var refs = try Refs.init();
    defer refs.deinit();
    for ([_]usize{ 2, 3, 8, 17, 32 }) |c| {
        var run = cohort(.{ .lanes = c, .fault = .cross_lane }) catch |err| {
            try t.expectEqual(error.CacheMismatch, err);
            continue;
        };
        defer run.deinit();
        try t.expectError(error.LaneTokenMismatch, check(&run, &refs, 0, false));
    }
    var lone = try cohort(.{ .first = 4, .lanes = 1, .fault = .cross_lane });
    defer lone.deinit();
    try check(&lone, &refs, 4, true);
}

test "multi-lane drafts: a planted skipped rollback is caught in the caches at every cohort of two or more" {
    var refs = try Refs.init();
    defer refs.deinit();
    for ([_]usize{ 2, 4, 9, 32 }) |c| try t.expectError(error.CacheMismatch, cohort(.{ .lanes = c, .fault = .skip_rollback }));
    var lone = try cohort(.{ .first = 9, .lanes = 1, .fault = .skip_rollback });
    defer lone.deinit();
    try check(&lone, &refs, 9, true);
}

test "multi-lane drafts: lane_depth stays within the head's drafts and off without a head or with lone trees" {
    const cases = [_]struct { m: config.Model, want: i64 }{
        .{ .m = .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 4, .lane_depth = 3, .hidden_rows = true }, .want = 3 },
        .{ .m = .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 2, .lane_depth = 6, .hidden_rows = true }, .want = 2 },
        .{ .m = .{ .exact_width = 3, .mtp = true, .speculate = true, .drafts = 7, .lane_depth = 6, .hidden_rows = true }, .want = 2 },
        .{ .m = .{ .exact_width = 8, .mtp = false, .speculate = true, .drafts = 4, .lane_depth = 3, .hidden_rows = true }, .want = 0 },
        .{ .m = .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 4, .lane_depth = 3, .shared_heads = false }, .want = 0 },
        .{ .m = .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 4, .lane_depth = 3, .head_trees = true }, .want = 0 },
        .{ .m = .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 4 }, .want = 0 },
    };
    for (cases) |c| {
        var cfg = try config.Config.init(gpa, c.m, 8, 7);
        defer cfg.deinit(gpa);
        try t.expectEqual(c.want, cfg.k.lane_depth);
    }
}

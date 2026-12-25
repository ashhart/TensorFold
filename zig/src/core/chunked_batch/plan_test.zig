//! The round planner's rules: who gets rows, how many, and that no budget or arrival order can starve a prompt.
const std = @import("std");
const plan = @import("plan.zig");
const t = std.testing;

const cut: @import("cuts.zig").Cuts = .{ .step = 4096, .grid = 128 };

test "every decoding lane's pending row, drafts a level at a time, then the prompt with the fewest rows left" {
    var p: plan.Planner = .{ .limits = .{ .budget = 512, .floor = 64, .snaps = 3 } };
    const lanes = [_]plan.Lane{
        .{ .at = 900, .len = 900, .drafts = 5 },
        .{ .at = 0, .len = 6000, .cuts = cut },
        .{ .at = 40, .len = 12, .drafts = 5, .carries = true },
        .{ .at = 128, .len = 400, .cuts = cut },
        .{ .at = 77, .len = 70 },
    };
    var out: [lanes.len]plan.Segment = undefined;
    const round = p.next(&lanes, &out);
    const Segment = plan.Segment;
    const want = [_]Segment{
        .{ .lane = 0, .kind = .decode, .start = 900, .rows = 6, .logits = 6 },
        .{ .lane = 2, .kind = .decode, .start = 40, .rows = 4, .offset = 6, .logits = 4, .snaps = 3 },
        .{ .lane = 4, .kind = .decode, .start = 77, .rows = 1, .offset = 10, .logits = 1, .snap_at = 3 },
        .{ .lane = 3, .kind = .prompt, .start = 128, .rows = 272, .offset = 11, .logits = 1, .solo = true, .snap_at = 3 },
        .{ .lane = 1, .kind = .prompt, .start = 0, .rows = 128, .offset = 283, .snap_at = 3 }, // of 229 left
    };
    try t.expectEqual(want.len, round.segments.len);
    for (want, round.segments) |w, got| try t.expectEqualDeep(w, got);
    try t.expectEqual(11, round.decode);
    try t.expectEqual(400, round.prompt);
    try t.expectEqual(3, round.snaps);
    try t.expectEqual(101, p.book.left);
}

test "a chunk no cut fits is its round's only prompt chunk, and the next rounds pay its extra rows" {
    var p: plan.Planner = .{ .limits = .{ .budget = 1024, .floor = 64 } };
    var out: [3]plan.Segment = undefined;
    const whole: @import("cuts.zig").Cuts = .{ .step = 4096 };
    const decoder: plan.Lane = .{ .at = 9, .len = 9 };
    const short: plan.Lane = .{ .at = 0, .len = 200, .cuts = whole };
    var long: plan.Lane = .{ .at = 0, .len = 5000, .cuts = whole };
    const first = p.next(&.{ decoder, short, long }, &out);
    try t.expectEqual(200, first.prompt); // the long one waits for a round it can open
    try t.expectEqual(0, p.book.owed);
    const second = p.next(&.{ decoder, long }, &out);
    try t.expectEqual(4096, second.prompt);
    try t.expectEqual(4096 - 1023, p.book.owed);
    long.at = 4096;
    for ([_]u32{ 0, 0, 0, 904 }) |rows| try t.expectEqual(rows, p.next(&.{ decoder, long }, &out).prompt);
    try t.expectEqual(0, p.book.owed); // 3073 rows took three rounds and 4 rows of the fourth
}

test "with more decoders than the budget holds, each still gets its row and prompts still get the floor" {
    var p: plan.Planner = .{ .limits = .{ .budget = 4, .floor = 3 } };
    var lanes: [9]plan.Lane = @splat(.{ .at = 5, .len = 5, .drafts = 2 });
    lanes[4] = .{ .at = 0, .len = 50, .cuts = .{ .grid = 1 } };
    var out: [9]plan.Segment = undefined;
    const round = p.next(&lanes, &out);
    try t.expectEqual(8, round.decode);
    try t.expectEqual(17, round.prompt); // the nearest cut that leaves no narrow forward
    try t.expectEqual(14, p.book.owed);
}

test "drafts leave prompts the floor while a prompt waits, and take the whole budget when none does" {
    var p: plan.Planner = .{ .limits = .{ .budget = 40, .floor = 24 } };
    const decoder: plan.Lane = .{ .at = 5, .len = 5, .drafts = 9 };
    const prompt: plan.Lane = .{ .at = 0, .len = 500, .cuts = .{ .grid = 1 } };
    var out: [5]plan.Segment = undefined;
    const beside = p.next(&.{ decoder, decoder, prompt, decoder }, &out);
    try t.expectEqual(16, beside.decode);
    try t.expectEqual(24, beside.prompt);
    for (beside.segments[0..3], [_]u32{ 6, 5, 5 }) |s, rows| try t.expectEqual(rows, s.rows);
    const alone = p.next(&.{ decoder, decoder, decoder, decoder, decoder }, &out);
    try t.expectEqual(40, alone.decode);
    for (alone.segments) |s| try t.expectEqual(8, s.rows);
}

/// What holds for every round, whatever the lanes.
fn check(p: *const plan.Planner, before: u64, lanes: []const plan.Lane, round: plan.Round) !void {
    const l = p.limits;
    var rows: u32 = 0;
    var snaps: u32 = 0;
    var decoders: u32 = 0;
    var seen: [32]bool = @splat(false);
    for (lanes) |x| decoders += @intFromBool(!x.filling());
    for (round.segments) |s| {
        const x = lanes[s.lane];
        try t.expect(!seen[s.lane] and s.rows > 0 and s.start == x.at and s.offset == rows and s.snap_at == snaps);
        seen[s.lane] = true;
        rows += s.rows;
        snaps += s.snaps;
        if (s.kind == .decode) {
            try t.expect(!x.filling() and s.rows <= 1 + x.drafts and s.logits == s.rows);
            try t.expectEqual(if (x.carries) s.rows - 1 else 0, s.snaps);
        } else {
            try t.expect(x.filling() and s.start + s.rows <= x.cuts.solo(x.len, x.at).to and s.snaps == 0);
            try t.expectEqual(@intFromBool(s.start + s.rows == x.len), s.logits);
        }
    }
    for (lanes, 0..) |x, i| try t.expect(x.filling() or seen[i]);
    try t.expect(rows == round.decode + round.prompt and snaps == round.snaps and snaps <= l.snaps);
    try t.expect(round.decode <= @max(decoders, l.budget -| if (decoders < lanes.len) l.floor else 0));
    const room = @max(l.floor, l.budget -| round.decode);
    if (before >= room) try t.expectEqual(0, round.prompt);
    if (round.prompt > room -| before) try t.expectEqual(decoders + 1, round.segments.len); // over only when alone
}

test "random lanes: rounds keep every bound, equal inputs give equal rounds, and rows stay within the budgets" {
    for (0..60) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        var p: plan.Planner = .{ .limits = .{
            .budget = r.intRangeAtMost(u32, 40, 900),
            .floor = r.intRangeAtMost(u32, 1, 8),
            .snaps = r.uintLessThan(u32, 20),
        } };
        var twin = p;
        var lanes: [12]plan.Lane = undefined;
        for (&lanes) |*x| x.* = .{
            .at = 0,
            .len = r.intRangeAtMost(u32, 1, 3000),
            .drafts = r.uintLessThan(u32, 6),
            .carries = r.boolean(),
            .cuts = .{ .step = r.intRangeAtMost(u32, 20, 600), .grid = ([_]u32{ 0, 1, 8, 64 })[r.uintLessThan(usize, 4)] },
            .background = r.boolean(),
        };
        var ran: u64 = 0;
        for (1..40) |round_n| {
            var out: [12]plan.Segment = undefined;
            var again: [12]plan.Segment = undefined;
            const before = p.book.owed;
            const round = p.next(&lanes, &out);
            const same = twin.next(&lanes, &again);
            try t.expectEqual(round.segments.len, same.segments.len);
            for (round.segments, same.segments) |a, b| try t.expect(std.meta.eql(a, b));
            try check(&p, before, &lanes, round);
            ran += round.decode + round.prompt;
            try t.expect(ran <= round_n * p.limits.budget + 600);
            for (&lanes) |*x| x.waited += @intFromBool(x.filling());
            for (round.segments) |s| {
                lanes[s.lane].at += if (s.kind == .prompt) s.rows else r.intRangeAtMost(u32, 1, s.rows);
                lanes[s.lane].waited = 0;
            }
        }
    }
}

test "a long prompt keeps moving under endless short ones, whether or not its chunks can be cut" {
    for ([_]u32{ 0, 128 }) |grid| {
        var p: plan.Planner = .{ .limits = .{ .budget = 512, .floor = 64 } };
        var lanes = [_]plan.Lane{
            .{ .at = 5, .len = 5 },
            .{ .at = 0, .len = 20000, .background = true, .cuts = .{ .step = 4096, .grid = grid } },
            .{ .at = 0, .len = 400 },
        };
        var rounds: u32 = 0;
        while (lanes[1].filling()) : (rounds += 1) {
            var out: [3]plan.Segment = undefined;
            const round = p.next(&lanes, &out);
            for (lanes[1..]) |*x| x.waited += 1;
            for (round.segments) |s| if (s.kind == .prompt) {
                lanes[s.lane].at += s.rows;
                lanes[s.lane].waited = 0;
            };
            if (!lanes[2].filling()) lanes[2] = .{ .at = 0, .len = 400 }; // the next short prompt has already come
            try t.expect(rounds < 1200);
        }
    }
}

test "a window keeps its state whole, or goes back to the state saved after the last row that stands" {
    const s: plan.Segment = .{ .lane = 0, .kind = .decode, .start = 100, .rows = 5, .snap_at = 7, .snaps = 4 };
    try t.expectEqualDeep(plan.Commit{ .at = 105, .snap = null }, plan.commit(s, 5));
    try t.expectEqualDeep(plan.Commit{ .at = 104, .snap = 10 }, plan.commit(s, 4));
    try t.expectEqualDeep(plan.Commit{ .at = 101, .snap = 7 }, plan.commit(s, 1));
    const rows: plan.Segment = .{ .lane = 0, .kind = .decode, .start = 100, .rows = 5 }; // attention only
    try t.expectEqualDeep(plan.Commit{ .at = 102, .snap = null }, plan.commit(rows, 2));
}

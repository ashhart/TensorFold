//! Scripted GPU-free measurements exercise the same pass used by Metal timing.
const std = @import("std");
const rule = @import("cost_rule.zig");

const Script = struct {
    at: usize = 0,
    window_calls: usize = 0,
    head_calls: usize = 0,
    events: [128]u8 = undefined,
    count: usize = 0,
    retry: bool = false,
    reject_head: bool = false,

    fn record(s: *Script, event: u8) void {
        s.events[s.count] = event;
        s.count += 1;
    }

    const Windows = struct {
        script: *Script,
        pub fn time(w: Windows, i: usize) !f64 {
            const s = w.script;
            s.at = i;
            s.window_calls += 1;
            s.record(@intCast(i));
            return if (s.retry) (if (i == 0) 12 else 18) else (if (i == 0) 10 else 20);
        }
    };

    const Heads = struct {
        script: *Script,
        pub fn time(h: Heads, _: usize) !f64 {
            const s = h.script;
            s.head_calls += 1;
            s.record(255);
            if (s.reject_head) return error.UnexpectedHead;
            return if (s.at == 0) (if (s.retry) 0.35 else 0.34) else 0.61;
        }
    };
};

const Spell = struct {
    from: usize,
    to: usize,
    factor: f64,
    at: usize = 0,

    pub fn time(s: *Spell, i: usize) !f64 {
        defer s.at += 1;
        const factor: f64 = if (s.from <= s.at and s.at < s.to) s.factor else 1;
        return factor * @as(f64, @floatFromInt(i + 1));
    }
};

test "steady windows: a single slowdown beyond drift scales all widths or none" {
    for ([_]f64{ 1.10, 1.14, 1.15, 1.16, 1.17, 1.27, 1.40 }) |factor| for (1..11) |n| {
        var ms: [10]f64 = undefined;
        var next: [10]f64 = undefined;
        var best: [10]f64 = undefined;
        const limit = (n + 1) * rule.reps;
        for (0..limit + 1) |from| for (from..limit + 1) |to| {
            var spell: Spell = .{ .from = from, .to = to, .factor = factor };
            try rule.steadyWindows(&spell, ms[0..n], next[0..n], best[0..n]);
            try std.testing.expect(spell.at <= limit);
            if (from == to or (from == 0 and to == limit)) {
                try std.testing.expectEqual(2 * (n + 1), spell.at);
                try std.testing.expectEqual(if (from == to) 1 else factor, ms[0]);
            }
            for (ms[0..n], 1..) |m, w| {
                const base: f64 = @floatFromInt(w);
                try std.testing.expect(m >= base and m <= factor * base);
                if (factor > 1 + rule.drift) try std.testing.expectEqual(ms[0] * base, m);
            }
        };
    };
}

const Passes = struct {
    runs: []const [2]f64,
    at: usize = 0,
    fail_at: ?usize = null,
    bad_at: ?usize = null,
    bad: f64 = 0,

    pub fn time(s: *Passes, i: usize) !f64 {
        const slot = s.at % 3;
        try std.testing.expectEqual(if (slot == 0) 1 else slot - 1, i);
        if (s.at / 3 >= s.runs.len) return error.ExtraPass;
        if (s.fail_at == s.at) return error.TimerFailed;
        defer s.at += 1;
        if (s.bad_at == s.at) return s.bad;
        return if (slot == 0) 1 else s.runs[s.at / 3][i];
    }

    fn check(runs: []const [2]f64, expected: [2]f64) !void {
        var s: Passes = .{ .runs = runs };
        var ms: [3][2]f64 = undefined;
        try rule.steadyWindows(&s, &ms[0], &ms[1], &ms[2]);
        try std.testing.expectEqual(3 * runs.len, s.at);
        try std.testing.expectEqualSlices(f64, &expected, &ms[0]);
    }
};

test "steady windows: run the widest first each pass and discard its reading" {
    var s: Script = .{};
    var ms: [3][3]f64 = undefined;
    try rule.steadyWindows(Script.Windows{ .script = &s }, &ms[0], &ms[1], &ms[2]);
    try std.testing.expectEqualSlices(u8, &.{ 2, 0, 1, 2, 2, 0, 1, 2 }, s.events[0..s.count]);
    try Passes.check(&.{ .{ 100, 110 }, .{ 110, 100 } }, .{ 100, 100 });
}

test "steady windows: retry a slow first pass" {
    try Passes.check(&.{ .{ 130, 100 }, .{ 100, 100 }, .{ 100, 100 } }, .{ 100, 100 });
}

test "steady windows: keep only the first agreeing pair" {
    try Passes.check(&.{ .{ 100, 133 }, .{ 133, 133 }, .{ 133, 133 } }, .{ 133, 133 });
    try Passes.check(&.{ .{ 100, 116 }, .{ 100, 100 }, .{ 116, 100 }, .{ 115, 110 } }, .{ 115, 100 });
}

test "steady windows: accept the drift limit in both directions" {
    try Passes.check(&.{ .{ 100, 115 }, .{ 115, 100 } }, .{ 100, 100 });
}

const drifting = [rule.reps][2]f64{
    .{ 100, 120 }, .{ 110, 140 }, .{ 140, 120 }, .{ 110, 140 },
    .{ 140, 120 }, .{ 110, 140 }, .{ 140, 100 },
};

test "steady windows: keep all minima when no pair agrees" {
    try Passes.check(&drifting, .{ 100, 100 });
}

test "steady windows: agreement on the last pass beats earlier minima" {
    var runs = drifting;
    runs[rule.reps - 1] = .{ 115, 130 };
    try Passes.check(&runs, .{ 110, 130 });
}

test "steady windows: propagate failures and reject invalid times including each leading window" {
    var ms: [3][2]f64 = undefined;
    for (0..3 * drifting.len) |at| {
        var failed: Passes = .{ .runs = &drifting, .fail_at = at };
        try std.testing.expectError(error.TimerFailed, rule.steadyWindows(&failed, &ms[0], &ms[1], &ms[2]));
        for ([_]f64{ 0, -1, std.math.inf(f64), std.math.nan(f64) }) |bad| {
            var s: Passes = .{ .runs = &drifting, .bad_at = at, .bad = bad };
            try std.testing.expectError(error.InvalidWindowCost, rule.steadyWindows(&s, &ms[0], &ms[1], &ms[2]));
        }
    }
}

test "steady windows: shift a periodic delay off the same width on successive passes" {
    const Clock = struct {
        const base = [_]f64{ 174, 196, 210, 226, 231, 243, 253, 260, 269 };
        period: f64,
        tick: f64 = 500,
        now: f64 = 0,

        pub fn time(c: *@This(), i: usize) !f64 {
            const start = c.now;
            c.now += base[i];
            if (c.now >= c.tick) {
                c.tick += c.period;
                c.now += 8;
            }
            return c.now - start;
        }
    };
    for ([_]f64{ 1000, 2000 }) |period| {
        var plain: Clock = .{ .period = period };
        for (0..2) |_| for (Clock.base, 0..) |base, i| {
            const took = try plain.time(i);
            if (i == 2) try std.testing.expectEqual(base + 8, took);
        };
        var shifted: Clock = .{ .period = period };
        var ms: [3][Clock.base.len]f64 = undefined;
        try rule.steadyWindows(&shifted, &ms[0], &ms[1], &ms[2]);
        try std.testing.expectEqualSlices(f64, &Clock.base, &ms[0]);
    }
}

test "the head is sampled once between widths and keeps the pass minimum" {
    var s: Script = .{};
    var ms: [3]f64 = undefined;
    var head: f64 = 0;
    try rule.measure(Script.Windows{ .script = &s }, Script.Heads{ .script = &s }, &ms, &head, false);
    try std.testing.expectEqual(@as(f64, 0.34), head);
    try std.testing.expectEqual(@as(usize, 3), s.head_calls);
    try std.testing.expectEqual(@as(usize, 24), s.window_calls);
    var window: usize = 0;
    for (s.events[0..s.count]) |event| {
        if (event == 255) continue;
        const pass = window / 3;
        const slot = window % 3;
        const index = if (pass > 0 and pass % 2 == 1) 2 - slot else slot;
        try std.testing.expectEqual(@as(u8, @intCast(index)), event);
        window += 1;
    }
}

test "an end-only slow stretch cannot set the head level" {
    var s: Script = .{};
    var ms: [2]f64 = undefined;
    var head: f64 = 0;
    try rule.measure(Script.Windows{ .script = &s }, Script.Heads{ .script = &s }, &ms, &head, false);
    try std.testing.expectEqualSlices(f64, &.{ 10, 20 }, &ms);
    try std.testing.expectEqual(@as(f64, 0.34), head);
}

test "head-only drift retries the head and windows while retaining faster values" {
    var s: Script = .{};
    var ms: [2]f64 = undefined;
    var head: f64 = 0.5;
    try rule.measure(Script.Windows{ .script = &s }, Script.Heads{ .script = &s }, &ms, null, false);
    try std.testing.expect(!rule.drifted(&ms, &.{ 10, 20 }));
    try std.testing.expect(rule.drifted(&.{head}, &.{0.34}));
    s.retry = true;
    try rule.measure(Script.Windows{ .script = &s }, Script.Heads{ .script = &s }, &ms, &head, true);
    try std.testing.expectEqualSlices(f64, &.{ 10, 18 }, &ms);
    try std.testing.expectEqual(@as(f64, 0.35), head);
    try std.testing.expectEqual(@as(usize, 2), s.head_calls);
    s.retry = false;
    s.at = 1;
    head = 0.2;
    try rule.measure(Script.Windows{ .script = &s }, Script.Heads{ .script = &s }, &ms, &head, true);
    try std.testing.expectEqual(@as(f64, 0.2), head);
}

test "headless passes never invoke the head timer and head errors propagate" {
    var s: Script = .{ .reject_head = true };
    var ms: [2]f64 = undefined;
    try rule.measure(Script.Windows{ .script = &s }, Script.Heads{ .script = &s }, &ms, null, false);
    try std.testing.expectEqual(@as(usize, 0), s.head_calls);
    var head: f64 = 0;
    try std.testing.expectError(error.UnexpectedHead, rule.measure(Script.Windows{ .script = &s }, Script.Heads{ .script = &s }, &ms, &head, false));
}

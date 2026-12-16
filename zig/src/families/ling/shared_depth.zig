//! One draft depth for every stream of a shared round: the one whose timed rounds give the most tokens a ms.
const std = @import("std");

/// A round drafts 0, 1 or 2 tokens a stream; every probe_every rounds two run at another depth, so it stays measured.
const depths = 3;
const probe_every = 32;

pub const Rounds = struct {
    ms: [9][depths]?f64 = @splat(@splat(null)), // a round's ms by its streams (engine.max_shared at most) and depth
    kept: [depths]?f64 = @splat(null), // drafts a window keeps by its depth, decayed
    at: ?u64 = null, // when the timed round's verify began (null: none, or a prompt pass ran since)
    streams: usize = 0,
    timed: ?usize = null, // the timed round's windows' depth (null: mixed, or it drafted another depth)
    chosen: u64 = 0,

    /// A shared verify of `streams` windows of `windows` drafts each begins at `ns`: the round before it is timed.
    pub fn begin(r: *Rounds, ns: u64, streams: usize, windows: ?usize) void {
        if (r.at) |at| if (r.timed) |d| blend(&r.ms[r.streams][d], @as(f64, @floatFromInt(ns - at)) / 1e6, 0.25);
        r.at = ns;
        r.streams = @min(streams, 8);
        r.timed = windows;
    }

    /// A window of `drafts` drafts kept `kept` of them.
    pub fn keep(r: *Rounds, drafts: usize, kept: usize) void {
        if (drafts < depths) blend(&r.kept[drafts], @floatFromInt(kept), 0.05);
    }

    /// The depth for every stream of this round, at most `most`: an unmeasured one first, else the best.
    pub fn pick(r: *Rounds, most: usize) usize {
        r.chosen += 1;
        const d = r.best(@min(most, depths - 1));
        if (r.timed != null and r.timed.? != d) r.timed = null;
        return d;
    }

    fn best(r: *Rounds, top: usize) usize {
        var won: ?usize = null;
        var rate: f64 = 0;
        var unmeasured: ?usize = null;
        var rates: [depths]f64 = undefined;
        for (0..top + 1) |d| {
            const kept = if (d == 0) 0 else r.kept[d] orelse std.math.nan(f64);
            const x = (1 + kept) / (r.ms[r.streams][d] orelse std.math.nan(f64));
            rates[d] = x;
            if (std.math.isNan(x) and unmeasured == null) unmeasured = d;
            if (x > rate) {
                won = d;
                rate = x;
            }
        }
        const other = unmeasured orelse (r.chosen / probe_every) % (top + 1);
        // a depth well behind the best is probed eight times as rarely: its rounds cost the most
        const far = unmeasured == null and rates[other] < 0.75 * rate;
        const every: u64 = if (unmeasured != null) 4 else if (far) 8 * probe_every else probe_every;
        return if (won != null and (r.chosen % every > 1 or other == won.?)) won.? else other; // probes run two rounds
    }
};

fn blend(x: *?f64, v: f64, rate: f64) void {
    x.* = if (x.*) |o| o + rate * (v - o) else v;
}

test "eight streams draft one depth together, the one their timed rounds price best" {
    const ms = [_]u64{ 113, 182, 240 };
    for ([_][depths]usize{ .{ 0, 1, 1 }, .{ 0, 0, 0 } }, [_]usize{ 1, 0 }) |kept, want| {
        var r: Rounds = .{};
        var ns: u64 = 0;
        var d: ?usize = null;
        var hits: usize = 0;
        for (0..256) |i| {
            r.begin(ns, 8, d);
            if (d) |x| for (0..8) |_| r.keep(x, kept[x]);
            d = r.pick(2);
            hits += @intFromBool(i >= 64 and d.? == want);
            ns += ms[d.?] * 1_000_000;
        }
        try std.testing.expect(hits >= 176); // the best depth, bar the probes that keep the others measured
        if (want == 0) try std.testing.expect(hits >= 190); // depths 1 and 2 fall far behind: probed rarely
    }
}

//! Recall's reader: priced proposals, the quiet rounds after a miss, bands that back off and probe, graft candidates.
const std = @import("std");
const recall = @import("recall.zig");
const Rates = recall.Rates;
const gpa = std.testing.allocator;

fn ids(comptime n: usize, from: u32) [n]u32 {
    var out: [n]u32 = undefined;
    for (&out, 0..) |*t, i| t.* = from + @as(u32, @intCast(i));
    return out;
}

const Fixture = struct {
    shared: recall.Shared,

    fn init() !Fixture {
        return .{ .shared = .{ .io = std.testing.io, .record = try recall.Record.init(gpa, 14) } };
    }

    fn deinit(f: *Fixture) void {
        f.shared.record.deinit();
    }
};

test "bands, and a copy's expected tokens at a per-id rate" {
    try std.testing.expectEqual(@as(usize, 0), Rates.band(16));
    try std.testing.expectEqual(@as(usize, 0), Rates.band(31));
    try std.testing.expectEqual(@as(usize, 1), Rates.band(32));
    try std.testing.expectEqual(@as(usize, 2), Rates.band(64));
    try std.testing.expectApproxEqAbs(@as(f64, 1.75), recall.expected(0.5, 2), 1e-12);
    try std.testing.expectEqual(@as(f64, 1), recall.expected(0, 15));
}

test "a long enough match is proposed, a short one is not, and a copy that lands nothing quiets the stream" {
    var f = try Fixture.init();
    defer f.deinit();
    const seg = ids(100, 100);
    try f.shared.record.add(&seg);
    var r: recall.Reader = .{ .gpa = gpa, .shared = &f.shared };
    defer r.deinit();
    try std.testing.expectEqualSlices(u32, seg[70..76], r.propose(seg[0..70], 6, 0));
    try std.testing.expectEqual(@as(u64, 1), r.lookups);
    _ = r.propose(seg[0..70], 6, 0); // the same context again in its round: no second lookup
    try std.testing.expectEqual(@as(u64, 1), r.lookups);
    r.observe(6, 0, 0); // the 64-id band still pays after one miss: only the quiet rounds hold it back
    for (1..5) |round| try std.testing.expectEqual(@as(usize, 0), r.propose(seg[0..71], 6, round).len);
    try std.testing.expectEqualSlices(u32, seg[71..77], r.propose(seg[0..71], 6, 5));
    try std.testing.expectEqual(@as(usize, 0), r.propose(seg[4..18], 6, 6).len); // 14 matched ids: under min_match
}

test "a band whose copies miss stops proposing, probes ever more rarely, and a landed probe ends the backoff" {
    var f = try Fixture.init();
    defer f.deinit();
    const seg = ids(200, 1000);
    try f.shared.record.add(&seg);
    var r: recall.Reader = .{ .gpa = gpa, .shared = &f.shared };
    defer r.deinit();
    f.shared.rates.landed[0] = 0.1; // the 16-31 band's copies have landed next to nothing
    f.shared.rates.missed[0] = 10;
    var round: u64 = 0;
    var offered: usize = 0;
    var probes_seen: usize = 0;
    for (0..64) |i| { // a priced-out band still offers its probes: one every probe_every lookups
        round += 10;
        const got = r.propose(seg[i .. i + 20], 8, round);
        if (got.len > 0) {
            offered += 1;
            probes_seen += @intFromBool(r.probing);
            r.observe(@intCast(got.len), 0, round);
        }
    }
    try std.testing.expect(offered >= 1 and offered == probes_seen and offered <= 2);
    try std.testing.expect(f.shared.rates.probe_every > 32);
    f.shared.rates.observe(0, 8, 8, true);
    try std.testing.expectEqual(@as(u32, 32), f.shared.rates.probe_every);
}

test "the stream's own rounds set the bar a copy must beat" {
    var f = try Fixture.init();
    defer f.deinit();
    const seg = ids(60, 500);
    try f.shared.record.add(&seg);
    var r: recall.Reader = .{ .gpa = gpa, .shared = &f.shared };
    defer r.deinit();
    for (0..40) |_| r.noteHead(6); // a head that lands six tokens a round
    try std.testing.expectEqual(@as(usize, 0), r.propose(seg[0..20], 4, 0).len); // 0.6 an id over four ids: under six
    r.memo = null;
    for (0..40) |_| r.noteHead(1);
    try std.testing.expectEqual(@as(usize, 4), r.propose(seg[0..20], 4, 0).len);
}

test "graft candidates are distinct continuations weighted up to the cap" {
    var f = try Fixture.init();
    defer f.deinit();
    const ctx = ids(20, 300);
    try f.shared.record.add(&(ctx ++ [_]u32{ 7, 8, 9 }));
    try f.shared.record.add(&(ctx ++ [_]u32{ 7, 8, 9 }));
    try f.shared.record.add(&(ctx ++ [_]u32{ 4, 5 }));
    var r: recall.Reader = .{ .gpa = gpa, .shared = &f.shared };
    defer r.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const got = try r.candidates(arena.allocator(), &ctx, 3, 8, 16);
    try std.testing.expectEqual(@as(usize, 2), got.len);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, got[0].tokens);
    try std.testing.expectEqualSlices(u32, &.{ 7, 8, 9 }, got[1].tokens);
    try std.testing.expect(got[0].recalled and got[0].weight == 16);
}

test "two contexts of one length and last id are each asked of the record, in one round" {
    var f = try Fixture.init();
    defer f.deinit();
    const a = ids(40, 100);
    var b = ids(40, 600);
    b[19] = a[19]; // the same last id at the same length
    try f.shared.record.add(&a);
    try f.shared.record.add(&b);
    var r: recall.Reader = .{ .gpa = gpa, .shared = &f.shared };
    defer r.deinit();
    try std.testing.expectEqualSlices(u32, a[20..26], r.propose(a[0..20], 6, 0));
    try std.testing.expectEqualSlices(u32, b[20..26], r.propose(b[0..20], 6, 0));
    try std.testing.expectEqual(@as(u64, 2), r.lookups);
}

test "an ask no band can pay for leaves the record unwalked until its probe" {
    var f = try Fixture.init();
    defer f.deinit();
    const seg = ids(200, 2000);
    try f.shared.record.add(&seg);
    var r: recall.Reader = .{ .gpa = gpa, .shared = &f.shared };
    defer r.deinit();
    for (0..40) |_| r.noteHead(16); // a head no copy of 8 ids can beat
    for (0..31) |i| try std.testing.expectEqual(@as(usize, 0), r.propose(seg[i .. i + 20], 8, 100 + i).len);
    try std.testing.expectEqual(@as(u64, 0), r.lookups);
    try std.testing.expectEqual(@as(usize, 8), r.propose(seg[31..51], 8, 200).len); // the 32nd: a probe walks
    try std.testing.expect(r.lookups == 1 and r.probing);
}

test "short 8-15 matches cap proposal length by sub-tier, preserve legacy head=2 and graft threshold" {
    var f = try Fixture.init();
    defer f.deinit();
    const seg = ids(60, 400);
    try f.shared.record.add(&seg);
    var r: recall.Reader = .{
        .gpa = gpa,
        .shared = &f.shared,
        .params = .{ .min_match = 8, .short_max = 8 },
        .short_head = 1.0,
    };
    defer r.deinit();
    try std.testing.expectEqual(@as(f64, 2), r.head); // legacy 16+ baseline untouched
    // 10-token match (tier 0: 8-11) caps at short_max/2 = 4 even when most = 63.
    try std.testing.expectEqualSlices(u32, seg[10..14], r.propose(seg[0..10], 63, 0));
    r.observe(4, 4, 0);
    // 13-token match (tier 1: 12-15) caps at short_max = 8 even when most = 63.
    try std.testing.expectEqualSlices(u32, seg[13..21], r.propose(seg[0..13], 63, 1));
    r.observe(8, 8, 1);
    // 16-token match graduates to full width (most) through stock band 0.
    const full = r.propose(seg[0..16], 30, 2);
    try std.testing.expectEqual(@as(usize, 30), full.len);
    try std.testing.expectEqualSlices(u32, seg[16..46], full);
    try std.testing.expect(r.last_short == null);
    // Graft candidates preserve the original 16-token minimum even when min_match = 8.
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    try std.testing.expectEqual(@as(usize, 0), (try r.candidates(arena.allocator(), seg[0..12], 3, 8, 16)).len);
    try std.testing.expectEqual(@as(usize, 1), (try r.candidates(arena.allocator(), seg[0..16], 3, 8, 16)).len);
}

test "short-tier misses back off independently without polluting long bands or blocking 16+ matches" {
    var f = try Fixture.init();
    defer f.deinit();
    const seg = ids(80, 900);
    try f.shared.record.add(&seg);
    var r: recall.Reader = .{
        .gpa = gpa,
        .shared = &f.shared,
        .params = .{ .min_match = 8, .short_max = 8 },
        .short_head = 1.0,
    };
    defer r.deinit();
    const long_landed_before = f.shared.rates.landed;
    const long_missed_before = f.shared.rates.missed;
    const long_probe_before = f.shared.rates.probe_every;
    // Miss 1 on tier 0 (9-token match): quiets tier 0 for 4 rounds, leaves tier 1 and 16+ open immediately.
    try std.testing.expectEqual(@as(usize, 4), r.propose(seg[0..9], 63, 0).len);
    r.observe(4, 0, 0);
    try std.testing.expectEqual(@as(usize, 0), r.propose(seg[1..10], 63, 1).len); // tier 0 quiet
    try std.testing.expectEqual(@as(usize, 8), r.propose(seg[0..13], 63, 1).len); // tier 1 still active
    r.memo = null;
    try std.testing.expectEqual(@as(usize, 20), r.propose(seg[0..20], 20, 1).len); // 16+ band still active
    r.memo = null;
    // Miss 2 after tier-0 quiet expires: drops tier 0 below short_min_gain (1.25) -> priced out to probes.
    try std.testing.expectEqual(@as(usize, 4), r.propose(seg[2..11], 63, 5).len);
    r.observe(4, 0, 5);
    try std.testing.expect(!f.shared.rates.short.pays(0, 4, 1.25));
    // Tier 0 quiet backoff doubles on consecutive misses (4 -> 8 rounds: quiet through round 13).
    try std.testing.expectEqual(@as(usize, 0), r.propose(seg[3..12], 63, 12).len);
    // Priced out on subsequent lookups until the 32nd triggers a probe, then doubles probe_every on miss.
    var probed: usize = 0;
    for (0..40) |i| {
        const round = 20 + i * 20;
        const got = r.propose(seg[i .. i + 9], 63, round);
        if (got.len > 0) {
            probed += 1;
            try std.testing.expect(r.probing);
            r.observe(@intCast(got.len), 0, round);
        }
    }
    try std.testing.expectEqual(@as(usize, 1), probed);
    try std.testing.expectEqual(@as(u32, 64), f.shared.rates.short.probe_every[0]);
    // Long-band telemetry and probe cadence were never modified by short-tier misses.
    try std.testing.expectEqual(long_landed_before, f.shared.rates.landed);
    try std.testing.expectEqual(long_missed_before, f.shared.rates.missed);
    try std.testing.expectEqual(long_probe_before, f.shared.rates.probe_every);
    // A landed probe resets tier-0 probe_every back to 32.
    f.shared.rates.observeShort(0, 4, 4, true);
    try std.testing.expectEqual(@as(u32, 32), f.shared.rates.short.probe_every[0]);
}

test "short matches stay below a strong MTP head while remaining active on a no-MTP short_head=1 stream" {
    var f = try Fixture.init();
    defer f.deinit();
    const seg = ids(40, 1200);
    try f.shared.record.add(&seg);
    var mtp_reader: recall.Reader = .{
        .gpa = gpa,
        .shared = &f.shared,
        .params = .{ .min_match = 8, .short_max = 8 },
    };
    defer mtp_reader.deinit();
    for (0..40) |_| mtp_reader.noteHead(4);
    try std.testing.expectEqual(@as(usize, 0), mtp_reader.propose(seg[0..10], 16, 0).len);
    var plain_reader: recall.Reader = .{
        .gpa = gpa,
        .shared = &f.shared,
        .params = .{ .min_match = 8, .short_max = 8 },
        .short_head = 1.0,
    };
    defer plain_reader.deinit();
    try std.testing.expectEqual(@as(usize, 4), plain_reader.propose(seg[0..10], 16, 0).len);
}

test "a profitable short tier leaves the cold long tier's stock probe schedule intact" {
    var f = try Fixture.init();
    defer f.deinit();
    const seg = ids(64, 200);
    try f.shared.record.add(&seg);
    f.shared.rates.landed = @splat(0);
    f.shared.rates.missed = @splat(1);
    var r: recall.Reader = .{ .gpa = gpa, .shared = &f.shared, .params = .{ .min_match = 8 } };
    defer r.deinit();
    for (0..32) |i| {
        r.noteHead(2);
        const offered = r.propose(seg[0..25], 15, i);
        if (i == 31) try std.testing.expectEqualSlices(u32, seg[25..40], offered) else try std.testing.expectEqual(@as(usize, 0), offered.len);
    }
}

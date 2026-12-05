//! A round's draft rules: greedy chains stop at 0.6 beside another open stream and go 6 deep in wide rounds.
const std = @import("std");
const t = std.testing;
const lanes = @import("lanes");
const draft = @import("cuda_lanes_draft.zig");
const mtp = @import("cuda_mtp.zig");

/// The fields `rule` and `stopFor` read from the backend: its lanes by stream and its alone rules.
const Fake = struct {
    lanes: std.AutoHashMapUnmanaged(*lanes.Stream, void) = .empty,
    depth_greedy: usize = mtp.default_depth_greedy,
    confidence: f64 = mtp.default_confidence,
};

fn stream(finished: bool, paused: bool) lanes.Stream {
    var s: lanes.Stream = undefined;
    s.finished = finished;
    s.paused = paused;
    return s;
}

test "draft rule: alone the engine's; beside an open stream greedy stops at 0.6; wide rounds 6 deep" {
    var f: Fake = .{};
    defer f.lanes.deinit(t.allocator);
    var a = stream(false, false);
    var b = stream(false, false);
    var done = stream(true, false);
    var held = stream(false, true);
    try f.lanes.put(t.allocator, &a, {});
    try t.expectEqual(draft.Rule{ .greedy = 8, .greedy_stop = -0.4 }, draft.rule(&f, 1));
    // a finished stream not yet released and a paused one leave it alone
    try f.lanes.put(t.allocator, &done, {});
    try f.lanes.put(t.allocator, &held, {});
    try t.expectEqual(draft.Rule{ .greedy = 8, .greedy_stop = -0.4 }, draft.rule(&f, 1));
    // another open stream (decoding, or filling / resuming its prompt with no drafts asked)
    try f.lanes.put(t.allocator, &b, {});
    try t.expectEqual(draft.Rule{ .greedy = 8, .greedy_stop = 0.6 }, draft.rule(&f, 1));
    try t.expectEqual(@as(usize, 8), draft.rule(&f, draft.default_wide).greedy);
    try t.expectEqual(mtp.default_depth, draft.rule(&f, draft.default_wide + 1).greedy);
    // a shallower greedy setting stays as set
    f.depth_greedy = 4;
    try t.expectEqual(@as(usize, 4), draft.rule(&f, 8).greedy);
}

test "draft rule: a sampled stream keeps the engine's stop rule, a greedy one takes the round's" {
    const f: Fake = .{};
    const r: draft.Rule = .{ .greedy = 8, .greedy_stop = 0.6 };
    try t.expectEqual(@as(f64, 0.6), draft.stopFor(&f, r, null));
    try t.expectEqual(@as(f64, 0.6), draft.stopFor(&f, r, .{ .seed = 1, .temperature = 0 }));
    try t.expectEqual(@as(f64, -0.4), draft.stopFor(&f, r, .{ .seed = 1, .temperature = 1 }));
}

/// The backend fields `deferred` reads for one drafting lane: an offloaded engine, the lane, its ops and the depth.
const GuardHost = struct {
    const Pooled = struct { pool: ?*u8 };
    const Seq = struct { cap: usize = 64, fed: usize = 0 };
    const Lane = struct { seq: Seq = .{}, draft: ?mtp.Draft = null, chain: mtp.Chain = .{} };
    const Engine = struct { n_layers: usize = 1, layers: [1]struct { exl3: ?*const Pooled } };
    const Ops = struct {
        taps: *[mtp.Draft.stash_rows]u64,
        pub fn rollback(_: Ops, _: *Seq, _: *mtp.Draft, _: usize) !void {}
        /// As cuda_mtp_stash.zig keeps a round, recording which streams rows it copies.
        pub fn stash(o: Ops, d: *mtp.Draft, next: []const u32, rows: u64) !bool {
            if (!d.canStash() or d.stashed + next.len > mtp.Draft.stash_rows) return false;
            o.taps[d.stashed] = rows;
            @memcpy(d.stash_next[d.stashed..][0..next.len], next);
            d.stashed += next.len;
            return true;
        }
    };

    engine: *const Engine,
    l: *Lane,
    taps: *[mtp.Draft.stash_rows]u64,
    depth: usize = mtp.default_depth,

    pub fn lane(h: *GuardHost, _: *lanes.Stream) !*Lane {
        return h.l;
    }
    pub fn ops(h: *GuardHost) Ops {
        return .{ .taps = h.taps };
    }
};

test "exl3: rounds a guarded lane runs without drafts all reach the head before it drafts again" {
    var byte: u8 = 0;
    const pooled: GuardHost.Pooled = .{ .pool = &byte };
    const engine: GuardHost.Engine = .{ .layers = .{.{ .exl3 = &pooled }} };
    var l: GuardHost.Lane = .{};
    l.draft = .{ .gpa = t.allocator, .kc = undefined, .vc = undefined, .ikc = undefined, .pooled = undefined, .cap = 64, .streams = undefined, .rows_cap = mtp.max_rows + mtp.Draft.stash_rows, .out = undefined, .logits = undefined, .dlogits = undefined, .best = undefined, .saved = undefined, .layout = undefined, .host = &.{} };
    const d = &l.draft.?;
    d.streams.ptr = 0x1000;
    var taps: [mtp.Draft.stash_rows]u64 = @splat(0);
    var host: GuardHost = .{ .engine = &engine, .l = &l, .taps = &taps };
    var s: lanes.Stream = undefined;
    const row0 = [_]u32{0};
    // the rate guard's plain streak: seven one-row windows without hidden rows and no drafts asked
    for (0..7) |i| {
        try t.expect(!draft.plainRound(&l)); // verify taps the round's row into d.streams
        const next = [_]u32{@intCast(100 + i)};
        try t.expect(try draft.deferred(&host, .{ .stream = &s, .rows = &row0, .follow = &next, .start = l.seq.fed, .position = l.seq.fed + 1, .depth = 0 }));
        l.seq.fed += 1;
    }
    // every skipped round waits for the head, in order, from the rows verify tapped
    try t.expectEqual(@as(usize, 7), d.stashed);
    try t.expectEqualSlices(u32, &.{ 100, 101, 102, 103, 104, 105, 106 }, d.stash_next[0..7]);
    for (taps[0..7]) |tap| try t.expectEqual(d.streams.ptr, tap);
    // the probe asks for drafts: not deferred, so ops.draft absorbs the seven kept rows before the probe's own row
    const probe = [_]u32{107};
    try t.expect(!try draft.deferred(&host, .{ .stream = &s, .rows = &row0, .follow = &probe, .start = l.seq.fed, .position = l.seq.fed + 1, .depth = 1 }));
    try t.expectEqual(@as(usize, 7), d.stashed);
}

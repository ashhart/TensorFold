//! Round draft rules: shared greedy chains keep configured confidence and go 6 deep in wide rounds.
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

test "draft rule: alone and beside open streams the engine's; wide rounds 6 deep" {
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
    try t.expectEqual(draft.Rule{ .greedy = 8, .greedy_stop = -0.4 }, draft.rule(&f, 1));
    try t.expectEqual(@as(usize, 8), draft.rule(&f, draft.default_wide).greedy);
    try t.expectEqual(mtp.default_depth, draft.rule(&f, draft.default_wide + 1).greedy);
    // a shallower greedy setting stays as set
    f.depth_greedy = 4;
    try t.expectEqual(@as(usize, 4), draft.rule(&f, 8).greedy);
}
test "draft rule: two open greedy lanes honour the configured confidence (#4803)" {
    var f: Fake = .{ .confidence = -0.15 };
    defer f.lanes.deinit(t.allocator);
    var a = stream(false, false);
    var b = stream(false, false);
    try f.lanes.put(t.allocator, &a, {});
    try f.lanes.put(t.allocator, &b, {});
    const r = draft.rule(&f, 2);
    try t.expectEqual(@as(f64, -0.15), r.greedy_stop);
    try t.expectEqual(@as(f64, -0.15), draft.stopFor(&f, r, null));
    try t.expectEqual(@as(f64, -0.15), draft.stopFor(&f, r, .{ .seed = 1, .temperature = 0 }));
}

test "draft rule: a sampled stream keeps the engine's stop rule, a greedy one takes the round's" {
    const f: Fake = .{};
    const r: draft.Rule = .{ .greedy = 8, .greedy_stop = 0.6 };
    try t.expectEqual(@as(f64, 0.6), draft.stopFor(&f, r, null));
    try t.expectEqual(@as(f64, 0.6), draft.stopFor(&f, r, .{ .seed = 1, .temperature = 0 }));
    try t.expectEqual(@as(f64, -0.4), draft.stopFor(&f, r, .{ .seed = 1, .temperature = 1 }));
}

test "Thor MTP batch-scaled depth ladder: C1 untouched, C2->7, C3-4->3, C5-8->2, C9+->1, kill switch works" {
    const l = draft.parseMtpLadder(null);
    try t.expect(l != null);
    try t.expectEqual(@as(usize, 8), draft.ladderCap(1, 8, l));
    try t.expectEqual(@as(usize, 6), draft.ladderCap(1, 6, l));
    try t.expectEqual(@as(usize, 7), draft.ladderCap(2, 8, l));
    try t.expectEqual(@as(usize, 6), draft.ladderCap(2, 6, l));
    try t.expectEqual(@as(usize, 3), draft.ladderCap(3, 8, l));
    try t.expectEqual(@as(usize, 3), draft.ladderCap(4, 8, l));
    try t.expectEqual(@as(usize, 2), draft.ladderCap(5, 6, l));
    try t.expectEqual(@as(usize, 2), draft.ladderCap(8, 6, l));
    try t.expectEqual(@as(usize, 1), draft.ladderCap(9, 6, l));
    try t.expectEqual(@as(usize, 1), draft.ladderCap(16, 6, l));
    try t.expectEqual(@as(?[4]usize, null), draft.parseMtpLadder("0"));
    try t.expectEqual(@as(usize, 6), draft.ladderCap(16, 6, null));
}

//! Preemption under allocation failure: an eviction or a restore that fails leaves each lane and swap with one owner.
const std = @import("std");
const pf = @import("preempt_fake.zig");
const preempt = @import("preempt.zig");
const sm = @import("stream.zig");
const Stream = sm.Stream;

const t = std.testing;
const gpa = t.allocator;
const p8 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
const p4 = [_]u32{ 2, 4, 6, 8 };

fn spec(id: []const u8, prompt: []const u32) sm.Spec {
    return .{ .id = id, .prompt = prompt, .max_new = 10, .drafts = false };
}

/// Each stream's tokens from one run with no eviction and no failing allocation.
fn reference(specs: []const sm.Spec, out: [][]u32) !void {
    const r = try pf.Rig.create(gpa, 0, 4, 64);
    defer r.destroy();
    var streams: [2]Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(gpa);
    for (specs, 0..) |sp, i| {
        streams[i] = try Stream.init(gpa, sp);
        made += 1;
        try r.e.addStream(&streams[i]);
    }
    while (r.e.activeCount() > 0) try r.e.step();
    for (streams[0..made], out) |*s, *o| o.* = try gpa.dupe(u32, s.emitted());
}

fn finish(r: *pf.Rig) !void {
    var guard: usize = 0;
    while (r.e.activeCount() > 0) : (guard += 1) {
        try t.expect(guard < 200);
        try r.e.step();
    }
}

test "preempt: an eviction whose swap allocation fails keeps the lane, its pages and its stream as they were" {
    const specs = [_]sm.Spec{ spec("a", &p4), spec("b", &p8) };
    var want: [2][]u32 = undefined;
    try reference(&specs, &want);
    defer for (want) |w| gpa.free(w);
    var fail_at: usize = 0;
    while (true) : (fail_at += 1) {
        const r = try pf.Rig.create(gpa, 0, 4, 64);
        defer r.destroy();
        var a = try Stream.init(gpa, specs[0]);
        defer a.deinit(gpa);
        var b = try Stream.init(gpa, specs[1]);
        defer b.deinit(gpa);
        try r.e.addStream(&a);
        try r.e.addStream(&b);
        try r.e.step();
        const pages = r.target.used_pages;
        const lane = r.target.lanes.getPtr(&b).?;
        const history = try gpa.dupe(u32, lane.history.items);
        defer gpa.free(history);
        const rec = lane.rec;
        var failing = t.FailingAllocator.init(gpa, .{ .fail_index = fail_at });
        r.target.a = failing.allocator();
        const got = preempt.evict(&r.e, &b);
        r.target.a = gpa;
        if (!failing.has_induced_failure) {
            try t.expect(try got);
            try t.expect(b.paused and r.target.live_swaps == 1);
            try finish(r);
            try t.expectEqualSlices(u32, want[0], a.emitted());
            try t.expectEqualSlices(u32, want[1], b.emitted());
            break;
        }
        try t.expectError(error.OutOfMemory, got);
        const kept = r.target.lanes.getPtr(&b) orelse return error.TestExpectedLane;
        try t.expectEqualSlices(u32, history, kept.history.items);
        try t.expectEqual(rec, kept.rec);
        try t.expectEqual(pages, r.target.used_pages);
        try t.expectEqual(@as(usize, 0), r.target.live_swaps);
        try t.expect(!b.paused and r.e.preempt.paused.items.len == 0);
        try finish(r);
        try t.expectEqual(@as(u32, 0), r.target.used_pages);
        try t.expectEqualSlices(u32, want[0], a.emitted());
        try t.expectEqualSlices(u32, want[1], b.emitted());
    }
    try t.expectEqual(@as(usize, 2), fail_at); // the swap bytes, then the swap record
}

test "preempt: a readmission whose restore allocation fails drops the swap once and publishes no lane" {
    const specs = [_]sm.Spec{spec("a", &p8)};
    var want: [1][]u32 = undefined;
    try reference(&specs, &want);
    defer gpa.free(want[0]);
    var fail_at: usize = 0;
    while (true) : (fail_at += 1) {
        const r = try pf.Rig.create(gpa, 0, 4, 64);
        defer r.destroy();
        var a = try Stream.init(gpa, specs[0]);
        defer a.deinit(gpa);
        try r.e.addStream(&a);
        try r.e.step();
        const history = try gpa.dupe(u32, r.target.lanes.getPtr(&a).?.history.items);
        defer gpa.free(history);
        try t.expect(try preempt.evict(&r.e, &a));
        var failing = t.FailingAllocator.init(gpa, .{ .fail_index = fail_at });
        r.target.a = failing.allocator();
        const got = preempt.readmit(&r.e);
        r.target.a = gpa;
        if (!failing.has_induced_failure) {
            try got;
            try t.expect(!a.paused and r.target.live_swaps == 0);
            try t.expectEqualSlices(u32, history, r.target.lanes.getPtr(&a).?.history.items);
            try finish(r);
            try t.expectEqualSlices(u32, want[0], a.emitted());
            break;
        }
        try t.expectError(error.OutOfMemory, got);
        try t.expectEqual(@as(usize, 0), r.target.live_swaps);
        try t.expect(r.target.lanes.getPtr(&a) == null);
        try t.expectEqual(@as(u32, 0), r.target.used_pages);
        try t.expectEqual(@as(usize, 0), r.target.restore_order.items.len);
        try t.expect(a.finished and !a.paused and a.reason == .@"error");
        try t.expect(r.e.preempt.restore_errors == 1 and r.e.preempt.paused.items.len == 0);
    }
    try t.expectEqual(@as(usize, 2), fail_at); // the history, then the restore order
}

test "preempt: detach refuses a preempted stream and keeps its answer for a stream paused by anything else" {
    const r = try pf.Rig.create(gpa, 0, 4, 64);
    defer r.destroy();
    var a = try Stream.init(gpa, spec("a", &p4));
    defer a.deinit(gpa);
    var b = try Stream.init(gpa, spec("b", &p8));
    defer b.deinit(gpa);
    try r.e.addStream(&a);
    try r.e.addStream(&b);
    try r.e.step();
    try t.expect(try preempt.evict(&r.e, &a));
    try t.expect(!r.e.detach(&a));
    b.paused = true; // a backend or reader pause: main detaches it
    try t.expect(r.e.detach(&b));
    b.paused = false;
    try r.e.adopt(&b);
    try finish(r);
    try t.expect(a.finished and b.finished and r.target.live_swaps == 0);
}

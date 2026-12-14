//! Spills: which pages go, raw bytes copied after the writes before them, and frames reused only once confirmed.
const std = @import("std");
const fake = @import("fake_device.zig");
const rig = @import("rig.zig");
const t = std.testing;

test "spill takes the oldest full pages of idle lanes first, never a tail or a pinned page" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(2, 2, 8);
    var r = try rig.Rig.init(&d, rig.paged(g, 12, 12, 1));
    defer r.deinit();
    const p = r.pager;
    const a = try p.openLane();
    const b = try p.openLane();
    for (0..3) |_| _ = try p.append(a); // a: pages born 1, 2, 3 (3 the tail)
    for (0..4) |_| _ = try p.append(b); // b: 4, 5, 6, 7
    try p.setActive(a, true);
    try p.setActive(b, false);
    try p.pin(b, 1, true);
    try t.expectEqual(@as(usize, 1), try p.spill(1));
    try t.expect(p.place(b, 0) == .spilling); // b is idle: its oldest page goes before a's older ones
    try t.expectEqual(@as(usize, 2), try p.spill(2));
    try t.expect(p.place(b, 1) == .device); // pinned
    try t.expect(p.place(b, 2) == .spilling);
    try t.expect(p.place(a, 0) == .spilling); // then the active lane, oldest first
    try t.expect(p.place(a, 1) == .device);
    try t.expectEqual(@as(usize, 1), try p.spill(10)); // only a's second page is left: tails and the pin stay
    try t.expect(p.place(a, 2) == .device and p.place(b, 3) == .device);
    try t.expectEqual(@as(usize, 0), try p.spill(10));
    try p.pin(b, 1, false);
    try t.expectError(error.HostKvNoPage, p.pin(b, 1, false));
    try t.expectEqual(@as(usize, 1), try p.spill(10));
}

test "a spill copies a page's raw bytes after the writes queued before it, in either stream order" {
    for ([_]fake.Order{ .first_stream_first, .last_stream_first }) |order| {
        var d = fake.driver();
        defer fake.deinit();
        fake.order = order;
        const g = rig.geometry(4, 4, 16);
        var r = try rig.Rig.init(&d, rig.paged(g, 4, 4, 1));
        defer r.deinit();
        const p = r.pager;
        const lane = try p.openLane();
        const first = try p.append(lane);
        var rows: [256]u8 = undefined;
        for (0..4) |l| rig.fillRow(rows[l * 64 ..][0..64], 3, 0, l);
        try r.write(first, &rows); // queued on compute, not yet run
        _ = try p.append(lane);
        try t.expectEqual(@as(usize, 1), try p.spill(1));
        try t.expectEqual(@as(usize, 1), try p.reap(true));
        const slot = p.place(lane, 0).host;
        try t.expectEqualSlices(u8, &rows, p.store.page(slot));
        try t.expectEqual(@as(usize, 0), fake.wild);
    }
}

test "a spilled page's frame stays taken until its copy is confirmed" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(2, 2, 8);
    var r = try rig.Rig.init(&d, rig.paged(g, 2, 4, 1));
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    _ = try p.append(lane);
    _ = try p.append(lane);
    try t.expectError(error.HostKvNoFrame, p.append(lane));
    try t.expectEqual(@as(usize, 1), try p.spill(4));
    try t.expectEqual(@as(usize, 0), try p.reap(false)); // the copy is queued, not done
    try t.expectError(error.HostKvNoFrame, p.append(lane));
    try t.expectEqual(@as(usize, 0), p.census().free_frames);
    fake.settle();
    try t.expectEqual(@as(usize, 1), try p.reap(false));
    try t.expect(p.place(lane, 0) == .host);
    _ = try p.append(lane);
}

test "the host slots bound how many pages spill, and lanes reopen in place" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(2, 2, 8);
    var r = try rig.Rig.init(&d, rig.paged(g, 8, 2, 1));
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    for (0..6) |_| _ = try p.append(lane);
    try t.expectEqual(@as(usize, 2), try p.spill(5));
    _ = try p.reap(true);
    try t.expectEqual(@as(usize, 0), try p.spill(5));
    try t.expectEqual(@as(usize, 0), p.census().free_slots);
    try p.close(lane);
    try t.expectError(error.HostKvLaneClosed, p.append(lane));
    try t.expectEqual(@as(usize, 2), p.census().free_slots);
    try t.expectEqual(@as(usize, 8), p.census().free_frames);
    try t.expectEqual(lane, try p.openLane());
    try t.expectError(error.HostKvNoLane, p.append(9));
}

test "nothing moves while a walk is open" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(2, 2, 8);
    var r = try rig.Rig.init(&d, rig.paged(g, 4, 2, 1));
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    _ = try p.append(lane);
    try p.begin(&.{lane});
    try t.expectError(error.HostKvStepOpen, p.spill(1));
    try t.expectError(error.HostKvStepOpen, p.reap(false));
    try t.expectError(error.HostKvStepOpen, p.append(lane));
    try t.expectError(error.HostKvStepOpen, p.close(lane));
    try t.expectError(error.HostKvStepOpen, p.begin(&.{lane}));
    p.abort();
}

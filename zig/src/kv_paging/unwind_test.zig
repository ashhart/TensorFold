//! Faults and teardown: closed lanes' moving pages, failed copies, fences and drains, failed allocations.
const std = @import("std");
const cuda = @import("cuda");
const fake = @import("fake_device.zig");
const rig = @import("rig.zig");
const Pager = @import("pager.zig").Pager;
const t = std.testing;

test "a lane closed while its pages spill gets its frames and slots back only when the copies land" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(2, 2, 8);
    var r = try rig.Rig.init(&d, rig.paged(g, 4, 4, 1));
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    for (0..4) |_| _ = try p.append(lane);
    try t.expectEqual(@as(usize, 3), try p.spill(3));
    try p.close(lane);
    try t.expectEqual(@as(usize, 1), p.census().free_frames); // only the tail's frame: three copies still read theirs
    try t.expectEqual(@as(usize, 1), p.census().free_slots);
    try t.expectEqual(lane, try p.openLane()); // the lane id is reused at once; the orphaned copies keep theirs
    fake.settle();
    try t.expectEqual(@as(usize, 3), try p.reap(false));
    try t.expectEqual(@as(usize, 4), p.census().free_frames);
    try t.expectEqual(@as(usize, 4), p.census().free_slots);
    try t.expectEqual(@as(usize, 0), p.census().host);
}

test "teardown with copies and reads queued drains before it frees: nothing freed busy, no wild copy" {
    for ([_]fake.Order{ .first_stream_first, .last_stream_first }) |order| {
        var d = fake.driver();
        defer fake.deinit();
        fake.order = order;
        const g = rig.geometry(4, 2, 8);
        var r = try rig.Rig.init(&d, rig.paged(g, 4, 4, 1));
        const p = r.pager;
        const lane = try p.openLane();
        for (0..4) |_| _ = try p.append(lane);
        _ = try p.spill(3);
        _ = try p.reap(true);
        _ = try p.spill(3); // nothing left but the tail
        try p.begin(&.{lane});
        _ = try p.layer(0);
        try p.done(0); // a walk left open, prefetches queued
        try t.expect(fake.pending() > 0);
        r.deinit();
        try t.expectEqual(@as(usize, 0), fake.freed_busy);
        try t.expectEqual(@as(usize, 0), fake.wild);
        try t.expectEqual(@as(usize, 0), fake.liveAllocations());
    }
}

test "every allocation that fails while paging starts is refused and leaks nothing" {
    const g = rig.geometry(4, 2, 8);
    const plan = rig.paged(g, 4, 4, 2);
    for ([_]*usize{ &fake.fail_device_alloc_in, &fake.fail_host_alloc_in, &fake.fail_event_in }) |counter| {
        var k: usize = 1;
        while (true) : (k += 1) {
            var d = fake.driver();
            defer fake.deinit();
            var compute = try cuda.Stream.init(&d, true);
            defer compute.deinit();
            counter.* = k;
            if (Pager.init(t.allocator, &d, plan, 0, compute)) |p| {
                p.deinit();
                counter.* = 0;
                break;
            } else |e| {
                try t.expect(e == error.HostKvPinnedMemory or e == error.HostKvRingMemory or e == error.NotReady);
                try t.expectEqual(@as(usize, 0), fake.liveAllocations());
            }
        }
        try t.expect(k > 1);
    }
    try t.checkAllAllocationFailures(t.allocator, startAndStop, .{plan});
}

fn startAndStop(a: std.mem.Allocator, plan: @import("budget.zig").Budget) !void {
    var d = fake.driver();
    defer fake.deinit();
    var compute = try cuda.Stream.init(&d, true);
    defer compute.deinit();
    const p = try Pager.init(a, &d, plan, 0, compute);
    p.deinit();
}

test "a spill copy that cannot be queued leaves the page on the device and its slot free" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(2, 2, 8);
    var r = try rig.Rig.init(&d, rig.paged(g, 4, 4, 1));
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    for (0..3) |_| _ = try p.append(lane);
    fake.fail_copy_in = 2; // the second page's copy
    try t.expectError(error.NotReady, p.spill(2));
    try t.expect(p.place(lane, 0) == .spilling);
    try t.expect(p.place(lane, 1) == .device);
    try t.expectEqual(@as(usize, 3), p.census().free_slots);
    _ = try p.reap(true);
    try t.expectEqual(@as(usize, 1), try p.spill(2));
}

test "a fence that cannot be placed stops spills and walks until both streams drain" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(2, 2, 8);
    var r = try rig.Rig.init(&d, rig.paged(g, 5, 4, 1));
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    for (0..5) |_| _ = try p.append(lane);
    fake.fail_wait_in = 1; // the copy stream's wait for the writes
    try t.expectError(error.HostKvFenceLost, p.spill(1));
    try t.expectError(error.HostKvFenceLost, p.spill(1));
    try t.expectError(error.HostKvFenceLost, p.begin(&.{lane}));
    try t.expect(p.place(lane, 0) == .device);
    try p.drain();
    fake.fail_record_in = 2; // the writes fence records; the copy's own proof does not
    try t.expectError(error.HostKvFenceLost, p.spill(1));
    try t.expect(p.place(lane, 0) == .spilling);
    fake.settle();
    try t.expectEqual(@as(usize, 0), try p.reap(true)); // landed, but nothing proves it: the frame stays taken
    try t.expectEqual(@as(usize, 0), p.census().free_frames);
    try t.expectError(error.HostKvFenceLost, p.spill(1));
    try p.drain();
    try t.expect(p.place(lane, 0) == .host);
    try t.expectEqual(@as(usize, 1), p.census().free_frames);
    try t.expectEqual(@as(usize, 2), try p.spill(2));
}

test "a walk whose prefetch fails is aborted, and the next walk reads exact rows" {
    var d = fake.driver();
    defer fake.deinit();
    fake.order = .last_stream_first;
    const g = rig.geometry(4, 2, 8);
    const lb = g.layerBytes();
    var r = try rig.Rig.init(&d, rig.paged(g, 4, 4, 1));
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    var rows: [2 * 64]u8 = undefined;
    for (0..2) |i| {
        const at = try p.append(lane);
        for (0..4) |l| rig.fillRow(rows[i * 64 + l * lb ..][0..lb], lane, i, l);
        try r.write(at, rows[i * 64 ..][0..64]);
    }
    _ = try p.spill(1);
    _ = try p.reap(true);
    try p.begin(&.{lane});
    _ = try p.layer(0);
    fake.fail_copy_in = 1; // layer 2's staging
    try t.expectError(error.NotReady, p.done(0));
    try t.expectError(error.HostKvStepFailed, p.layer(1));
    p.abort();
    var out = try cuda.DeviceBuffer.alloc(&d, 4 * 2 * lb);
    defer out.free();
    try p.begin(&.{lane});
    for (0..4) |l| {
        const table = try p.layer(@intCast(l));
        for (table, 0..) |src, e| try r.read(out.ptr + (l * 2 + e) * lb, src, lb);
        try p.done(@intCast(l));
    }
    try p.end();
    fake.settle();
    for (0..4) |l| for (0..2) |i| try t.expectEqualSlices(u8, rows[i * 64 + l * lb ..][0..lb], fake.bytes(out.ptr + (l * 2 + i) * lb, lb));
}

test "a walk aborted with reads queued lets those reads finish before the next walk refills the ring" {
    var d = fake.driver();
    defer fake.deinit();
    fake.order = .last_stream_first; // copies run first wherever no fence holds them
    const g = rig.geometry(2, 2, 8);
    const lb = g.layerBytes();
    var r = try rig.Rig.init(&d, rig.paged(g, 4, 2, 1));
    defer r.deinit();
    const p = r.pager;
    const a = try p.openLane();
    const b = try p.openLane();
    var rows: [4 * 32]u8 = undefined;
    for ([_]u32{ a, b }, 0..) |id, n| for (0..2) |i| {
        const page = rows[(n * 2 + i) * 32 ..][0..32];
        for (0..2) |l| rig.fillRow(page[l * lb ..][0..lb], id, i, l);
        try r.write(try p.append(id), page);
    };
    try t.expectEqual(@as(usize, 2), try p.spill(2));
    _ = try p.reap(true);
    var out = try cuda.DeviceBuffer.alloc(&d, 2 * lb);
    defer out.free();
    try p.begin(&.{a});
    const table = try p.layer(0);
    for (table, 0..) |src, e| try r.read(out.ptr + e * lb, src, lb);
    p.abort(); // the forward failed after queuing layer 0's reads: done(0) never ran
    try p.begin(&.{ b, a }); // ring slot 0 now stages b's first page
    for (0..2) |l| {
        _ = try p.layer(@intCast(l));
        try p.done(@intCast(l));
    }
    try p.end();
    fake.settle();
    try t.expectEqualSlices(u8, rows[0..lb], fake.bytes(out.ptr, lb)); // a's rows, not b's
}

test "a teardown whose streams cannot drain retains the ring, slots and copy stream for the copies still queued" {
    for ([_]usize{ 1, 2 }) |failing_sync| for ([_]fake.Order{ .first_stream_first, .last_stream_first }) |order| {
        var d = fake.driver();
        defer fake.deinit();
        fake.order = order;
        const g = rig.geometry(2, 2, 8);
        var r = try rig.Rig.init(&d, rig.paged(g, 4, 4, 1));
        const p = r.pager;
        const lane = try p.openLane();
        var rows: [4][32]u8 = undefined;
        for (&rows, 0..) |*row, i| {
            _ = try p.append(lane);
            rig.fillRow(row, lane, i, 0);
            try r.write(p.frameAddress(p.place(lane, @intCast(i)).device), row);
        }
        try t.expectEqual(@as(usize, 3), try p.spill(3));
        var landed: [3][]const u8 = undefined;
        for (&landed, 0..) |*out, i| out.* = p.store.page(p.place(lane, @intCast(i)).spilling.slot);
        const held = fake.liveAllocations();
        fake.fail_sync_in = failing_sync; // the copy stream's drain, then the compute stream's
        p.deinit();
        try t.expectEqual(held, fake.liveAllocations());
        try t.expectEqual(@as(usize, 0), fake.freed_busy);
        // arena and compute are borrowed: after a failed drain the caller frees them only once the device is idle
        fake.settle();
        try t.expectEqual(@as(usize, 0), fake.wild);
        for (landed, rows[0..3]) |host, row| try t.expectEqualSlices(u8, &row, host);
        r.arena.free();
        r.compute.deinit();
        try t.expectEqual(@as(usize, 0), fake.freed_busy);
        try t.expectEqual(held - 1, fake.liveAllocations());
    };
}

test "a split whose ring, slots or frame addresses would pass usize is refused before anything is allocated" {
    var d = fake.driver();
    defer fake.deinit();
    var compute = try cuda.Stream.init(&d, true);
    defer compute.deinit();
    const g = rig.geometry(2, 2, 8);
    var ring = rig.paged(g, 4, 4, 1);
    ring.ring_pages = std.math.maxInt(usize) / 2;
    var slots = rig.paged(g, 4, 4, 1);
    slots.host_pages = std.math.maxInt(usize) / g.page_bytes + 1;
    for ([_]@import("budget.zig").Budget{ ring, slots }) |plan| {
        try t.expectError(error.HostKvTooLarge, Pager.init(t.allocator, &d, plan, 0x1000, compute));
        try t.expectEqual(@as(usize, 0), fake.liveAllocations());
    }
    const top = std.math.maxInt(u64) - 4 * g.page_bytes;
    try t.expectError(error.HostKvTooLarge, Pager.init(t.allocator, &d, rig.paged(g, 4, 4, 1), top + 1, compute));
    try t.expectEqual(@as(usize, 0), fake.liveAllocations());
    (try Pager.init(t.allocator, &d, rig.paged(g, 4, 4, 1), top, compute)).deinit();
}

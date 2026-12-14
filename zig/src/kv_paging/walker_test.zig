//! The layer walk: tables in page order, staged rows landing before attention reads them, ring groups reused safely.
const std = @import("std");
const cuda = @import("cuda");
const fake = @import("fake_device.zig");
const rig = @import("rig.zig");
const t = std.testing;
const gpa = t.allocator;

/// Two lanes' pages filled with known rows, some spilled; every layer of a walk read into `out` in table order.
fn walkAll(order: fake.Order, lookahead: u32) !void {
    var d = fake.driver();
    defer fake.deinit();
    fake.order = order;
    const g = rig.geometry(6, 2, 8);
    const lb = g.layerBytes();
    var r = try rig.Rig.init(&d, rig.paged(g, 6, 4, lookahead));
    defer r.deinit();
    const p = r.pager;
    const lanes = [_]u32{ try p.openLane(), try p.openLane() };
    const counts = [_]usize{ 4, 2 };
    const rows = try gpa.alloc(u8, 6 * g.page_bytes);
    defer gpa.free(rows);
    var k: usize = 0;
    for (lanes, counts) |id, n| for (0..n) |i| {
        const at = try p.append(id);
        const page = rows[k * g.page_bytes ..][0..g.page_bytes];
        for (0..g.layers) |l| rig.fillRow(page[l * lb ..][0..lb], id, i, l);
        try r.write(at, page);
        k += 1;
    };
    try p.setActive(lanes[1], false);
    try t.expectEqual(@as(usize, 3), try p.spill(3));
    _ = try p.reap(true);
    try t.expect(p.place(lanes[1], 0) == .host and p.place(lanes[0], 0) == .host and p.place(lanes[0], 1) == .host);
    var out = try cuda.DeviceBuffer.alloc(&d, g.layers * 6 * lb);
    defer out.free();
    try p.begin(&lanes);
    for (0..g.layers) |l| {
        const table = try p.layer(@intCast(l));
        try t.expectEqual(@as(usize, 6), table.len);
        try t.expectEqual(@as(usize, 4), p.step.?.lane(table, 0).len);
        for (table, 0..) |src, e| try r.read(out.ptr + (l * 6 + e) * lb, src, lb);
        try p.done(@intCast(l));
    }
    try p.end();
    fake.settle();
    const got = fake.bytes(out.ptr, out.len);
    for (0..g.layers) |l| {
        var e: usize = 0;
        for (lanes, counts) |id, n| for (0..n) |i| {
            var want: [16]u8 = undefined;
            rig.fillRow(&want, id, i, l);
            try t.expectEqualSlices(u8, &want, got[(l * 6 + e) * lb ..][0..lb]);
            e += 1;
        };
    }
    try t.expectEqual(@as(usize, 0), fake.wild);
}

test "every layer reads each lane's pages in order, spilled ones from the ring, in either stream order" {
    for ([_]fake.Order{ .first_stream_first, .last_stream_first }) |order| for ([_]u32{ 1, 2, 5 }) |ahead| try walkAll(order, ahead);
}

test "the fake runs an unfenced read before the copy it needs (so the fences above are what make reads exact)" {
    var d = fake.driver();
    defer fake.deinit();
    var compute = try cuda.Stream.init(&d, true);
    defer compute.deinit();
    var copy = try cuda.Stream.init(&d, true);
    defer copy.deinit();
    var a = try cuda.DeviceBuffer.alloc(&d, 4);
    defer a.free();
    var b = try cuda.DeviceBuffer.alloc(&d, 4);
    defer b.free();
    @memset(fake.bytes(a.ptr, 4), 0);
    const fresh = [_]u8{ 9, 9, 9, 9 };
    try d.check(d.api.cuMemcpyHtoDAsync_v2(a.ptr, &fresh, 4, copy.handle), "");
    try d.check(d.api.cuMemcpyDtoDAsync_v2(b.ptr, a.ptr, 4, compute.handle), "");
    fake.settle();
    try t.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, fake.bytes(b.ptr, 4)); // the read ran first and saw stale bytes
}

test "a walk whose host pages exceed the ring is refused and leaves no walk open" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(2, 2, 8);
    var r = try rig.Rig.init(&d, .{ .geometry = g, .frames = 6, .host_pages = 4, .ring_pages = 1, .lookahead = 1 });
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    for (0..4) |_| _ = try p.append(lane);
    try t.expectEqual(@as(usize, 2), try p.spill(2));
    _ = try p.reap(true);
    try t.expectError(error.HostKvRingFull, p.begin(&.{lane}));
    try t.expect(p.step == null);
    try t.expectError(error.HostKvNoStep, p.layer(0));
}

test "layers go in order, and a walk ends only after its last layer" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(3, 2, 8);
    var r = try rig.Rig.init(&d, rig.paged(g, 4, 2, 1));
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    _ = try p.append(lane);
    try p.begin(&.{lane});
    try t.expectError(error.HostKvLayerOrder, p.layer(1));
    _ = try p.layer(0);
    try t.expectError(error.HostKvLayerOrder, p.done(1));
    try p.done(0);
    try t.expectError(error.HostKvLayerOrder, p.end());
    p.abort();
    try t.expect(p.step == null);
}

test "with no host pages a walk queues no copies: tables are the frames, as without paging" {
    var d = fake.driver();
    defer fake.deinit();
    const g = rig.geometry(4, 2, 8);
    var r = try rig.Rig.init(&d, .{ .geometry = g, .frames = 4 });
    defer r.deinit();
    const p = r.pager;
    const lane = try p.openLane();
    const first = try p.append(lane);
    _ = try p.append(lane);
    try t.expectEqual(@as(usize, 0), try p.spill(4));
    try p.begin(&.{lane});
    for (0..4) |l| {
        const table = try p.layer(@intCast(l));
        try t.expectEqual(first + l * g.layerBytes(), table[0]);
        try p.done(@intCast(l));
    }
    try p.end();
    try t.expectEqual(@as(usize, 0), fake.pending());
    try t.expectEqual(@as(usize, 0), fake.copies);
}

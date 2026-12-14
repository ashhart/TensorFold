//! The budget split: off is the plain frame count, on admits no fewer pages within the device bytes, and never wraps.
const std = @import("std");
const budget = @import("budget.zig");
const t = std.testing;

const g64: budget.Geometry = .{ .page_bytes = 64 * 1024, .layers = 64 };

test "paging off keeps every byte as frames, whatever the host bytes" {
    const b = try budget.plan(.{ .geometry = g64, .device_bytes = 100 * 64 * 1024 + 5, .host_bytes = 1 << 30 });
    try t.expectEqual(@as(usize, 100), b.frames);
    try t.expectEqual(@as(usize, 100), b.pages());
    try t.expect(!b.paged());
    try t.expectEqual(@as(usize, 0), try b.ringBytes());
}

test "paging on adds host pages, keeps the tails' frames and fits the device bytes" {
    const device = 100 * g64.page_bytes;
    const b = try budget.plan(.{ .geometry = g64, .device_bytes = device, .host_bytes = 300 * g64.page_bytes, .tail_frames = 8, .enabled = true });
    try t.expect(b.paged());
    try t.expect(b.frames >= 8);
    try t.expect(try b.deviceBytes() <= device);
    try t.expect(b.pages() > 100);
    try t.expectEqual(@as(usize, 300), b.host_pages); // two layers of 64 staged: 1/32 of a page each
    try t.expectEqual(b.host_pages, b.ring_pages);
    try t.expectEqual(@as(usize, 2 * 300 * 1024), try b.ringBytes());
}

test "host bytes bound the host pages, and the device bytes bound the ring" {
    const few = try budget.plan(.{ .geometry = g64, .device_bytes = 100 * g64.page_bytes, .host_bytes = 3 * g64.page_bytes + 7, .enabled = true });
    try t.expectEqual(@as(usize, 3), few.host_pages);
    const tight = try budget.plan(.{ .geometry = g64, .device_bytes = 10 * g64.page_bytes, .host_bytes = 1 << 40, .tail_frames = 2, .enabled = true });
    try t.expect(try tight.deviceBytes() <= 10 * g64.page_bytes);
    try t.expect(tight.frames >= 2);
    try t.expect(tight.pages() > 10);
}

test "a split that would not add a page falls back to the plain frames" {
    const two: budget.Geometry = .{ .page_bytes = 4096, .layers = 2 }; // one page streamed costs a whole frame
    const b = try budget.plan(.{ .geometry = two, .device_bytes = 50 * 4096, .host_bytes = 1 << 30, .enabled = true });
    try t.expect(!b.paged());
    try t.expectEqual(@as(usize, 50), b.pages());
    const no_tails = try budget.plan(.{ .geometry = g64, .device_bytes = 4 * g64.page_bytes, .host_bytes = 1 << 30, .tail_frames = 5, .enabled = true });
    try t.expect(!no_tails.paged());
    try t.expectEqual(@as(usize, 4), no_tails.pages());
}

test "for any device and host bytes, paging on admits at least as many pages as off" {
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const r = prng.random();
    for (0..2000) |_| {
        const layers: u32 = r.intRangeAtMost(u32, 1, 96);
        const g: budget.Geometry = .{ .page_bytes = layers * r.intRangeAtMost(usize, 1, 4096), .layers = layers };
        const device = r.intRangeAtMost(usize, 0, 400 * g.page_bytes);
        const ask: budget.Ask = .{ .geometry = g, .device_bytes = device, .host_bytes = r.intRangeAtMost(usize, 0, 400 * g.page_bytes), .tail_frames = r.intRangeAtMost(usize, 0, 16), .lookahead = r.intRangeAtMost(u32, 0, 4), .enabled = true };
        const on = try budget.plan(ask);
        var off_ask = ask;
        off_ask.enabled = false;
        const off = try budget.plan(off_ask);
        try t.expect(on.pages() >= off.pages());
        try t.expect(try on.deviceBytes() <= device);
        if (on.paged()) try t.expect(on.frames >= ask.tail_frames and on.ring_pages == on.host_pages);
    }
}

test "geometry a page cannot split by layer is refused" {
    try t.expectError(error.HostKvGeometry, budget.plan(.{ .geometry = .{ .page_bytes = 100, .layers = 3 }, .device_bytes = 1000 }));
    try t.expectError(error.HostKvGeometry, budget.plan(.{ .geometry = .{ .page_bytes = 0, .layers = 1 }, .device_bytes = 1000 }));
    try t.expectError(error.HostKvGeometry, budget.plan(.{ .geometry = .{ .page_bytes = 64, .layers = 0 }, .device_bytes = 1000 }));
}

const max = std.math.maxInt(usize);

test "a stage or tail product past usize falls back to the plain frames instead of wrapping" {
    const huge: budget.Geometry = .{ .page_bytes = 1 << 62, .layers = 2 };
    const deep = try budget.plan(.{ .geometry = huge, .device_bytes = max, .host_bytes = max, .lookahead = std.math.maxInt(u32), .enabled = true });
    try t.expect(!deep.paged());
    try t.expectEqual(max / (1 << 62), deep.frames);
    const tails = max / g64.page_bytes;
    const over = try budget.plan(.{ .geometry = g64, .device_bytes = max, .host_bytes = 1 << 40, .tail_frames = tails + 1, .enabled = true });
    try t.expect(!over.paged());
    try t.expectEqual(tails, over.frames);
    const edge = try budget.plan(.{ .geometry = g64, .device_bytes = max, .host_bytes = 1 << 40, .tail_frames = tails, .enabled = true });
    try t.expect(edge.pages() >= tails and edge.frames >= tails);
}

test "ring and device bytes fit exactly at usize's edge and are refused one past it" {
    const unit: budget.Geometry = .{ .page_bytes = 1, .layers = 1 };
    try t.expectEqual(@as(?usize, max), budget.product(&.{ max, 1 }));
    try t.expectEqual(@as(?usize, null), budget.product(&.{ max / 2 + 1, 2 }));
    const full: budget.Budget = .{ .geometry = unit, .frames = max };
    try t.expectEqual(max, try full.deviceBytes());
    var past = full;
    past.host_pages = 1;
    past.ring_pages = 1;
    try t.expectEqual(@as(usize, 1), try past.ringBytes());
    try t.expectError(error.HostKvTooLarge, past.deviceBytes());
    const ring: budget.Budget = .{ .geometry = unit, .frames = 0, .host_pages = 1, .ring_pages = max / 2, .lookahead = 1 };
    try t.expectEqual(max - 1, try ring.ringBytes());
    var wide = ring;
    wide.ring_pages += 1;
    try t.expectError(error.HostKvTooLarge, wide.ringBytes());
}

test "a split is refused when its frames pass the arena's address space or a u32 frame id" {
    const b: budget.Budget = .{ .geometry = g64, .frames = 4, .host_pages = 4, .ring_pages = 4, .lookahead = 1 };
    try b.check(0x1000);
    try b.check(std.math.maxInt(u64) - 4 * g64.page_bytes);
    try t.expectError(error.HostKvTooLarge, b.check(std.math.maxInt(u64) - 4 * g64.page_bytes + 1));
    var ids = b;
    ids.frames = @as(usize, std.math.maxInt(u32)) + 1;
    try t.expectError(error.HostKvTooLarge, ids.check(0x1000));
    var slots = b;
    slots.host_pages = max / g64.page_bytes + 1;
    try t.expectError(error.HostKvTooLarge, slots.check(0x1000));
}

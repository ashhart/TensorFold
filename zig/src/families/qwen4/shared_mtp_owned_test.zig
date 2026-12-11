const std = @import("std");
const m = @import("shared_mtp_owned.zig");
const p = @import("shared_mtp_absorb.zig");
const r = @import("shared_mtp_records.zig");
const t = std.testing;
const Fixture = struct {
    slots: m.Slots = .{},
    ledger: m.Ledger,
    facts: [2]r.SelectedLane = undefined,
    features: [2][258]u16 = undefined,
    follow: [2][129]u32 = undefined,
    rows: [2]usize = .{ 129, 127 },
    ring: [2]usize = .{ 0, 0 },
    fn init() !Fixture {
        var f: Fixture = .{ .ledger = try m.Ledger.init(.{ .host = 1 << 20, .device = 10000, .pinned = 1024 }, .{ .weights = 100, .state = 20, .last = 8, .batch = 30, .routing = 4, .logits = 6, .staging = 10, .pinned = 64, .host = 12 }, 16) };
        f.facts = .{ .{ .key = try f.slots.open(2), .context = 512, .head_enabled = true }, .{ .key = try f.slots.open(9), .context = 1024, .sampled = true } };
        for (&f.features, 0..) |*v, i| for (v, 0..) |*x, j| {
            x.* = @intCast(1 + i * 100 + j);
        };
        for (&f.follow, 0..) |*v, i| for (v, 0..) |*x, j| {
            x.* = @intCast(1000 + i * 100 + j);
        };
        return f;
    }
    fn frame(f: *Fixture) r.Frame {
        return .{ .round = 42, .geometry = .{ .runnable = 16, .selected = 2, .heads = 1, .context_min = 512, .context_max = 1024, .sampled = true, .mix = @splat(7) }, .slots = &f.facts };
    }
    fn inputs(f: *Fixture) [2]m.Input {
        return .{ .{ .key = f.facts[0].key, .at = 100, .shift = 40, .features = &f.features[0], .follow = f.follow[0][0..f.rows[0]], .ring_start = f.ring[0] }, .{ .key = f.facts[1].key, .at = 130, .shift = 96, .features = &f.features[1], .follow = f.follow[1][0..f.rows[1]], .ring_start = f.ring[1] } };
    }
    fn create(f: *Fixture, a: std.mem.Allocator) !*m.Owner {
        const source = f.inputs();
        return m.Owner.create(a, &f.ledger, &f.slots, f.frame(), &source, 2);
    }
};
fn drop(o: *m.Owner) void {
    if (o.flight) |w| o.completeDrained(w.ticket, false) catch unreachable;
    o.destroy() catch unreachable;
}

test "shared MTP ownership: independent frozen facts and copied ring rows survive source overwrite" {
    var f = try Fixture.init();
    f.ring[0] = 127;
    for (0..129) |i| {
        const at = (127 + i) % 129;
        f.features[0][at * 2] = @intCast(11 + i);
        f.features[0][at * 2 + 1] = @intCast(700 + i);
    }
    const o = try f.create(t.allocator);
    defer drop(o);
    f.facts[0].context = 1024;
    f.facts[1].context = 512;
    f.facts[0].head_enabled = false;
    @memset(&f.features[0], 0);
    @memset(&f.follow[0], 0);
    const w = (try o.next()).?;
    const view = try o.view(w.ticket);
    try t.expectEqual(@as(u32, 512), view.frame.slots[0].context);
    try t.expect(view.frame.slots[0].head_enabled and !view.frame.slots[1].head_enabled);
    try t.expectEqual(@as(u64, 42), view.frame.round);
    for (0..129) |i| {
        try t.expectEqual(@as(u16, @intCast(11 + i)), view.features[i * 2]);
        try t.expectEqual(@as(u16, @intCast(700 + i)), view.features[i * 2 + 1]);
        try t.expectEqual(@as(u32, @intCast(1000 + i)), view.follow[i]);
    }
    try t.expectEqual(@as(u8, 2), w.count);
    try t.expectEqual(@as(u64, 60), w.items[0].head_at);
    try t.expectEqual(@as(usize, 129), w.items[1].offset);
}

test "shared MTP ownership: generations, live leases, abort retry and stale tickets" {
    var f = try Fixture.init();
    const o = try f.create(t.allocator);
    defer drop(o);
    const w = (try o.next()).?;
    const used = f.ledger.used;
    try t.expectError(error.Busy, f.slots.close(.{ .slot = 2, .generation = 1 }));
    try t.expectError(error.Busy, f.slots.open(2));
    try t.expectError(error.Busy, o.destroy());
    try t.expectError(error.Busy, f.ledger.closeDrained());
    try t.expectEqualDeep(used, f.ledger.used);
    try t.expectError(error.StaleTicket, o.completeDrained(w.ticket + 1, true));
    try o.completeDrained(w.ticket, false);
    const retry = (try o.next()).?;
    try t.expectEqualSlices(p.Segment, w.items[0..w.count], retry.items[0..retry.count]);
    try t.expectError(error.StaleTicket, o.view(w.ticket));
    try o.completeDrained(retry.ticket, false);
    try f.slots.close(.{ .slot = 2, .generation = 1 });
    f.facts[0].key = try f.slots.open(2);
    try t.expectEqual(@as(u64, 2), f.facts[0].key.generation);
    try t.expectError(error.StaleSlot, o.next());
    const fresh = try f.create(t.allocator);
    defer drop(fresh);
    const nw = (try fresh.next()).?;
    try t.expectError(error.StaleTicket, fresh.completeDrained(retry.ticket, true));
    try t.expectEqual(@as(usize, 0), fresh.spans[0].done);
    try t.expectEqual(@as(usize, 2), f.ledger.owners);
    try t.expect(nw.ticket > retry.ticket);
}

test "shared MTP ownership: every allocation fault rolls accounting back and permits clean retry" {
    try t.checkAllAllocationFailures(t.allocator, allocationCase, .{});
}
fn allocationCase(a: std.mem.Allocator) !void {
    var f = try Fixture.init();
    const before = f.ledger.used;
    const o = f.create(a) catch |err| {
        try t.expectEqualDeep(before, f.ledger.used);
        try t.expectEqual(@as(usize, 0), f.ledger.owners);
        const retry = try f.create(t.allocator);
        drop(retry);
        try t.expectEqualDeep(before, f.ledger.used);
        return err;
    };
    drop(o);
    try t.expectEqualDeep(before, f.ledger.used);
    try f.ledger.closeDrained();
    try t.expectEqualDeep(m.Memory{}, f.ledger.used);
}

test "shared MTP ownership: aggregate admitted states and simultaneous owners preflight before allocation" {
    var f = try Fixture.init();
    try t.expectEqual(@as(usize, 598), f.ledger.used.device);
    var allocations: t.FailingAllocator = .init(t.allocator, .{});
    const o = try f.create(allocations.allocator());
    try t.expectEqual(@as(usize, 5), allocations.allocations);
    try t.expectEqual(allocations.allocated_bytes, o.memory.host);
    f.ledger.limit.host = f.ledger.used.host;
    var fail: t.FailingAllocator = .init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.Budget, f.create(fail.allocator()));
    try t.expect(!fail.has_induced_failure);
    drop(o);
    try t.expectEqual(@as(usize, 12), f.ledger.used.host);
    try t.expectEqual(allocations.allocated_bytes, allocations.freed_bytes);
    const retry = try f.create(t.allocator);
    drop(retry);
    try t.expectEqual(@as(usize, 0), f.ledger.owners);
    try t.expectError(error.Overflow, m.Ledger.init(.{ .device = std.math.maxInt(usize) }, .{ .weights = std.math.maxInt(usize), .state = 1 }, 2));
    try f.ledger.closeDrained();
    try t.expectError(error.Closed, f.create(fail.allocator()));
}

test "shared MTP ownership: invalid late inputs and overflowing positions are atomic" {
    var f = try Fixture.init();
    var inputs = f.inputs();
    const before = f.ledger.used;
    inputs[1].key.generation += 1;
    try t.expectError(error.StaleSlot, m.Owner.create(t.allocator, &f.ledger, &f.slots, f.frame(), &inputs, 2));
    inputs = f.inputs();
    inputs[1].features = inputs[1].features[0..2];
    try t.expectError(error.Features, m.Owner.create(t.allocator, &f.ledger, &f.slots, f.frame(), &inputs, 2));
    inputs = f.inputs();
    inputs[1].at = std.math.maxInt(u64);
    try t.expectError(error.Overflow, m.Owner.create(t.allocator, &f.ledger, &f.slots, f.frame(), &inputs, 2));
    try t.expectEqualDeep(before, f.ledger.used);
    try t.expectEqual(@as(usize, 0), f.ledger.owners);
    try t.expectError(error.InvalidSlot, f.slots.open(255));
    try f.slots.close(f.facts[0].key);
    f.slots.generations[2] = std.math.maxInt(u64);
    try t.expectError(error.Overflow, f.slots.open(2));
    try t.expect(!f.slots.live[2]);
}

test "shared MTP absorption: two 128-row prompts use eight waves; head-disabled peer still absorbs" {
    var f = try Fixture.init();
    f.rows = .{ 128, 128 };
    const o = try f.create(t.allocator);
    defer drop(o);
    var waves: usize = 0;
    while (try o.next()) |w| {
        try t.expectEqual(@as(u8, 2), w.count);
        try t.expectEqual(@as(u16, 32), w.rows);
        try t.expectEqual(@as(usize, waves * 16), w.items[0].offset);
        try t.expectEqual(@as(usize, 128 + waves * 16), w.items[1].offset);
        try o.completeDrained(w.ticket, true);
        waves += 1;
    }
    try t.expectEqual(@as(usize, 8), waves);
    try t.expectEqual(@as(usize, 128), o.spans[1].done);
}

test "shared MTP absorption: ordered bounded waves across long seams, sparse slots and unequal pending lengths" {
    var selected: [128]r.SelectedLane = undefined;
    var spans: [128]p.Span = undefined;
    for ([_]usize{ 1, 2, 8, 9, 16, 128 }) |lanes| for ([_]usize{ 0, 1, 15, 16, 17, 127, 128, 129, 257, 8193 }) |len| {
        var expected: usize = 0;
        for (selected[0..lanes], spans[0..lanes], 0..) |*s, *v, i| {
            s.* = .{ .key = .{ .slot = @intCast((i * 3) % 128), .generation = 7 }, .context = 20000 };
            v.* = .{ .at = 200 + i, .shift = 100, .offset = expected, .rows = len + i % 3 };
            expected += v.rows;
        }
        var cursor: usize = 0;
        var total: usize = 0;
        while (true) {
            const w = try p.plan(selected[0..lanes], spans[0..lanes], cursor);
            if (w.count == 0) break;
            try t.expect(w.count <= 8 and w.rows <= 128);
            var seen: [128]bool = @splat(false);
            for (w.items[0..w.count]) |s| {
                try t.expect(s.rows > 0 and s.rows <= 16 and !seen[s.key.slot]);
                seen[s.key.slot] = true;
                const v = &spans[s.index];
                try t.expectEqual(v.at + v.done, s.at);
                try t.expectEqual(s.at - 100, s.head_at);
                try t.expectEqual(v.offset + v.done, s.offset);
                v.done += s.rows;
                total += s.rows;
            }
            cursor = w.next_cursor;
        }
        try t.expectEqual(expected, total);
        for (spans[0..lanes]) |s| try t.expectEqual(s.rows, s.done);
    };
    selected[1] = selected[0];
    try t.expectError(error.InvalidPlan, p.plan(selected[0..2], spans[0..2], 0));
}

test "shared MTP ownership: empty pending inputs and late pin or ticket overflow preserve state" {
    var f = try Fixture.init();
    f.rows = .{ 0, 0 };
    const empty = try f.create(t.allocator);
    defer drop(empty);
    try t.expect((try empty.next()) == null);
    try t.expectEqual(@as(u64, 0), f.ledger.serial);
    f.rows = .{ 129, 127 };
    const o = try f.create(t.allocator);
    defer drop(o);
    f.slots.pins[9] = std.math.maxInt(u16);
    try t.expectError(error.Overflow, o.next());
    try t.expectEqual(@as(u16, 0), f.slots.pins[2]);
    try t.expectEqual(@as(u64, 0), f.ledger.serial);
    f.slots.pins[9] = 0;
    f.ledger.serial = std.math.maxInt(u64);
    try t.expectError(error.Overflow, o.next());
    try t.expect(o.flight == null);
    try t.expectEqual(@as(u16, 0), f.slots.pins[9]);
}

//! Bounded model of a single retained snapshot with independently finishing restore borrowers.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const lifetime = @import("prompt_cache_lifetime.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const expect = std.testing.expect;
const equal = std.testing.expectEqual;

// Give the store identical key words for every tenant, including an absent salt and two sharing their low bits.
const key = [_]u32{ 1, 2, 3, 4, 5 };
const salts = [_]?u64{ null, 0, 1 << 63 };
const at = 4;
const charge = 100 + at;
const Event = union(enum) { keep: usize, borrow: usize, forget: usize, reset, cancel, success, failure };
const events = [_]Event{
    .{ .keep = 0 },   .{ .keep = 1 },   .{ .keep = 2 },
    .{ .borrow = 0 }, .{ .borrow = 1 }, .{ .borrow = 2 },
    .{ .forget = 0 }, .{ .forget = 1 }, .{ .forget = 2 },
    .reset,           .cancel,          .success,
    .failure,
};

const Slot = struct {
    visible: bool = false,
    tenant: usize = 0,
    readers: u32 = 0,
    serial: u64 = 0,

    fn hit(m: Slot, tenant: usize) bool {
        return m.visible and m.tenant == tenant;
    }

    fn check(m: Slot, s: *pc.Store, f: *const Fake) !void {
        const occupied: usize = @intFromBool(m.visible or m.readers > 0);
        try equal(occupied, s.entries.items.len);
        try equal(occupied, s.by_position.items.len);
        try equal(occupied, f.live);
        try equal(occupied * charge, s.held);
        try equal(m.serial, s.serials);
        if (occupied > 0) {
            const e = s.entries.items[0];
            try equal(m.serial, e.serial);
            try equal(m.readers, e.borrowers);
            try equal(!m.visible, e.expired);
            try equal(salts[m.tenant], e.salt);
            const saved: *const Fake.State = @ptrCast(@alignCast(e.saved));
            try equal(m.tenant, saved.sum);
        }
        const previous = s.salt;
        defer s.salt = previous;
        for (salts, 0..) |salt, i| {
            s.salt = salt;
            const want: ?*pc.Entry = if (m.hit(i)) s.entries.items[0] else null;
            try equal(want, s.find(&key, &.{}, &.{}));
        }
    }
};

const Coverage = struct { complete: usize = 0, refused: usize = 0, replaced: usize = 0, draining: usize = 0 };

fn replay(trace: []const Event, slot_limit: bool, coverage: *Coverage) !void {
    var bytes: [16384]u8 = undefined;
    var arena = std.heap.FixedBufferAllocator.init(&bytes);
    var f: Fake = .{ .gpa = arena.allocator(), .at = at };
    var s = pc.Store.init(f.gpa, f.snapshots(), .{ .min_prompt = 0 }, if (slot_limit) 2 * charge else charge);
    defer s.deinit();
    if (slot_limit) s.most = 1;
    var m: Slot = .{};
    var held: ?*pc.Entry = null;
    for (trace, 0..) |event, pos| {
        errdefer std.debug.print("slot limit {any}, prefix {any}\n", .{ slot_limit, trace[0 .. pos + 1] });
        switch (event) {
            .keep => |i| {
                s.salt = salts[i];
                f.sum = i;
                const allowed = m.hit(i) or m.readers == 0;
                try equal(allowed, s.keep(&key, at, null, &.{}, &.{}));
                if (!allowed) {
                    coverage.refused += 1;
                } else if (!m.hit(i)) {
                    coverage.replaced += @intFromBool(m.visible);
                    m = .{ .visible = true, .tenant = i, .serial = m.serial + 1 };
                }
            },
            .borrow => |i| {
                s.salt = salts[i];
                const got = lifetime.borrow(&s, &key, key.len, &.{}, &.{});
                try equal(m.hit(i), got != null);
                if (got) |e| {
                    try expect(e == s.entries.items[0]);
                    held = e;
                    m.readers += 1;
                }
            },
            .forget => |i| {
                s.salt = salts[i];
                s.forget(&key, at, &.{});
                if (m.hit(i)) m.visible = false;
            },
            .reset => {
                s.clear();
                m.visible = false;
            },
            .cancel, .success, .failure => {
                if (m.readers == 0) break; // no legal completion from this prefix
                if (event == .success) {
                    f.sum = std.math.maxInt(u64);
                    try s.family.vtable.restore(s.family.ptr, null, held.?.saved);
                    try equal(m.tenant, f.sum);
                }
                if (event == .cancel) s.release(held.?) else s.resumed(held.?, &key, event == .success);
                m.readers -= 1;
                if (event == .failure) m.visible = false;
                if (m.readers == 0) held = null;
            },
        }
        coverage.draining += @intFromBool(!m.visible and m.readers > 1);
        try m.check(&s, &f);
    } else coverage.complete += 1;
    while (m.readers != 0) : (m.readers -= 1) s.release(held.?);
    s.clear();
    m.visible = false;
    try m.check(&s, &f);
}

test "bounded cache: one snapshot survives competing salts, invalidation and restore completion" {
    var trace: [5]Event = undefined;
    trace[0] = .{ .keep = 0 };
    for ([_]bool{ false, true }) |slot_limit| {
        var coverage: Coverage = .{};
        for (0..std.math.pow(usize, events.len, trace.len - 1)) |code| {
            var digits = code;
            for (trace[1..]) |*e| {
                e.* = events[digits % events.len];
                digits /= events.len;
            }
            try replay(&trace, slot_limit, &coverage);
        }
        try equal(@as(usize, 11500), coverage.complete);
        try expect(coverage.refused > 0 and coverage.replaced > 0 and coverage.draining > 0);
    }
}

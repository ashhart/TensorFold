//! Residency sets attached to every submission stay under the GPU's recommended working set (#7159).
const std = @import("std");
const resident = @import("resident.zig");
const runtime = @import("metal.zig");
const R = runtime.ResidencySet;
const GiB = R.GiB;
const t = std.testing;

/// A Metal stand-in that counts what the owner makes, attaches and frees.
const Fake = struct {
    var ram: u64 = 256 * GiB;
    var working: u64 = 0;
    var tags: [8]u8 = @splat(0);
    var made: usize = 0; // sets and scratch buffers made
    var freed: usize = 0;
    var attached: usize = 0;
    var requested: usize = 0;
    var adds: usize = 0;
    fn reset(ram_bytes: u64, working_bytes: u64) void {
        ram = ram_bytes;
        working = working_bytes;
        made = 0;
        freed = 0;
        attached = 0;
        requested = 0;
        adds = 0;
    }
    pub const ResourceOptions = struct {
        pub const shared: usize = 0;
    };
    pub const Buffer = struct {
        id: *const u8,
        len: u64,
        pub fn length(b: @This()) u64 {
            return b.len;
        }
        pub fn deinit(_: @This()) void {
            freed += 1;
        }
    };
    pub const ResidencySet = struct {
        pub fn totalRam() ?u64 {
            return ram;
        }
        pub fn gibs(b: u64) f64 {
            return R.gibs(b);
        }
        pub fn add(_: @This(), _: Buffer) void {
            adds += 1;
        }
        pub fn remove(_: @This(), _: Buffer) void {}
        pub fn commit(_: @This()) void {}
        pub fn requestResidency(_: @This()) void {
            requested += 1;
        }
        pub fn deinit(_: @This()) void {
            freed += 1;
        }
    };
    pub const Queue = struct {
        pub fn addResidencySet(_: @This(), _: ResidencySet) void {
            attached += 1;
        }
        pub fn removeResidencySet(_: @This(), _: ResidencySet) void {
            attached -= 1;
        }
    };
    pub const Device = struct {
        pub fn residencySet(_: @This(), _: usize) !ResidencySet {
            made += 1;
            return .{};
        }
        pub fn buffer(_: @This(), n: usize, _: usize) !Buffer {
            made += 1;
            return .{ .id = &tags[7], .len = n };
        }
        pub fn maxWorkingSet(_: @This()) u64 {
            return working;
        }
    };
};
const Owner = resident.Owner(Fake);

const Counter = struct {
    adds: u32 = 0,
    commits: u32 = 0,
    const Buffer = struct {
        id: *const u8,
        len: u64,
        pub fn length(b: Buffer) u64 {
            return b.len;
        }
    };
};
const Set = struct {
    c: *Counter,
    pub fn add(s: Set, _: Counter.Buffer) void {
        s.c.adds += 1;
    }
    pub fn remove(_: Set, _: Counter.Buffer) void {}
    pub fn commit(s: Set) void {
        s.c.commits += 1;
    }
};
const H = resident.Held(Set, Counter.Buffer);

/// iogpu.wired_limit_mb=222822: the M3 Ultra's GPU working set in #7159.
const wired: u64 = 222822 << 20;

test "residency working set: the reserve and the margin stay under it; unread sets no bound" {
    const cap = wired - R.gpu_reserve;
    try t.expect(R.fitsWorking(0, cap - R.margin, wired));
    try t.expect(!R.fitsWorking(0, cap - R.margin + 1, wired));
    try t.expect(R.fitsWorking(cap - R.margin - GiB, GiB, wired));
    try t.expect(!R.fitsWorking(cap - R.margin - GiB, GiB + 1, wired));
    try t.expect(!R.fitsWorking(cap + 1, 0, wired));
    try t.expect(!R.fitsWorking(0, 0, R.gpu_reserve)); // no room past the reserve: not even the margin
    try t.expect(R.fitsWorking(std.math.maxInt(u64), std.math.maxInt(u64), null));
    try t.expect(!R.fitsWorking(std.math.maxInt(u64) - 16, 32, std.math.maxInt(u64))); // no overflow
}

test "residency working set: a load ceiling raised to it leaves the reserve; later joins past it stay out" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    const ids: [4]u8 = @splat(0);
    const scratch: Counter.Buffer = .{ .id = &ids[1], .len = 64 };
    const limit: u64 = 230_000_000_000; // GLM_LOAD_LIMIT_GB=230, under the working set
    // 169.26 GiB of weights and 30 GiB of slots: inside the ceiling and the working set alike
    const model = [_]Counter.Buffer{.{ .id = &ids[0], .len = 199 * GiB + GiB / 4 }};
    const snapshots: Counter.Buffer = .{ .id = &ids[2], .len = 10 * GiB };
    const small: Counter.Buffer = .{ .id = &ids[3], .len = 6 * GiB };
    for ([_]?u64{ null, wired }) |working| {
        var c: Counter = .{};
        var h = (try H.initWithin(t.allocator, t.io, .one(.{ .c = &c }), &model, scratch, "glm", 256 * GiB, limit, working)).?;
        defer h.deinit();
        try t.expectEqual(working, h.working);
        // 10 GiB of kept prompt states fit the ceiling but leave less than the reserve and margin under it
        try t.expectEqual(working == null, h.join(&.{snapshots}));
        h.leave(snapshots);
        try t.expect(h.join(&.{small})); // 6 GiB keep the reserve and the margin
        try t.expectEqual(model[0].len + 64 + small.len, h.bytes);
        h.flush();
        try t.expectEqual(Counter{ .adds = 3, .commits = 2 }, c);
    }
    // a set past the working set less the reserve is refused whole: nothing added or committed
    var c: Counter = .{};
    const whole = [_]Counter.Buffer{.{ .id = &ids[0], .len = 208 * GiB }};
    try t.expect((try H.initWithin(t.allocator, t.io, .one(.{ .c = &c }), &whole, scratch, "glm", 256 * GiB, limit, wired)) == null);
    try t.expectEqual(Counter{}, c);
    var plain = (try H.initUnder(t.allocator, t.io, .one(.{ .c = &c }), &whole, scratch, "glm", 256 * GiB, limit)).?;
    defer plain.deinit();
    try t.expectEqual(@as(?u64, null), plain.working);
}

test "residency working set: the owner reads the device's, refuses past it with nothing left attached or allocated" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    const ids: [2]u8 = @splat(0);
    const weights = [_]Fake.Buffer{.{ .id = &ids[0], .len = 200 * GiB }};
    // with 256 GiB: 200 GiB passes 70% of RAM, so a ceiling (an asked load limit) lets it in
    const limit: u64 = 230_000_000_000;
    Fake.reset(256 * GiB, 200 * GiB); // a lower wired limit: the parts and the margin pass it less the reserve
    try t.expect(try Owner.holdWithin(t.allocator, t.io, .{}, .{}, &weights, "glm", limit) == null);
    try t.expectEqual(Fake.made, Fake.freed);
    try t.expectEqual(@as(usize, 0), Fake.attached);
    try t.expectEqual(@as(usize, 0), Fake.requested);
    try t.expectEqual(@as(usize, 0), Fake.adds);
    for ([_]u64{ wired, 0 }) |working| { // the M3 Ultra's, and a device that reports none: the other bounds alone
        Fake.reset(256 * GiB, working);
        var owner = (try Owner.holdWithin(t.allocator, t.io, .{}, .{}, &weights, "glm", limit)).?;
        try t.expectEqual(if (working > 0) @as(?u64, working) else null, owner.held.working);
        try t.expect(Fake.attached > 0 and Fake.attached == Fake.requested);
        owner.deinit();
        try t.expectEqual(@as(usize, 0), Fake.attached);
        try t.expectEqual(Fake.made, Fake.freed);
    }
    Fake.reset(256 * GiB, 200 * GiB); // holdUnder keeps its bounds: the working set is opt-in
    var under = (try Owner.holdUnder(t.allocator, t.io, .{}, .{}, &weights, "glm", limit)).?;
    try t.expectEqual(@as(?u64, null), under.held.working);
    under.deinit();
    try t.expectEqual(Fake.made, Fake.freed);
}

//! Path B's shared-round admission and priced windows: unchanged for every proposer that asks for no majority.
const std = @import("std");
const admit = @import("shared_copy.zig").admit;
const Proposer = @import("proposer.zig").Proposer;
const expect = std.testing.expect;

test {
    _ = @import("shared_copy.zig");
}

const Fake = struct {
    const P = struct {
        vtable: struct { require_majority: bool = false } = .{},
        minority_match: u32 = 0,
        matched: i64 = 0,

        pub fn lastMatch(self: @This()) i64 {
            return self.matched;
        }
    };
    stream: struct { proposer: ?P = null } = .{},
    position: u64 = 0,
    kind: enum { none, copy, forced, tree } = .copy,
    recalled: bool = false,
};

/// Main's plainCopies: a shared round at least `plain_at` wide (0 never) drafts no copies.
fn plainCopies(plain_at: usize, plans: []Fake) void {
    if (plain_at == 0 or plans.len < plain_at) return;
    for (plans) |*p| if (p.kind == .copy) {
        p.* = .{ .stream = p.stream, .position = p.position, .kind = .none };
    };
}

fn random(rand: std.Random, plans: []Fake, majority: bool) void {
    for (plans, 0..) |*p, i| {
        const proposer: ?Fake.P = if (rand.boolean()) .{
            .vtable = .{ .require_majority = majority and rand.boolean() },
            .minority_match = rand.uintLessThan(u32, 3),
            .matched = rand.uintLessThan(u8, 4),
        } else null;
        p.* = .{ .position = i, .kind = @fromBackingInt(rand.int(u2)), .recalled = rand.boolean(), .stream = .{ .proposer = proposer } };
    }
}

test "path b: admission without a majority-asking proposer is main's plain-copy rule" {
    var prng = std.Random.DefaultPrng.init(0xb5);
    for (0..4000) |_| {
        var got: [8]Fake = undefined;
        const n = prng.random().uintLessThan(usize, 9);
        random(prng.random(), got[0..n], false);
        var want = got;
        const plain_at = prng.random().uintLessThan(usize, 6);
        admit(plain_at, got[0..n]);
        plainCopies(plain_at, want[0..n]);
        for (got[0..n], want[0..n]) |x, y| try expect(std.meta.eql(x, y));
    }
}

test "path b: admission only ever drops copies, and keeps every plan's stream and position" {
    var prng = std.Random.DefaultPrng.init(0xb6);
    var dropped: usize = 0;
    for (0..4000) |_| {
        var got: [8]Fake = undefined;
        const n = prng.random().uintLessThan(usize, 9);
        random(prng.random(), got[0..n], true);
        const before = got;
        admit(prng.random().uintLessThan(usize, 6), got[0..n]);
        for (got[0..n], before[0..n]) |x, y| {
            try expect(std.meta.eql(x.stream, y.stream) and x.position == y.position);
            if (std.meta.eql(x, y)) continue;
            try expect(y.kind == .copy and x.kind == .none and !x.recalled);
            dropped += 1;
        }
    }
    try expect(dropped > 0);
}

const Calls = struct {
    var last: u8 = 0;

    fn own(_: *anyopaque, _: []const u32, _: i64) anyerror![]const u32 {
        last = 'o';
        return &.{};
    }

    fn shared(_: *anyopaque, _: []const u32, _: i64) anyerror![]const u32 {
        last = 's';
        return &.{};
    }

    fn matched(_: *anyopaque) i64 {
        return 0;
    }
};

test "path b: a priced window takes the shared form only in a shared round, and only when offered" {
    var unused: u8 = 0;
    const with = Proposer{ .ptr = &unused, .vtable = &.{ .propose = Calls.own, .propose_shared = Calls.shared, .last_match = Calls.matched } };
    const without = Proposer{ .ptr = &unused, .vtable = &.{ .propose = Calls.own, .last_match = Calls.matched } };
    const Case = struct { p: Proposer, alone: bool, want: u8 };
    for ([_]Case{
        .{ .p = with, .alone = true, .want = 'o' },
        .{ .p = with, .alone = false, .want = 's' },
        .{ .p = without, .alone = false, .want = 'o' },
        .{ .p = without, .alone = true, .want = 'o' },
    }) |c| {
        Calls.last = 0;
        _ = try c.p.pricedWindow(&.{ 1, 2 }, 4, c.alone);
        try std.testing.expectEqual(c.want, Calls.last);
    }
}

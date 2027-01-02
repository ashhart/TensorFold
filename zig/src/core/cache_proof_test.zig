//! One step of the real cache from each seed state emitted by the optional Lean specification.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const lifetime = @import("prompt_cache_lifetime.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const rows = @import("transitions").rows;
const t = std.testing;

const key = [_]u32{ 1, 2, 3, 4, 5 };
const salts = [_]?u64{ null, 0, 1 << 63 };

fn encode(s: *pc.Store, f: *const Fake) !u8 {
    try t.expectEqual(s.entries.items.len, f.live);
    try t.expectEqual(f.live * 104, s.held);
    if (f.live == 0) return 0;
    try t.expectEqual(1, f.live);
    const e = s.entries.items[0];
    for (salts, 1..) |salt, i| {
        if (e.salt == salt) {
            const state = i + e.borrowers * 4;
            return @intCast(if (e.expired) state + 16 else state);
        }
    }
    return error.UnknownOwner;
}

fn transition(seed: u8, event: usize) !u8 {
    var f: Fake = .{ .gpa = t.allocator, .at = 4 };
    var s = pc.Store.init(f.gpa, f.snapshots(), .{ .min_prompt = 0 }, 208);
    defer s.deinit();
    s.most = 1;
    const count = seed >> 2 & 3;
    var loan: ?*pc.Entry = null;
    if (seed != 0) {
        s.salt = salts[(seed & 3) - 1];
        try t.expect(s.keep(&key, 4, null, &.{}, &.{}));
        for (0..count) |_| {
            loan = lifetime.borrow(&s, &key, key.len, &.{}, &.{}) orelse return error.MissingSeed;
        }
        if (seed & 16 != 0) s.clear();
    }
    try t.expectEqual(seed, try encode(&s, &f));
    s.salt = salts[event % 3];
    const hit = seed != 0 and seed & 16 == 0 and (seed & 3) == event % 3 + 1;
    switch (event) {
        0...2 => try t.expectEqual(count == 0 or hit, s.keep(&key, 4, null, &.{}, &.{})),
        3...5 => {
            const got = lifetime.borrow(&s, &key, key.len, &.{}, &.{});
            const expected: ?*pc.Entry = if (hit) s.entries.items[0] else null;
            try t.expectEqual(expected, got);
        },
        6...8 => s.forget(&key, 4, &.{}),
        9 => s.clear(),
        10 => if (loan) |e| s.release(e),
        11 => if (loan) |e| s.resumed(e, &key, false),
        else => unreachable,
    }
    const result = try encode(&s, &f);
    if (f.live > 0) {
        const e = s.entries.items[0];
        const outstanding = e.borrowers;
        for (0..outstanding) |_| s.release(e);
    }
    return result;
}

test "Lean cache transitions: one retained prefix" {
    try t.expectEqual(16, rows.len);
    for (rows) |row| {
        for (row[1..], 0..) |expected, event| {
            errdefer std.debug.print("seed {d}, event {d}\n", .{ row[0], event });
            try t.expectEqual(expected, try transition(row[0], event));
        }
    }
}

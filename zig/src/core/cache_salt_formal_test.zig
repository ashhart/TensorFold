//! Invariant and negative-control tests aligning cache_salt_key, cache_room and cache_credits to formal/rattle.
const std = @import("std");
const salt_key = @import("cache_salt_key.zig");
const cache_room = @import("cache_room.zig");
const cache_credits = @import("cache_credits.zig");
const prompt_cache = @import("prompt_cache.zig");
const t = std.testing;

const FakeHost = struct {
    cache: ?prompt_cache.Store = null,
    cache_cap: u64 = 0,
};

const RoomFixture = struct {
    live: usize = 0,

    fn bytes(_: *anyopaque, at: u32) u64 {
        return 100 + at;
    }

    fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) !prompt_cache.Saved {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        const held = try t.allocator.create(u32);
        held.* = at;
        self.live += 1;
        return held;
    }

    fn restore(_: *anyopaque, _: ?*anyopaque, _: prompt_cache.Saved) !void {}

    fn drop(ptr: *anyopaque, saved: prompt_cache.Saved) void {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        t.allocator.destroy(@as(*u32, @ptrCast(@alignCast(saved))));
        self.live -= 1;
    }

    fn snapshots(self: *@This()) prompt_cache.Snapshots {
        return .{ .ptr = self, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
};

test "cache_salt formal: empty key, length preservation, bit-31 marker, high-bit refusal, and tail identity" {
    const empty = try salt_key.salted(t.allocator, &.{}, 0x5a17);
    defer t.allocator.free(empty);
    try t.expectEqual(@as(usize, 0), empty.len);

    for ([_]u32{ 0x8000_0000, 0x8000_0001, 0xc000_0000, 0xffff_ffff }) |hi0| {
        const bad = [_]u32{ hi0, 1, 2, 3, 4 };
        try t.expectError(error.UnsupportedCacheSaltPrefix, salt_key.salted(t.allocator, &bad, 0x1234));
    }

    const edge_tokens = [_]u32{ 0, 1, 2, 0x3fff_ffff, 0x7fff_fffe, 0x7fff_ffff };
    for ([_]u64{ 0, 1, 0x5a17, 0xffff_ffff_ffff_ffff }) |salt| {
        var seen = std.AutoHashMap(u32, void).init(t.allocator);
        defer seen.deinit();
        for (edge_tokens) |w0| {
            const input = [_]u32{ w0, 0x8000_0000 | w0, w0 ^ 0x5555_5555, 0xffff_ffff - w0, 0xdead_beef, 0x8000_0042 };
            const out = try salt_key.salted(t.allocator, &input, salt);
            defer t.allocator.free(out);
            try t.expectEqual(input.len, out.len);
            try t.expect(out[0] & 0x8000_0000 != 0);
            try t.expect(!(try seen.getOrPut(out[0])).found_existing);
            try t.expectEqual(input[4], out[4]);
            try t.expectEqual(input[5], out[5]);
        }
    }
}

test "cache_salt formal: words 1..3 stay bijective across both bit-31 halves under a fixed salt" {
    const salt: u64 = 0x9e37_79b9_7f4a_7c15;
    for (1..salt_key.words) |pos| {
        var seen = std.AutoHashMap(u32, void).init(t.allocator);
        defer seen.deinit();
        for ([_]u32{ 0, 1, 7, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, 0x8000_0007, 0xffff_ffff }) |w| {
            var base = [_]u32{ 11, 22, 33, 44 };
            base[pos] = w;
            const out = try salt_key.salted(t.allocator, &base, salt);
            defer t.allocator.free(out);
            try t.expect(!(try seen.getOrPut(out[pos])).found_existing);
        }
    }
}

test "cache_salt formal: planted negative control proves unrejected high-bit word 0 collides" {
    const w: u32 = 42;
    const m: u32 = 0x1234_5678;
    const broken0 = 0x8000_0000 | ((w ^ m) & 0x7fff_ffff);
    const broken_hi = 0x8000_0000 | (((w | 0x8000_0000) ^ m) & 0x7fff_ffff);
    try t.expectEqual(broken0, broken_hi);
    try t.expectError(error.UnsupportedCacheSaltPrefix, salt_key.salted(t.allocator, &.{w | 0x8000_0000}, 0x5a17));
}

test "cache_room formal: budget cap clamp and restored-entry immunity hold even below restored size" {
    var f: RoomFixture = .{};
    var h: FakeHost = .{ .cache_cap = 500 };
    h.cache = prompt_cache.Store.init(t.allocator, f.snapshots(), .{ .min_prompt = 0 }, 500);
    defer h.cache.?.deinit();
    const store = &h.cache.?;
    try t.expect(store.keep(&.{ 1, 2, 3, 4, 9 }, 4, null, &.{}, &.{}));
    try t.expect(store.keep(&.{ 5, 6, 7, 8, 9, 10, 11 }, 6, null, &.{}, &.{}));
    const restoring = store.entries.items[0].saved;
    const fitCache = cache_room.fit(FakeHost);

    for ([_]u64{ 0, 50, 104, 210, 500, 9999 }) |req| {
        fitCache(&h, req, restoring, &.{ 1, 2, 3, 4, 9 });
        try t.expect(store.budget <= h.cache_cap);
        try t.expect(store.budget <= req);
        try t.expectEqual(@as(usize, 1), store.entries.items.len);
        try t.expect(store.entries.items[0].saved == restoring);
    }

    fitCache(&h, 0, null, &.{});
    try t.expectEqual(@as(u64, 0), store.held);
    try t.expectEqual(@as(usize, 0), f.live);
}

test "cache_credits formal: Layout.count satisfies [1, units] bounds and byte coverage" {
    for ([_]u64{ 1, 64, 1 << 20 }) |unit| {
        for ([_]usize{ 1, 2, 8, 64 }) |units| {
            const layout: cache_credits.Layout = .{ .unit = unit, .units = units, .minimum = 1 };
            const cap = unit * units;
            const samples = [_]u64{ 0, 1, unit -| 1, unit, unit +| 1, cap -| 1, cap, cap +| 1, std.math.maxInt(u64) };
            for (samples) |bytes| {
                const c = layout.count(bytes);
                try t.expect(c >= 1 and c <= units);
                if (bytes <= cap) try t.expect(bytes <= @as(u64, c) * unit);
            }
        }
    }
}

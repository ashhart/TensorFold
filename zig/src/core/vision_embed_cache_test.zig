//! Vision embedding cache: key framing, bit-exact zero-copy hits, budgeted LRU eviction, pins, OOM and a model check.
const std = @import("std");
const v = @import("vision_embed_cache.zig");
const t = std.testing;
const Sha256 = std.crypto.hash.sha2.Sha256;

fn digest(byte: u8) v.Digest {
    return @splat(byte);
}

fn source(image: []const u8) v.Source {
    return .{ .image = image, .model = digest(0x11), .preprocessor = digest(0x22), .width = 448, .height = 336 };
}

const shape4: v.Shape = .{ .rows = 4, .cols = 4, .element = .f32 };

fn payload(seed: u8) [64]u8 {
    var out: [64]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = seed +% @as(u8, @intCast(i)) *% 37;
    return out;
}

test "vision embed cache: the key is SHA-256 of the documented framing and every field moves it" {
    const img = "raw image bytes \x00\xff";
    const s = source(img);
    var h = Sha256.init(.{});
    h.update("tensorfold.vision-embedding.v1\x00");
    h.update(&[_]u8{ @intCast(img.len), 0, 0, 0, 0, 0, 0, 0 });
    h.update(img);
    h.update(&digest(0x11));
    h.update(&digest(0x22));
    h.update(&[_]u8{ 0xc0, 0x01, 0, 0, 0x50, 0x01, 0, 0 });
    try t.expectEqualSlices(u8, &h.finalResult(), &v.Key.of(s).digest);
    try t.expectEqual(v.Key.of(s), v.Key.of(source(img)));
    var seen: std.ArrayList(v.Digest) = .empty;
    defer seen.deinit(t.allocator);
    try seen.append(t.allocator, v.Key.of(s).digest);
    var flipped: [img.len]u8 = img.*;
    for (0..img.len) |i| {
        flipped[i] ^= 1;
        try seen.append(t.allocator, v.Key.of(source(&flipped)).digest);
        flipped[i] ^= 1;
    }
    try seen.append(t.allocator, v.Key.of(source(img[0 .. img.len - 1])).digest);
    try seen.append(t.allocator, v.Key.of(source(img ++ "\x00")).digest);
    try seen.append(t.allocator, v.Key.of(source("")).digest);
    var m = s;
    m.model[31] ^= 0x80;
    try seen.append(t.allocator, v.Key.of(m).digest);
    m = s;
    m.preprocessor[0] ^= 1;
    try seen.append(t.allocator, v.Key.of(m).digest);
    m = s;
    m.model = s.preprocessor;
    m.preprocessor = s.model;
    try seen.append(t.allocator, v.Key.of(m).digest);
    m = s;
    m.width = s.height;
    m.height = s.width;
    try seen.append(t.allocator, v.Key.of(m).digest);
    m = s;
    m.width += 1;
    try seen.append(t.allocator, v.Key.of(m).digest);
    for (seen.items, 0..) |a, i| for (seen.items[i + 1 ..]) |b| try t.expect(!std.mem.eql(u8, &a, &b));
}

test "vision embed cache: off by default, refusing without allocating" {
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var c = v.Cache.init(failing.allocator(), .{});
    defer c.deinit();
    try t.expect(!c.enabled());
    const p = payload(1);
    try t.expectEqual(v.Outcome.disabled, try c.put(source("a"), shape4, &p));
    try t.expectEqual(@as(?v.Hit, null), c.find(source("a")));
    try t.expectEqual(@as(?v.Hit, null), c.pin(source("a")));
    try t.expect(!c.remove(source("a")));
    try t.expectEqual(@as(usize, 0), c.used);
    try t.expectEqual(@as(usize, 0), failing.allocations);
}

test "vision embed cache: hits return the stored bytes bit for bit, zero-copy and aligned" {
    var c = v.Cache.init(t.allocator, .{ .budget_bytes = 1 << 20 });
    defer c.deinit();
    const bits = [_]u32{ 0x7fc00001, 0xffbfffff, 0x80000000, 0x00000000, 0x00000001, 0x807fffff, 0x7f800000, 0xff800000, 0x3f800000, 0xbf800001, 0x7f7fffff, 0x00800000, 0x7fa00000, 0xdeadbeef, 0x01234567, 0x89abcdef };
    var rows: [16]u32 = bits;
    const s = source("png");
    try t.expectEqual(v.Outcome.stored, try c.put(s, shape4, std.mem.sliceAsBytes(&rows)));
    rows[0] = 0;
    const first = c.find(s).?;
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&bits), first.bytes);
    try t.expectEqual(shape4, first.shape);
    try t.expectEqual(@as(usize, 0), @intFromPtr(first.bytes.ptr) % 64);
    const again = c.find(s).?;
    try t.expectEqual(first.bytes.ptr, again.bytes.ptr);
    const floats: []const f32 = @ptrCast(@alignCast(again.bytes));
    for (floats, bits) |f, b| try t.expectEqual(b, @as(u32, @bitCast(f)));
    try t.expectEqual(@as(u64, 2), c.stats.hits);
    try t.expectEqual(@as(?v.Hit, null), c.find(source("jpg")));
    var other = s;
    other.height -= 14;
    try t.expectEqual(@as(?v.Hit, null), c.find(other));
    try t.expectEqual(@as(u64, 2), c.stats.misses);
    try t.expect(v.entry_overhead >= 64);
    try t.expectEqual(64 + v.entry_overhead, c.used);
}

test "vision embed cache: the budget evicts least recently used first, and a hit refreshes" {
    var c = v.Cache.init(t.allocator, .{ .budget_bytes = 3 * v.charge(64) });
    defer c.deinit();
    const p = payload(7);
    for ([_][]const u8{ "a", "b", "c" }) |name| try t.expectEqual(v.Outcome.stored, try c.put(source(name), shape4, &p));
    try t.expectEqual(c.budget, c.used);
    _ = c.find(source("a")).?;
    try t.expectEqual(v.Outcome.stored, try c.put(source("d"), shape4, &p));
    try t.expectEqual(@as(?v.Hit, null), c.find(source("b")));
    var buf: [8]v.Digest = undefined;
    const want = [_]v.Digest{ v.Key.of(source("d")).digest, v.Key.of(source("a")).digest, v.Key.of(source("c")).digest };
    try t.expectEqualSlices(v.Digest, &want, c.order(&buf));
    const big: v.Shape = .{ .rows = 8, .cols = 4, .element = .f32 };
    var wide: [128]u8 = @splat(3);
    try t.expectEqual(v.Outcome.stored, try c.put(source("e"), big, &wide));
    try t.expectEqual(@as(usize, 2), c.count());
    try t.expectEqual(@as(?v.Hit, null), c.find(source("c")));
    try t.expectEqual(@as(?v.Hit, null), c.find(source("a")));
    try t.expect(c.used <= c.budget);
    try t.expectEqual(@as(u64, 3), c.stats.evicted);
    const huge: [4096]u8 = @splat(0);
    try t.expect(v.charge(huge.len) > c.budget);
    try t.expectEqual(v.Outcome.too_large, try c.put(source("f"), .{ .rows = 1, .cols = 2048, .element = .bf16 }, &huge));
    try t.expectEqual(@as(usize, 2), c.count());
}

test "vision embed cache: pins block eviction, and a full pinned budget refuses without evicting" {
    var c = v.Cache.init(t.allocator, .{ .budget_bytes = 2 * v.charge(64) });
    defer c.deinit();
    const p = payload(9);
    _ = try c.put(source("a"), shape4, &p);
    _ = try c.put(source("b"), shape4, &p);
    const held = c.pin(source("a")).?;
    try t.expectEqual(v.Outcome.stored, try c.put(source("c"), shape4, &p));
    try t.expectEqual(@as(?v.Hit, null), c.find(source("b")));
    const held_c = c.pin(source("c")).?;
    try t.expectEqual(v.Outcome.no_room, try c.put(source("d"), shape4, &p));
    try t.expectEqual(@as(usize, 2), c.count());
    try t.expect(!c.remove(source("a")));
    c.clear();
    try t.expectEqual(@as(usize, 2), c.count());
    try t.expectEqualSlices(u8, &p, held.bytes);
    c.unpin(held.key);
    try t.expectEqual(v.Outcome.stored, try c.put(source("d"), shape4, &p));
    try t.expectEqual(@as(?v.Hit, null), c.find(source("a")));
    c.unpin(held_c.key);
    try t.expect(c.remove(source("c")));
    c.clear();
    try t.expectEqual(@as(usize, 0), c.count());
    try t.expectEqual(@as(usize, 0), c.used);
}

test "vision embed cache: a repeat put must match, and a forged digest is refused" {
    var c = v.Cache.init(t.allocator, .{ .budget_bytes = 1 << 16 });
    defer c.deinit();
    const p = payload(5);
    const s = source("x");
    try t.expectEqual(v.Outcome.stored, try c.put(s, shape4, &p));
    _ = try c.put(source("y"), shape4, &p);
    try t.expectEqual(v.Outcome.present, try c.put(s, shape4, &p));
    var buf: [2]v.Digest = undefined;
    try t.expectEqualSlices(u8, &v.Key.of(s).digest, &c.order(&buf)[0]);
    var q = p;
    q[63] ^= 1;
    try t.expectError(error.KeyConflict, c.put(s, shape4, &q));
    try t.expectError(error.KeyConflict, c.put(s, .{ .rows = 2, .cols = 8, .element = .f32 }, &p));
    try t.expectError(error.ShapeMismatch, c.put(source("z"), shape4, p[0..60]));
    try t.expectError(error.EmptyEmbedding, c.put(source("z"), .{ .rows = 0, .cols = 4, .element = .f32 }, &.{}));
    var moved = s;
    moved.width += 14;
    var forged = v.Key.of(moved);
    forged.digest = v.Key.of(s).digest;
    try t.expectError(error.DigestCollision, c.putKeyed(forged, shape4, &p));
    try t.expectEqualSlices(u8, &p, c.find(s).?.bytes);
    try t.expectEqual(@as(usize, 2), c.count());
}

fn fillAndEvict(a: std.mem.Allocator) !void {
    var c = v.Cache.init(a, .{ .budget_bytes = 2 * v.charge(64) });
    defer c.deinit();
    const p = payload(3);
    for ([_][]const u8{ "a", "b", "c", "d" }) |name| _ = try c.put(source(name), shape4, &p);
    try t.expectEqual(@as(usize, 2), c.count());
}

test "vision embed cache: every allocation failure leaves the cache whole and leaks nothing" {
    try t.checkAllAllocationFailures(t.allocator, fillAndEvict, .{});
    const p = payload(4);
    var fail: usize = 0;
    while (true) : (fail += 1) {
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = std.math.maxInt(usize) });
        var c = v.Cache.init(failing.allocator(), .{ .budget_bytes = 2 * v.charge(64) });
        defer c.deinit();
        _ = try c.put(source("a"), shape4, &p);
        _ = try c.put(source("b"), shape4, &p);
        failing.fail_index = failing.alloc_index + fail;
        const r = c.put(source("c"), shape4, &p);
        if (r) |outcome| {
            try t.expectEqual(v.Outcome.stored, outcome);
            try t.expectEqual(@as(?v.Hit, null), c.find(source("a")));
            break;
        } else |err| try t.expectEqual(error.OutOfMemory, err);
        try t.expectEqual(@as(usize, 2), c.count());
        try t.expectEqual(2 * v.charge(64), c.used);
        try t.expectEqualSlices(u8, &p, c.find(source("a")).?.bytes);
        try t.expectEqualSlices(u8, &p, c.find(source("b")).?.bytes);
        try t.expectEqual(@as(?v.Hit, null), c.find(source("c")));
    }
    try t.expect(fail >= 2);
}

const Model = struct {
    const Item = struct { name: u8, len: usize, pins: u32 };
    items: std.ArrayList(Item) = .empty, // oldest first
    used: usize = 0,
    budget: usize,

    fn at(m: *Model, name: u8) ?usize {
        for (m.items.items, 0..) |it, i| if (it.name == name) return i;
        return null;
    }
    fn touch(m: *Model, i: usize) void {
        const it = m.items.orderedRemove(i);
        m.items.appendAssumeCapacity(it);
    }
    fn put(m: *Model, a: std.mem.Allocator, name: u8, len: usize) !v.Outcome {
        if (m.at(name)) |i| {
            m.touch(i);
            return .present;
        }
        const need = v.charge(len);
        if (need > m.budget) return .too_large;
        var free: usize = 0;
        for (m.items.items) |it| if (it.pins == 0) {
            free += v.charge(it.len);
        };
        if (m.used + need > m.budget + free) return .no_room;
        var i: usize = 0;
        while (m.used + need > m.budget) {
            if (m.items.items[i].pins == 0) {
                m.used -= v.charge(m.items.orderedRemove(i).len);
            } else i += 1;
        }
        try m.items.append(a, .{ .name = name, .len = len, .pins = 0 });
        m.used += need;
        return .stored;
    }
};

test "vision embed cache: a seeded run of puts, finds, pins and removes matches a reference LRU" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x5eed_6a11);
    const r = prng.random();
    const budget = 5 * v.charge(256);
    var c = v.Cache.init(a, .{ .budget_bytes = budget });
    defer c.deinit();
    var m: Model = .{ .budget = budget };
    defer m.items.deinit(a);
    try m.items.ensureTotalCapacity(a, 64);
    var data: [1024]u8 = undefined;
    r.bytes(&data);
    for (0..4000) |_| {
        const name = r.uintLessThan(u8, 24);
        const img = [_]u8{name};
        const len = 64 * (1 + @as(usize, name % 12));
        const shape: v.Shape = .{ .rows = @intCast(len / 64), .cols = 32, .element = .bf16 };
        switch (r.uintLessThan(u8, 10)) {
            0...4 => try t.expectEqual(try m.put(a, name, len), try c.put(source(&img), shape, data[name..][0..len])),
            5...7 => {
                const got = c.find(source(&img));
                const i = m.at(name);
                try t.expectEqual(i != null, got != null);
                if (i) |j| {
                    m.touch(j);
                    try t.expectEqualSlices(u8, data[name..][0..len], got.?.bytes);
                }
            },
            8 => if (m.at(name)) |i| {
                if (m.items.items[i].pins == 0 and r.boolean()) {
                    _ = c.pin(source(&img)).?;
                    m.items.items[i].pins += 1;
                    m.touch(i);
                } else if (m.items.items[i].pins > 0) {
                    c.unpin(v.Key.of(source(&img)).digest);
                    m.items.items[i].pins -= 1;
                }
            },
            else => {
                const i = m.at(name);
                const dropped = i != null and m.items.items[i.?].pins == 0;
                try t.expectEqual(dropped, c.remove(source(&img)));
                if (dropped) m.used -= v.charge(m.items.orderedRemove(i.?).len);
            },
        }
        try t.expectEqual(m.used, c.used);
        try t.expect(c.used <= budget);
        try t.expectEqual(m.items.items.len, c.count());
        var buf: [64]v.Digest = undefined;
        const order = c.order(&buf);
        for (order, 0..) |d, k| {
            const name_k = m.items.items[m.items.items.len - 1 - k].name;
            try t.expectEqualSlices(u8, &v.Key.of(source(&[_]u8{name_k})).digest, &d);
        }
    }
}

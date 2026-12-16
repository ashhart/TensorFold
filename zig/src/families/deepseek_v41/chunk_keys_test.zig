//! A prefill row's cached keys under chunk splits: the store, the ring choice, a split fuzzer and planted faults.
const std = @import("std");
const testing = std.testing;
const ck = @import("chunk_keys.zig");
const codec = @import("handoff/codec.zig");

const W = ck.window;

fn nearestCode(a: f64) u8 {
    var best: u8 = 0;
    var gap = std.math.inf(f64);
    var c: u8 = 0;
    while (c < 0x7F) : (c += 1) {
        const d = @abs(@as(f64, codec.e4m3(c)) - a);
        if (d < gap or (d == gap and c % 2 == 0)) {
            best = c;
            gap = d;
        }
    }
    return best;
}

test "DeepSeek chunk keys: e4m3 codes are the nearest, ties to even, saturate at 448 and are never NaN" {
    var prng: std.Random.DefaultPrng = .init(41);
    const rand = prng.random();
    var c: u8 = 0;
    while (c < 0x7E) : (c += 1) {
        const lo: f64 = codec.e4m3(c);
        const hi: f64 = codec.e4m3(c + 1);
        for ([_]f64{ lo, (lo + hi) / 2, hi, lo + (hi - lo) / 3 }) |a| {
            try testing.expectEqual(nearestCode(a), ck.e4m3Code(a));
            try testing.expectEqual(nearestCode(a) | 0x80, ck.e4m3Code(-a));
        }
    }
    for (0..20000) |_| {
        const a = rand.float(f64) * 470;
        try testing.expectEqual(nearestCode(a), ck.e4m3Code(a));
    }
    for ([_]f64{ 448, 463.9, 464, 480, 1e30 }) |a| try testing.expectEqual(@as(u8, 0x7E), ck.e4m3Code(a));
    try testing.expectEqual(@as(u8, 0x80), ck.e4m3Code(-0.0));
}

fn randomKey(rand: std.Random, out: *[ck.D]u16) void {
    const zero_tile = rand.uintLessThan(u8, 4) == 0;
    for (out, 0..) |*h, d| {
        const x: f32 = (rand.float(f32) - 0.5) * std.math.pow(f32, 2, @floatFromInt(rand.intRangeAtMost(i32, -20, 20)));
        h.* = codec.f32ToBf16(if (zero_tile and d / 64 == 3) 0 else x);
    }
}

test "DeepSeek chunk keys: a stored key decodes through the CUDA row reader, the same bytes each time" {
    var prng: std.Random.DefaultPrng = .init(4101);
    const rand = prng.random();
    var moved: usize = 0;
    for (0..300) |_| {
        var key: [ck.D]u16 = undefined;
        randomKey(rand, &key);
        const a = ck.store(&key);
        const b = ck.store(&key);
        try testing.expect(a.eql(&b));
        try testing.expectEqual(@as(u8, 0), a.s[7]);
        var out: [ck.D]u16 = undefined;
        try codec.decodeComp(&a.v, &a.s, &out);
        try testing.expectEqualSlices(u16, key[448..], out[448..]);
        if (!std.mem.eql(u16, key[0..448], out[0..448])) moved += 1;
    }
    // The records are not the bf16 they came from, so where a row reads its keys from decides its bytes.
    try testing.expect(moved > 250);
}

test "DeepSeek chunk keys: the ring the engine picks keeps every window of any segment up to prefill_rows" {
    const seg = @embedFile("block_prefill.zig");
    const emit = @embedFile("block_prefill_emit.zig");
    try testing.expect(std.mem.indexOf(u8, seg, "s.staged = e.n + W - 1 > 2 * W;") != null);
    try testing.expect(std.mem.indexOf(u8, seg, "s.ring = if (s.staged) stageRows(e) else 2 * W;") != null);
    try testing.expect(std.mem.indexOf(u8, seg, "std.math.ceilPowerOfTwo(u64, @intCast(e.o.prefill_rows + W - 1))") != null);
    try testing.expect(std.mem.indexOf(u8, emit, "const staged = n + W - 1 > 2 * W;") != null);
    try testing.expect(std.mem.indexOf(u8, emit, "std.math.ceilPowerOfTwo(u64, @intCast(o.prefill_rows + W - 1))") != null);
    try testing.expect(std.mem.indexOf(u8, emit, "if (n < 1 or n > o.prefill_rows") != null);
    try testing.expect(std.mem.indexOf(u8, @embedFile("prefill_contract_ref.zig"), "pub const window = 128;") != null);
    try testing.expect(std.mem.indexOf(u8, @embedFile("block.zig"), "prefill_rows: i64 = 2048,") != null);
    for ([_]usize{ 1, 16, 128, 129, 130, 256, 2048, 4096 }) |most| {
        for (1..most + 1) |n| {
            const r = ck.ringOf(n, W, most);
            try testing.expect(ck.holds(n, W, r.rows));
            try testing.expectEqual(n > W + 1, r.staged);
        }
    }
    // The slot's ring alone would lose the oldest window rows of a 130-row segment before its last row reads them.
    try testing.expect(ck.holds(W + 1, W, 2 * W));
    try testing.expect(!ck.holds(W + 2, W, 2 * W));
}

const Prompt = struct {
    keys: [][ck.D]u16,
    lo: []i32,
    lists: [][]const i32,
    pool: []ck.Record,
    arena: std.heap.ArenaAllocator,

    fn init(seed: u64, n: usize) !Prompt {
        var p: Prompt = .{ .keys = undefined, .lo = undefined, .lists = undefined, .pool = undefined, .arena = .init(testing.allocator) };
        errdefer p.arena.deinit();
        const a = p.arena.allocator();
        var prng: std.Random.DefaultPrng = .init(seed);
        const rand = prng.random();
        p.keys = try a.alloc([ck.D]u16, n);
        for (p.keys) |*k| randomKey(rand, k);
        p.pool = try a.alloc(ck.Record, 32);
        for (p.pool) |*r| {
            var k: [ck.D]u16 = undefined;
            randomKey(rand, &k);
            r.* = ck.store(&k);
        }
        p.lo = try a.alloc(i32, n);
        p.lists = try a.alloc([]const i32, n);
        const backs = [_]i32{ 400, 127, 126, 64, 33, 1, 0 };
        for (p.lo, p.lists, 0..) |*l, *list, r| {
            l.* = @max(0, @as(i32, @intCast(r)) - backs[rand.uintLessThan(usize, backs.len)]);
            const entries = try a.alloc(i32, rand.uintAtMost(usize, 6));
            for (entries) |*t| t.* = if (rand.uintLessThan(u8, 5) == 0) -1 else @intCast(rand.uintLessThan(usize, p.pool.len));
            list.* = entries;
        }
        return p;
    }

    fn case(p: *const Prompt, prefill_rows: usize) ck.Case {
        return .{ .keys = p.keys, .lo = p.lo, .lists = p.lists, .pool = p.pool, .prefill_rows = prefill_rows };
    }
};

const Digests = struct {
    rows: []u64,

    fn visit(d: *Digests, r: usize, keys: []const ck.Key) anyerror!void {
        d.rows[r] = ck.digest(keys);
    }
};

fn digests(c: ck.Case, fault: ck.Fault, split: []const usize, out: []u64) !void {
    var sim = try ck.Sim.init(testing.allocator, c, fault);
    defer sim.deinit();
    var d: Digests = .{ .rows = out };
    try sim.run(split, &d, Digests.visit);
}

/// Splits of `n` rows: one at a time, the longest segments, segments just past the staging threshold, a random one.
fn splits(a: std.mem.Allocator, rand: std.Random, n: usize, most: usize) ![4][]usize {
    var out: [4][]usize = undefined;
    for (&out, [_]usize{ 1, most, @min(most, W + 2), 0 }) |*s, size| {
        var list: std.ArrayList(usize) = .empty;
        var left = n;
        while (left > 0) {
            const take = @min(left, if (size == 0) rand.intRangeAtMost(usize, 1, most) else size);
            try list.append(a, take);
            left -= take;
        }
        s.* = try list.toOwnedSlice(a);
    }
    return out;
}

test "DeepSeek chunk keys: fuzz, every split gives every row the same key bytes in the same order" {
    var prng: std.Random.DefaultPrng = .init(0xD541);
    const rand = prng.random();
    var staged: usize = 0;
    for (0..20) |seed| {
        const n = rand.intRangeAtMost(usize, 1, 520);
        const sizes = [_]usize{ 130, 200, 256 };
        const most = sizes[seed % 3];
        var p = try Prompt.init(seed, n);
        defer p.arena.deinit();
        const a = p.arena.allocator();
        const want = try a.alloc(u64, n);
        const got = try a.alloc(u64, n);
        const all = try splits(a, rand, n, most);
        try digests(p.case(most), .none, all[0], want);
        for (all[1..]) |split| {
            for (split) |size| staged += @intFromBool(ck.ringOf(size, W, most).staged);
            try digests(p.case(most), .none, split, got);
            try testing.expectEqualSlices(u64, want, got);
        }
    }
    try testing.expect(staged > 20);
}

const Outputs = struct {
    q: []const [ck.D]u16,
    rows: [][8]f32,

    fn visit(o: *Outputs, r: usize, keys: []const ck.Key) anyerror!void {
        try ck.attend(&o.q[r], keys, &o.rows[r]);
    }
};

test "DeepSeek chunk keys: fp32 attention rows are bitwise equal across splits, and the fresh fault moves them" {
    var prng: std.Random.DefaultPrng = .init(7305);
    const rand = prng.random();
    for (0..2) |seed| {
        const n: usize = 200;
        var p = try Prompt.init(100 + seed, n);
        defer p.arena.deinit();
        const a = p.arena.allocator();
        const q = try a.alloc([ck.D]u16, n);
        for (q) |*k| randomKey(rand, k);
        var want: Outputs = .{ .q = q, .rows = try a.alloc([8]f32, n) };
        var got: Outputs = .{ .q = q, .rows = try a.alloc([8]f32, n) };
        const all = try splits(a, rand, n, 256);
        var sim = try ck.Sim.init(testing.allocator, p.case(256), .none);
        defer sim.deinit();
        try sim.run(all[0], &want, Outputs.visit);
        for (all[1..]) |split| {
            try sim.run(split, &got, Outputs.visit);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want.rows), std.mem.sliceAsBytes(got.rows));
        }
        var fresh = try ck.Sim.init(testing.allocator, p.case(256), .fresh_same_chunk);
        defer fresh.deinit();
        try fresh.run(all[1], &got, Outputs.visit);
        try testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(want.rows), std.mem.sliceAsBytes(got.rows)));
    }
}

test "DeepSeek chunk keys: each planted fault changes some row's keys under some split" {
    var prng: std.Random.DefaultPrng = .init(8067);
    const rand = prng.random();
    const n: usize = 480;
    var p = try Prompt.init(9, n);
    defer p.arena.deinit();
    const a = p.arena.allocator();
    const want = try a.alloc(u64, n);
    const got = try a.alloc(u64, n);
    const all = try splits(a, rand, n, 256);
    try digests(p.case(256), .none, all[0], want);
    for ([_]ck.Fault{ .fresh_same_chunk, .chunk_slot, .chunk_window, .slot_ring_only }) |fault| {
        var caught = false;
        for (all[1..]) |split| {
            try digests(p.case(256), fault, split, got);
            caught = caught or !std.mem.eql(u64, want, got);
        }
        try testing.expect(caught);
    }
}

const SameChunk = struct {
    c: ck.Case,
    checked: usize = 0,

    fn visit(s: *SameChunk, r: usize, keys: []const ck.Key) anyerror!void {
        const first: usize = @intCast(@max(@max(s.c.lo[r], @as(i32, @intCast(r)) - @as(i32, W - 1)), 0));
        const span = r - first + 1;
        for (keys[keys.len - span ..], first..) |k, q| {
            const want = ck.store(&s.c.keys[q]);
            try testing.expect(k == .record and k.record.eql(&want));
            s.checked += 1;
        }
    }
};

test "DeepSeek chunk keys: a row's window keys, from its own segment or earlier ones, are their positions' records" {
    var prng: std.Random.DefaultPrng = .init(4);
    const rand = prng.random();
    var p = try Prompt.init(77, 400);
    defer p.arena.deinit();
    const all = try splits(p.arena.allocator(), rand, 400, 200);
    for (all) |split| {
        var sim = try ck.Sim.init(testing.allocator, p.case(200), .none);
        defer sim.deinit();
        var s: SameChunk = .{ .c = p.case(200) };
        try sim.run(split, &s, SameChunk.visit);
        try testing.expect(s.checked > 400 * 32);
    }
}

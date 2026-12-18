//! SealKV Phase 2 trellis: exact search, pack and record exactness, error against a scalar code, refusals.
const std = @import("std");
const tcq = @import("seal_kv_tcq.zig");
const round = @import("bf16_round");
const t = std.testing;
const a = t.allocator;

const Rng = std.Random.SplitMix64;

fn normal(g: *Rng) f64 {
    const u1v = (@as(f64, @floatFromInt(g.next() >> 11)) + 0.5) / 0x1p53;
    const u2v = @as(f64, @floatFromInt(g.next() >> 11)) / 0x1p53;
    return @sqrt(-2.0 * @log(u1v)) * @cos(2.0 * std.math.pi * u2v);
}

fn bf16(v: f64) u16 {
    return round.bits(@floatCast(round.bf16(v)));
}

/// A block of unit Gaussians, or with `offset` a channel's fixed offset of that many sigmas under the noise.
fn block(c: tcq.Config, seed: u64, offset: f64) ![]u16 {
    var g = Rng.init(seed);
    const x = try a.alloc(u16, @as(usize, c.block) * c.dim);
    const shift = try a.alloc(f64, c.dim);
    defer a.free(shift);
    for (shift) |*s| s.* = offset * normal(&g);
    for (x, 0..) |*v, i| v.* = bf16(shift[i % c.dim] + normal(&g));
    return x;
}

const Score = struct { signal: f64 = 0, noise: f64 = 0 };

/// Squared error of `got` against `x`, and the signal it codes: `x` less the record's means.
fn score(c: tcq.Config, x: []const u16, got: []const u16, record: []const u8) Score {
    var s: Score = .{};
    for (x, got, 0..) |h, q, i| {
        const m: f64 = round.value(std.mem.readInt(u16, record[(i % c.dim) * 2 ..][0..2], .little));
        const v: f64 = round.value(h);
        const d = v - @as(f64, round.value(q));
        s.signal += (v - m) * (v - m);
        s.noise += d * d;
    }
    return s;
}

fn bitsOf(s: Score) f64 {
    return 0.5 * std.math.log2(s.signal / s.noise);
}

/// The scalar baseline: one value at a time to the nearest of 2^bits Lloyd-Max levels of a unit Gaussian.
fn scalarLevels(bits: u4) ![]f64 {
    var g = Rng.init(0x5ca1a);
    const sample = try a.alloc(f64, 1 << 16);
    defer a.free(sample);
    for (sample) |*v| v.* = normal(&g);
    std.mem.sort(f64, sample, {}, std.sort.asc(f64));
    const levels = try a.alloc(f64, @as(usize, 1) << bits);
    for (levels, 0..) |*l, i| l.* = sample[(2 * i + 1) * sample.len / (2 * levels.len)];
    for (0..60) |_| {
        var at: usize = 0;
        for (levels, 0..) |*l, i| {
            const hi = if (i + 1 < levels.len) (l.* + levels[i + 1]) / 2 else std.math.inf(f64);
            var sum: f64 = 0;
            var n: usize = 0;
            while (at < sample.len and sample[at] < hi) : (at += 1) {
                sum += sample[at];
                n += 1;
            }
            if (n > 0) l.* = sum / @as(f64, @floatFromInt(n));
        }
    }
    return levels;
}

/// The scalar baseline's decoded block, with the trellis record's own means and scales.
fn scalar(c: tcq.Config, levels: []const f64, x: []const u16, record: []const u8) ![]u16 {
    const out = try a.alloc(u16, x.len);
    for (out, x, 0..) |*q, h, i| {
        const m: f64 = round.value(std.mem.readInt(u16, record[(i % c.dim) * 2 ..][0..2], .little));
        const at = 2 * @as(usize, c.dim) + i / c.dim * tcq.tokenBytes(c);
        const s: f64 = round.value(std.mem.readInt(u16, record[at..][0..2], .little));
        var best = levels[0];
        if (s > 0) for (levels) |l| {
            if (@abs((round.value(h) - m) / s - l) < @abs((round.value(h) - m) / s - best)) best = l;
        };
        q.* = bf16(m + s * best);
    }
    return out;
}

test "seal kv tcq: record geometry and refusals by name" {
    try t.expectEqual(@as(usize, 256 + 16 * 66), try tcq.blockBytes(.{ .dim = 128, .block = 16, .bits = 4 }));
    try t.expectEqual(@as(usize, 256 + 16 * 34), try tcq.blockBytes(.{ .dim = 128, .block = 16, .bits = 2 }));
    const max = std.math.maxInt(u32);
    for ([_]tcq.Config{
        .{ .dim = 0, .block = 1, .bits = 4 },
        .{ .dim = 128, .block = 0, .bits = 4 },
        .{ .dim = 128, .block = 1, .bits = 0 },
        .{ .dim = 128, .block = 1, .bits = 9 },
        .{ .dim = 128, .block = 1, .bits = 4, .window = 3 },
        .{ .dim = 128, .block = 1, .bits = 4, .window = 17 },
        .{ .dim = 2, .block = 1, .bits = 4, .window = 10 },
        .{ .dim = 3, .block = 1, .bits = 2, .window = 4 },
        .{ .dim = max, .block = max, .bits = 8, .window = 10 },
    }) |c| try t.expectError(error.InvalidConfig, tcq.blockBytes(c));
    const c: tcq.Config = .{ .dim = 8, .block = 2, .bits = 2, .window = 6 };
    const table = try tcq.fitTable(a, c.window, c.bits);
    defer a.free(table);
    var x: [16]u16 = @splat(0x3f80);
    var record: [16 + 2 * 4]u8 = undefined;
    var out: [16]u16 = undefined;
    try t.expectError(error.BadLength, tcq.sealBlock(a, c, table, x[0..15], &record));
    try t.expectError(error.BadLength, tcq.sealBlock(a, c, table, &x, record[1..]));
    try t.expectError(error.BadLength, tcq.sealBlock(a, c, table[1..], &x, &record));
    try tcq.sealBlock(a, c, table, &x, &record);
    try t.expectError(error.BadLength, tcq.unsealBlock(c, table, &record, out[1..]));
    for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }) |bad| {
        x[5] = bad;
        @memset(&record, 0xaa);
        try t.expectError(error.NonFinite, tcq.sealBlock(a, c, table, &x, &record));
        for (record) |byte| try t.expectEqual(@as(u8, 0xaa), byte); // refused before writing
    }
}

test "seal kv tcq: the tail-biting search equals brute force over every circular stream" {
    for ([_]tcq.Config{ .{ .dim = 4, .block = 1, .bits = 2, .window = 4 }, .{ .dim = 8, .block = 1, .bits = 1, .window = 3 } }) |c| {
        const table = try tcq.fitTable(a, c.window, c.bits);
        defer a.free(table);
        var g = Rng.init(c.window);
        var wrapped: usize = 0;
        for (0..64) |_| {
            var y: [8]f64 = undefined;
            for (y[0..c.dim]) |*v| v.* = 1.5 * normal(&g);
            var stream: [1]u8 = undefined;
            const cost = try tcq.encode(a, c, table, y[0..c.dim], &stream);
            var least = std.math.inf(f64);
            var arg: u8 = 0;
            for (0..256) |s| {
                const candidate = [1]u8{@intCast(s)};
                var e: f64 = 0;
                for (y[0..c.dim], 0..) |v, i| e += std.math.pow(f64, v - table[tcq.windowAt(c, &candidate, i)], 2);
                if (e < least) {
                    least = e;
                    arg = @intCast(s);
                }
            }
            var got: f64 = 0;
            for (y[0..c.dim], 0..) |v, i| got += std.math.pow(f64, v - table[tcq.windowAt(c, &stream, i)], 2);
            try t.expectApproxEqAbs(least, cost, 1e-12 * (1 + least));
            try t.expectApproxEqAbs(cost, got, 1e-12 * (1 + cost));
            if (@as(u32, arg) & ((@as(u32, 1) << @intCast(c.window - c.bits)) - 1) != 0) wrapped += 1;
        }
        try t.expect(wrapped > 0); // optima whose start state is not zero: the wrap was searched
    }
}

test "seal kv tcq: windows 1, 2 and 3 fit and code at every accepted width, searched as brute force does" {
    for ([_][2]u4{ .{ 1, 1 }, .{ 2, 1 }, .{ 2, 2 }, .{ 3, 1 }, .{ 3, 2 }, .{ 3, 3 } }) |wb| {
        const window: u5 = wb[0];
        // a sample smaller than one 256-value Lloyd run is still fitted whole, and the same table twice
        const table = try tcq.fitTable(a, window, wb[1]);
        defer a.free(table);
        const again = try tcq.fitTable(a, window, wb[1]);
        defer a.free(again);
        try t.expectEqual(@as(usize, 1) << window, table.len);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(table), std.mem.sliceAsBytes(again));
        for (table) |v| try t.expect(std.math.isFinite(v));
        // whole code bytes: 8 values at 1 and 3 bits, 4 at 2 bits
        const dim: u32 = if (wb[1] == 2) 4 else 8;
        const one: tcq.Config = .{ .dim = dim, .block = 1, .bits = wb[1], .window = window };
        var g = Rng.init(@as(u64, window) * 16 + wb[1]);
        var y: [8]f64 = undefined;
        for (y[0..dim]) |*v| v.* = 1.5 * normal(&g);
        var stream: [3]u8 = undefined;
        const codes = stream[0..tcq.codeBytes(one)];
        const cost = try tcq.encode(a, one, table, y[0..dim], codes);
        var got: f64 = 0;
        for (y[0..dim], 0..) |v, i| got += std.math.pow(f64, v - table[tcq.windowAt(one, codes, i)], 2);
        try t.expectApproxEqAbs(cost, got, 1e-12 * (1 + cost));
        // one code byte holds the whole stream: every circular stream is a candidate, and none beats the search
        if (codes.len == 1) for (0..256) |s| {
            const candidate = [1]u8{@intCast(s)};
            var e: f64 = 0;
            for (y[0..dim], 0..) |v, i| e += std.math.pow(f64, v - table[tcq.windowAt(one, &candidate, i)], 2);
            try t.expect(cost <= e + 1e-12 * (1 + e));
        };
        const two: tcq.Config = .{ .dim = dim, .block = 2, .bits = wb[1], .window = window };
        const x = try block(two, window, 0);
        defer a.free(x);
        const record = try a.alloc(u8, try tcq.blockBytes(two));
        defer a.free(record);
        try tcq.sealBlock(a, two, table, x, record);
        const out = try a.alloc(u16, x.len);
        defer a.free(out);
        try tcq.unsealBlock(two, table, record, out);
        for (out) |v| try t.expect(v & 0x7f80 != 0x7f80);
    }
}

test "seal kv tcq: windows pack and unpack exactly, and a target on the trellis encodes with zero error" {
    for ([_]u4{ 4, 2 }) |bits| {
        const c: tcq.Config = .{ .dim = 64, .block = 1, .bits = bits };
        const table = try tcq.fitTable(a, c.window, c.bits);
        defer a.free(table);
        var g = Rng.init(bits);
        for (0..8) |_| {
            var stream: [32]u8 = undefined;
            const codes = stream[0..tcq.codeBytes(c)];
            for (codes) |*b| b.* = @truncate(g.next());
            var windows: [64]u32 = undefined;
            var y: [64]f64 = undefined;
            for (&windows, &y, 0..) |*w, *v, i| {
                w.* = tcq.windowAt(c, codes, i);
                v.* = table[w.*];
            }
            var packed_bytes: [32]u8 = undefined;
            tcq.packWindows(c, &windows, packed_bytes[0..codes.len]);
            try t.expectEqualSlices(u8, codes, packed_bytes[0..codes.len]);
            var found: [32]u8 = undefined;
            try t.expectEqual(@as(f64, 0), try tcq.encode(a, c, table, &y, found[0..codes.len]));
            for (y, 0..) |v, i| try t.expectEqual(v, @as(f64, table[tcq.windowAt(c, found[0..codes.len], i)]));
        }
    }
}

test "seal kv tcq: the table and every record byte are deterministic" {
    const first = try tcq.fitTable(a, 10, 4);
    defer a.free(first);
    const again = try tcq.fitTable(a, 10, 4);
    defer a.free(again);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(first), std.mem.sliceAsBytes(again));
    var distinct: usize = 0;
    for (first, 0..) |v, i| {
        try t.expect(std.math.isFinite(v));
        if (i > 0 and v != first[i - 1]) distinct += 1;
    }
    try t.expect(distinct > first.len / 2);
    const c: tcq.Config = .{ .dim = 64, .block = 4, .bits = 4 };
    const x = try block(c, 7, 0);
    defer a.free(x);
    var r1: [128 + 4 * 34]u8 = undefined;
    var r2: [128 + 4 * 34]u8 = undefined;
    try tcq.sealBlock(a, c, first, x, &r1);
    try tcq.sealBlock(a, c, again, x, &r2);
    try t.expectEqualSlices(u8, &r1, &r2);
    var o1: [256]u16 = undefined;
    var o2: [256]u16 = undefined;
    try tcq.unsealBlock(c, first, &r1, &o1);
    try tcq.unsealBlock(c, first, &r2, &o2);
    try t.expectEqualSlices(u16, &o1, &o2);
}

test "seal kv tcq: the trellis codes Gaussian and offset-heavy blocks closer than the scalar code at 4 and 2 bits" {
    for ([_]u4{ 4, 2 }) |bits| {
        const c: tcq.Config = .{ .dim = 128, .block = 16, .bits = bits };
        const table = try tcq.fitTable(a, c.window, c.bits);
        defer a.free(table);
        const levels = try scalarLevels(bits);
        defer a.free(levels);
        for ([_]f64{ 0, 24 }, [_][]const u8{ "gaussian", "offset-heavy" }) |offset, name| {
            const x = try block(c, 0xb10c + @as(u64, bits), offset);
            defer a.free(x);
            const record = try a.alloc(u8, try tcq.blockBytes(c));
            defer a.free(record);
            try tcq.sealBlock(a, c, table, x, record);
            const got = try a.alloc(u16, x.len);
            defer a.free(got);
            try tcq.unsealBlock(c, table, record, got);
            const base = try scalar(c, levels, x, record);
            defer a.free(base);
            const trellis = score(c, x, got, record);
            const plain = score(c, x, base, record);
            std.debug.print("seal kv tcq: {s} {d}-bit: trellis {d:.3} vs scalar {d:.3} effective bits; {d:.3} stored bits a value\n", .{
                name, bits, bitsOf(trellis), bitsOf(plain), @as(f64, @floatFromInt(record.len * 8)) / @as(f64, @floatFromInt(x.len)),
            });
            try t.expect(trellis.noise < plain.noise);
        }
    }
}

test "seal kv tcq: constant, single-token, sign-flipped and extreme blocks stay exact or bounded" {
    const c: tcq.Config = .{ .dim = 64, .block = 2, .bits = 4 };
    const table = try tcq.fitTable(a, c.window, c.bits);
    defer a.free(table);
    var x: [128]u16 = undefined;
    var record: [128 + 2 * 34]u8 = undefined;
    var out: [128]u16 = undefined;
    var g = Rng.init(3);
    for (x[0..64], x[64..]) |*p, *q| {
        p.* = bf16(normal(&g));
        q.* = p.*;
    }
    try tcq.sealBlock(a, c, table, &x, &record);
    try tcq.unsealBlock(c, table, &record, &out);
    try t.expectEqualSlices(u16, &x, &out); // equal tokens: a zero residual decodes to the means exactly
    try t.expectEqual(@as(u16, 0), std.mem.readInt(u16, record[128..130], .little));
    const one: tcq.Config = .{ .dim = 64, .block = 1, .bits = 4 };
    try tcq.sealBlock(a, one, table, x[0..64], record[0 .. 128 + 34]);
    try tcq.unsealBlock(one, table, record[0 .. 128 + 34], out[0..64]);
    try t.expectEqualSlices(u16, x[0..64], out[0..64]);
    // +1 in every channel, then -1: zero block means, and each token's residual is all its own mean
    @memset(x[0..64], 0x3f80);
    @memset(x[64..], 0xbf80);
    try tcq.sealBlock(a, c, table, &x, &record);
    try tcq.unsealBlock(c, table, &record, &out);
    try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, record[128..130], .little));
    const flipped = score(c, &x, &out, &record);
    try t.expect(flipped.noise < 0.05 * flipped.signal);
    for (out[0..64], out[64..]) |p, q| try t.expect(round.value(p) > 0 and round.value(q) < 0);
    for (&x, 0..) |*v, i| v.* = if (i % 3 == 0) 0x7f7f else if (i % 3 == 1) 0xff7f else bf16(normal(&g));
    try tcq.sealBlock(a, c, table, &x, &record);
    try tcq.unsealBlock(c, table, &record, &out);
    for (out) |v| try t.expect(v & 0x7f80 != 0x7f80); // the largest magnitudes decode finite
}

test "seal kv tcq: a corrupted code or scale changes only its own token's decode (negative control)" {
    const c: tcq.Config = .{ .dim = 64, .block = 4, .bits = 4 };
    const table = try tcq.fitTable(a, c.window, c.bits);
    defer a.free(table);
    const x = try block(c, 11, 0);
    defer a.free(x);
    var record: [128 + 4 * 34]u8 = undefined;
    try tcq.sealBlock(a, c, table, x, &record);
    var clean: [256]u16 = undefined;
    try tcq.unsealBlock(c, table, &record, &clean);
    for ([_]usize{ 128 + 2 * 34 + 2 + 5, 128 + 2 * 34 + 1 }) |at| {
        var bad = record;
        bad[at] ^= 0x10;
        var got: [256]u16 = undefined;
        try tcq.unsealBlock(c, table, &bad, &got);
        try t.expectEqualSlices(u16, clean[0..128], got[0..128]);
        try t.expectEqualSlices(u16, clean[192..], got[192..]);
        try t.expect(!std.mem.eql(u16, clean[128..192], got[128..192]));
    }
}

fn sealOnce(alloc: std.mem.Allocator, table: []const f32, x: []const u16) !void {
    const c: tcq.Config = .{ .dim = 16, .block = 2, .bits = 2, .window = 6 };
    var record: [32 + 2 * 6]u8 = undefined;
    try tcq.sealBlock(alloc, c, table, x, &record);
}

fn fitOnce(alloc: std.mem.Allocator) !void {
    alloc.free(try tcq.fitTable(alloc, 6, 2));
}

test "seal kv tcq: every failed allocation in the fit and the seal leaks nothing" {
    const table = try tcq.fitTable(a, 6, 2);
    defer a.free(table);
    var x: [32]u16 = undefined;
    var g = Rng.init(5);
    for (&x) |*v| v.* = bf16(normal(&g));
    try t.checkAllAllocationFailures(a, sealOnce, .{ table, &x });
    try t.checkAllAllocationFailures(a, fitOnce, .{});
}

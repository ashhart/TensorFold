//! TFQ latent Q2 codec checks against independent f64 references: transform, levels, exact sinks, refusals.

const std = @import("std");
const q2 = @import("latent_q2.zig");
const m = @import("latent_q2_math.zig");
const t = std.testing;

fn bits16(x: f16) u16 {
    return @bitCast(x);
}

fn signOf(i: usize) f64 {
    return if ((m.sign_words[i / 64] >> @intCast(i % 64)) & 1 == 1) -1 else 1;
}

/// The Hadamard by definition, H[k][j] = (-1)^popcount(j & k) / 16, after the sign diagonal if signed.
fn naive(x: []const f64, y: []f64, signed: bool) void {
    for (0..256) |k| {
        var s: f64 = 0;
        for (0..256) |j| {
            const v = if (signed) x[j] * signOf(j) else x[j];
            s += if (@popCount(j & k) % 2 == 0) v else -v;
        }
        y[k] = s / 16;
    }
}

fn fill(r: std.Random, xs: []f16, sd: f32) void {
    for (xs) |*x| x.* = @floatCast(r.floatNorm(f32) * sd);
}

const Quality = struct {
    sig: f64 = 0,
    err: f64 = 0,
    dot: f64 = 0,
    out: f64 = 0,

    fn add(q: *Quality, want: []const f16, got: []const f32) void {
        for (want, got) |w, x| {
            q.sig += @as(f64, w) * w;
            q.err += (@as(f64, w) - x) * (@as(f64, w) - x);
            q.dot += @as(f64, w) * x;
            q.out += @as(f64, x) * x;
        }
    }

    fn snr(q: Quality) f64 {
        return 10 * std.math.log10(q.sig / q.err);
    }

    fn cosine(q: Quality) f64 {
        return q.dot / @sqrt(q.sig * q.out);
    }
};

fn roundTrip(g: q2.Geometry, lat: []const f16, key: []const f16, q: *Quality) !void {
    var row: [2048]u8 = undefined;
    var out: [512]f32 = undefined;
    var rope: [64]f16 = undefined;
    const n: usize = @intCast(g.rowBytes());
    try q2.encode(g, g.sinks, lat, key, row[0..n]);
    try q2.decode(g, g.sinks, row[0..n], &out, &rope);
    for (key, rope) |w, x| try t.expectEqual(bits16(w), bits16(x));
    q.add(lat, &out);
}

test "latent q2 codec: the FWHT is the Hadamard by definition and the transform is its own inverse" {
    var prng = std.Random.DefaultPrng.init(7);
    var x: [256]f64 = undefined;
    var y: [256]f64 = undefined;
    var v: [256]f32 = undefined;
    for (&x, &v) |*a, *b| {
        b.* = prng.random().floatNorm(f32) * 3;
        a.* = b.*;
    }
    naive(&x, &y, true);
    var w = v;
    m.rotate(&w);
    for (y, w) |a, b| try t.expectApproxEqAbs(a, @as(f64, b), 2e-5);
    m.unrotate(&w);
    for (v, w) |a, b| try t.expectApproxEqAbs(a, b, 2e-5);
    var plain = v;
    m.fwht(&plain);
    m.fwht(&plain);
    for (v, plain) |a, b| try t.expectApproxEqAbs(a, b, 2e-5);
    var neg: usize = 0;
    for (0..256) |i| neg += @intFromBool(signOf(i) < 0);
    try t.expectEqual(@as(usize, 126), neg);
    try t.expectEqual(@as(u64, 0xae4d_80d8_186c_7d7b), m.sign_words[0]);
    try t.expectEqual(@as(u64, 0x95a9_92d4_e2ac_c811), m.sign_words[3]);
}

fn gaussPdf(x: f64) f64 {
    return @exp(-0.5 * x * x) / @sqrt(2 * std.math.pi);
}

/// The standard normal CDF by composite Simpson from 0, accurate to ~1e-12 at this step.
fn gaussCdf(x: f64) f64 {
    if (std.math.isInf(x)) return if (x > 0) 1 else 0;
    const n: usize = 4000;
    const h = x / @as(f64, @floatFromInt(n));
    var s = gaussPdf(0) + gaussPdf(x);
    for (1..n) |i| s += (if (i % 2 == 1) @as(f64, 4) else 2) * gaussPdf(h * @as(f64, @floatFromInt(i)));
    return 0.5 + s * h / 3;
}

test "latent q2 codec: each Lloyd-Max level is the Gaussian centroid of its midpoint cell" {
    for ([_]u8{ 2, 3, 4 }) |bits| {
        const lv = m.levels(bits);
        const cut = m.cuts(bits);
        try t.expectEqual(@as(usize, 1) << @intCast(bits), lv.len);
        for (lv, 0..) |l, i| {
            try t.expectEqual(-l, lv[lv.len - 1 - i]);
            if (i > 0) try t.expectEqual((lv[i - 1] + l) * 0.5, cut[i - 1]);
            const lo: f64 = if (i == 0) -std.math.inf(f64) else cut[i - 1];
            const hi: f64 = if (i == lv.len - 1) std.math.inf(f64) else cut[i];
            const pa = if (std.math.isInf(lo)) 0 else gaussPdf(lo);
            const pb = if (std.math.isInf(hi)) 0 else gaussPdf(hi);
            const centroid = (pa - pb) / (gaussCdf(hi) - gaussCdf(lo));
            try t.expectApproxEqAbs(centroid, @as(f64, l), 1.5e-3);
        }
        for (cut, 0..) |c, i| {
            try t.expectEqual(@as(u8, @intCast(i + 1)), m.nearest(bits, c));
            try t.expectEqual(@as(u8, @intCast(i)), m.nearest(bits, std.math.nextAfter(f32, c, -std.math.inf(f32))));
        }
    }
}

test "latent q2 codec: sink rows come back bit for bit" {
    var prng = std.Random.DefaultPrng.init(11);
    const special = [_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x3c00, 0x3555 };
    for ([_]u32{ 1, 4, 7 }) |sinks| {
        const g: q2.Geometry = .{ .sinks = sinks };
        for (0..sinks) |p| {
            var lat: [512]f16 = undefined;
            var key: [64]f16 = undefined;
            fill(prng.random(), &lat, 4);
            fill(prng.random(), &key, 1);
            for (special, 0..) |s, i| {
                lat[(i * 53 + p) % 512] = @bitCast(s);
                key[(i * 7 + p) % 64] = @bitCast(s);
            }
            var row: [1152]u8 = undefined;
            try q2.encode(g, p, &lat, &key, &row);
            for (lat, 0..) |x, i| try t.expectEqual(bits16(x), std.mem.readInt(u16, row[i * 2 ..][0..2], .little));
            for (key, 0..) |x, i| try t.expectEqual(bits16(x), std.mem.readInt(u16, row[1024 + i * 2 ..][0..2], .little));
            var out: [512]f32 = undefined;
            var rope: [64]f16 = undefined;
            try q2.decode(g, p, &row, &out, &rope);
            for (lat, out) |x, y| {
                try t.expectEqual(bits16(x), bits16(@floatCast(y)));
                try t.expectEqual(@as(f32, x), y);
            }
            for (key, rope) |x, y| try t.expectEqual(bits16(x), bits16(y));
        }
        var short: [1152]u8 = undefined;
        var lat0: [512]f16 = @splat(1);
        const key0: [64]f16 = @splat(1);
        lat0[0] = 3;
        try t.expectError(error.BadLength, q2.encode(g, sinks, &lat0, &key0, &short));
    }
}

test "latent q2 codec: coded round trips keep SNR and cosine at 2, 3 and 4 bits" {
    const floors = [_][2]f64{ .{ 9.2, 0.938 }, .{ 14.4, 0.982 }, .{ 20.0, 0.995 } };
    for ([_]u8{ 2, 3, 4 }, floors) |bits, floor| {
        for ([_]u32{ 256, 32 }) |group| {
            var prng = std.Random.DefaultPrng.init(@as(u64, bits) * 1000 + group);
            var q: Quality = .{};
            for (0..64) |r| {
                var lat: [512]f16 = undefined;
                var key: [64]f16 = undefined;
                fill(prng.random(), &lat, 0.25 + @as(f32, @floatFromInt(r % 9)));
                fill(prng.random(), &key, 1);
                try roundTrip(.{ .bits = bits, .group = group }, &lat, &key, &q);
            }
            try t.expect(q.snr() >= floor[0]);
            try t.expect(q.cosine() >= floor[1]);
            try t.expect(q.snr() <= floor[0] + 1.2);
        }
    }
}

test "latent q2 codec: outlier channels and constant rows are spread by the signed transform" {
    var prng = std.Random.DefaultPrng.init(23);
    var q: Quality = .{};
    var flat: Quality = .{};
    for (0..48) |r| {
        var lat: [512]f16 = undefined;
        var key: [64]f16 = undefined;
        fill(prng.random(), &lat, 1);
        fill(prng.random(), &key, 1);
        for ([_]usize{ 3, 97, 300, 511 }) |c| lat[c] = @floatCast(@as(f32, if (r % 2 == 0) 60 else -45));
        try roundTrip(.{}, &lat, &key, &q);
        const level: f16 = @floatCast(0.5 + @as(f32, @floatFromInt(r)));
        try roundTrip(.{}, &@as([512]f16, @splat(level)), &key, &flat);
    }
    try t.expect(q.snr() >= 10.5);
    try t.expect(flat.snr() >= 9.0);
}

test "latent q2 codec: codes and scales match an independent transform and the nearest level" {
    var prng = std.Random.DefaultPrng.init(31);
    var near: usize = 0;
    for ([_]u8{ 2, 3, 4 }) |bits| for ([_]u32{ 256, 64, 16 }) |group| {
        const g: q2.Geometry = .{ .bits = bits, .group = group };
        for (0..6) |_| {
            var lat: [512]f16 = undefined;
            var key: [64]f16 = undefined;
            fill(prng.random(), &lat, 2.5);
            fill(prng.random(), &key, 1);
            var row: [512]u8 = undefined;
            const n: usize = @intCast(g.rowBytes());
            try q2.encode(g, 4, &lat, &key, row[0..n]);
            var out: [512]f32 = undefined;
            var rope: [64]f16 = undefined;
            try q2.decode(g, 4, row[0..n], &out, &rope);
            const codes = row[0..@intCast(g.codeBytes())];
            const scales = row[@intCast(g.codeBytes())..];
            for (0..2) |b| {
                var x: [256]f64 = undefined;
                var y: [256]f64 = undefined;
                for (&x, lat[b * 256 ..][0..256]) |*a, h| a.* = h;
                naive(&x, &y, true);
                var deq: [256]f64 = undefined;
                for (0..256 / group) |k| {
                    var e: f64 = 0;
                    for (y[k * group ..][0..group]) |v| e += v * v;
                    const want: f16 = @floatCast(@sqrt(e / @as(f64, @floatFromInt(group))));
                    const gi = b * (256 / group) + k;
                    const got: f16 = @bitCast(std.mem.readInt(u16, scales[gi * 2 ..][0..2], .little));
                    try t.expectEqual(bits16(want), bits16(got));
                    for (0..group) |i| {
                        const at = k * group + i;
                        const v = y[at] / @as(f64, want);
                        var best: usize = 0;
                        for (m.levels(bits), 0..) |l, c| {
                            if (@abs(v - l) <= @abs(v - m.levels(bits)[best])) best = c;
                        }
                        const code = m.get(codes, b * 256 + at, bits);
                        var edge = false;
                        for (m.cuts(bits)) |c| edge = edge or @abs(v - c) < 1e-5;
                        if (edge) near += 1 else try t.expectEqual(@as(u8, @intCast(best)), code);
                        deq[at] = @as(f64, m.levels(bits)[code]) * @as(f64, want);
                    }
                }
                var back: [256]f64 = undefined;
                naive(&deq, &back, false);
                for (0..256) |i| try t.expectApproxEqAbs(back[i] * signOf(i), @as(f64, out[b * 256 + i]), 2e-5);
            }
        }
    };
    try t.expect(near < 4);
}

test "latent q2 codec: hand-derived bytes for a spike block and a zero block" {
    const g: q2.Geometry = .{};
    var lat: [512]f16 = @splat(0);
    lat[0] = 16;
    var key: [64]f16 = undefined;
    for (&key, 0..) |*k, i| k.* = @floatFromInt(@as(i32, @intCast(i)) - 32);
    var row: [260]u8 = undefined;
    try q2.encode(g, 4, &lat, &key, &row);
    const top: u8 = if (signOf(0) > 0) 0xff else 0x00;
    for (row[0..64]) |b| try t.expectEqual(top, b);
    for (row[64..128]) |b| try t.expectEqual(@as(u8, 0xaa), b);
    try t.expectEqual(@as(u16, 0x3c00), std.mem.readInt(u16, row[128..130], .little));
    try t.expectEqual(@as(u16, 0x0000), std.mem.readInt(u16, row[130..132], .little));
    for (key, 0..) |k, i| try t.expectEqual(bits16(k), std.mem.readInt(u16, row[132 + i * 2 ..][0..2], .little));
    var out: [512]f32 = undefined;
    var rope: [64]f16 = undefined;
    try q2.decode(g, 4, &row, &out, &rope);
    try t.expectEqual(@as(f32, 16) * m.levels(2)[3], out[0]);
    for (out[1..]) |v| try t.expectEqual(@as(f32, 0), v);
}

test "latent q2 codec: coding is deterministic and the same at every coded position" {
    var prng = std.Random.DefaultPrng.init(43);
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    for ([_]u8{ 2, 3, 4 }) |bits| {
        const g: q2.Geometry = .{ .bits = bits, .group = 64 };
        const n: usize = @intCast(g.rowBytes());
        for (0..8) |_| {
            var lat: [512]f16 = undefined;
            var key: [64]f16 = undefined;
            fill(prng.random(), &lat, 3);
            fill(prng.random(), &key, 1);
            var a: [400]u8 = @splat(0x11);
            var b: [400]u8 = @splat(0xee);
            try q2.encode(g, 4, &lat, &key, a[0..n]);
            try q2.encode(g, 1_000_000, &lat, &key, b[0..n]);
            try t.expectEqualSlices(u8, a[0..n], b[0..n]);
            const copy = lat;
            try q2.encode(g, 5, &copy, &key, b[0..n]);
            try t.expectEqualSlices(u8, a[0..n], b[0..n]);
            sha.update(a[0..n]);
        }
    }
    var digest: [32]u8 = undefined;
    sha.final(&digest);
    try t.expectEqualStrings("62c49a70cbd76e5b2e7dda0b9f505b2c9b34741f234eac3fb3efd4714ce6b036", &std.fmt.bytesToHex(digest, .lower));
}

test "latent q2 codec: non-finite values and bad stored bytes are refused before any write" {
    const g: q2.Geometry = .{};
    var lat: [512]f16 = @splat(0.5);
    var key: [64]f16 = @splat(0.25);
    for ([_]f16{ std.math.nan(f16), std.math.inf(f16), -std.math.inf(f16) }) |bad| for ([_]u64{ 0, 4 }) |p| {
        var row: [1152]u8 = @splat(0x5a);
        const n: usize = @intCast(g.rowLen(p));
        lat[511] = bad;
        try t.expectError(error.NonFinite, q2.encode(g, p, &lat, &key, row[0..n]));
        lat[511] = 0.5;
        key[63] = bad;
        try t.expectError(error.NonFinite, q2.encode(g, p, &lat, &key, row[0..n]));
        key[63] = 0.25;
        for (row) |b| try t.expectEqual(@as(u8, 0x5a), b);
    };
    var sink: [1152]u8 = undefined;
    var coded: [260]u8 = undefined;
    try q2.encode(g, 0, &lat, &key, &sink);
    try q2.encode(g, 4, &lat, &key, &coded);
    var out: [512]f32 = @splat(7);
    var rope: [64]f16 = @splat(7);
    for ([_]u16{ 0x7c00, 0xfc00, 0x7e00 }) |bad| {
        var s = sink;
        std.mem.writeInt(u16, s[1022..1024], bad, .little);
        try t.expectError(error.NonFinite, q2.decode(g, 0, &s, &out, &rope));
        s = sink;
        std.mem.writeInt(u16, s[1150..1152], bad, .little);
        try t.expectError(error.NonFinite, q2.decode(g, 0, &s, &out, &rope));
        var c = coded;
        std.mem.writeInt(u16, c[258..260], bad, .little);
        try t.expectError(error.NonFinite, q2.decode(g, 4, &c, &out, &rope));
    }
    for ([_]u16{ 0x7c00, 0x7e00, 0xbc00, 0x8000, 0xfc00 }) |bad| for ([_]usize{ 128, 130 }) |at| {
        var c = coded;
        std.mem.writeInt(u16, c[at..][0..2], bad, .little);
        try t.expectError(error.BadScale, q2.decode(g, 4, &c, &out, &rope));
    };
    for (out) |v| try t.expectEqual(@as(f32, 7), v);
    for (rope) |v| try t.expectEqual(@as(f16, 7), v);
}

test "latent q2 codec: lengths are exact on every slice" {
    const g: q2.Geometry = .{};
    var lat: [513]f16 = @splat(1);
    var key: [65]f16 = @splat(1);
    var row: [1153]u8 = undefined;
    var out: [513]f32 = undefined;
    var rope: [65]f16 = undefined;
    for ([_]u64{ 0, 4 }) |p| {
        const n: usize = @intCast(g.rowLen(p));
        try q2.encode(g, p, lat[0..512], key[0..64], row[0..n]);
        try q2.decode(g, p, row[0..n], out[0..512], rope[0..64]);
        try t.expectError(error.BadLength, q2.encode(g, p, lat[0..511], key[0..64], row[0..n]));
        try t.expectError(error.BadLength, q2.encode(g, p, lat[0..513], key[0..64], row[0..n]));
        try t.expectError(error.BadLength, q2.encode(g, p, lat[0..512], key[0..63], row[0..n]));
        try t.expectError(error.BadLength, q2.encode(g, p, lat[0..512], key[0..65], row[0..n]));
        try t.expectError(error.BadLength, q2.encode(g, p, lat[0..512], key[0..64], row[0 .. n - 1]));
        try t.expectError(error.BadLength, q2.encode(g, p, lat[0..512], key[0..64], row[0 .. n + 1]));
        try t.expectError(error.BadLength, q2.decode(g, p, row[0 .. n - 1], out[0..512], rope[0..64]));
        try t.expectError(error.BadLength, q2.decode(g, p, row[0 .. n + 1], out[0..512], rope[0..64]));
        try t.expectError(error.BadLength, q2.decode(g, p, row[0..n], out[0..511], rope[0..64]));
        try t.expectError(error.BadLength, q2.decode(g, p, row[0..n], out[0..513], rope[0..64]));
        try t.expectError(error.BadLength, q2.decode(g, p, row[0..n], out[0..512], rope[0..63]));
        try t.expectError(error.BadLength, q2.decode(g, p, row[0..n], out[0..512], rope[0..65]));
    }
    try t.expectError(error.BadBits, q2.encode(.{ .bits = 5 }, 4, lat[0..512], key[0..64], row[0..260]));
    try t.expectError(error.BadGroup, q2.decode(.{ .group = 512 }, 4, row[0..260], out[0..512], rope[0..64]));
}

test "latent q2 codec: a group whose scale overflows FP16 is refused, the widest group still codes" {
    var lat: [512]f16 = undefined;
    for (&lat, 0..) |*x, i| x.* = if (signOf(i % 256) > 0) 65504 else -65504;
    const key: [64]f16 = @splat(0);
    var row: [400]u8 = undefined;
    const wide: q2.Geometry = .{};
    try q2.encode(wide, 4, &lat, &key, row[0..260]);
    try t.expectEqual(@as(u16, 0x7bff), std.mem.readInt(u16, row[128..130], .little));
    for ([_]u32{ 128, 64, 16 }) |group| {
        const g: q2.Geometry = .{ .group = group };
        const n: usize = @intCast(g.rowBytes());
        @memset(&row, 0x3c);
        try t.expectError(error.ScaleOverflow, q2.encode(g, 4, &lat, &key, row[0..n]));
        for (row) |b| try t.expectEqual(@as(u8, 0x3c), b);
    }
}

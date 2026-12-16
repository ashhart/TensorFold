//! ManifoldKV layer 1 tests: rotation, codebooks, packing, sinks, refusals, byte layout and round-trip SNR.
const std = @import("std");
const mkv = @import("manifold_kv.zig");
const t = std.testing;
const group = mkv.group;

fn hadamardSign(i: usize, j: usize) f64 {
    return if (@popCount(i & j) % 2 == 0) 1.0 else -1.0;
}

fn gaussRow(rng: std.Random, out: []f16, sd: f32) void {
    for (out) |*v| v.* = @floatCast(rng.floatNorm(f32) * sd);
}

fn widen(src: []const f16, dst: []f32) void {
    for (dst, src) |*o, v| o.* = v;
}

fn energy(xs: []const f32) f64 {
    var e: f64 = 0;
    for (xs) |v| e += @as(f64, v) * v;
    return e;
}

fn errEnergy(a: []const f32, b: []const f32) f64 {
    var e: f64 = 0;
    for (a, b) |x, y| e += (@as(f64, x) - y) * (@as(f64, x) - y);
    return e;
}

fn db(signal: f64, noise: f64) f64 {
    return 10.0 * std.math.log10(signal / noise);
}

test "ManifoldKV FWHT is orthonormal, matches the Hadamard matrix and undoes itself" {
    for ([_]usize{ 0, 1, 77, 128, 255 }) |k| {
        var x: [group]f32 = @splat(0);
        x[k] = 1;
        mkv.fwht(&x);
        for (x, 0..) |v, j| try t.expectEqual(@as(f32, @floatCast(hadamardSign(k, j) / 16.0)), v);
        mkv.fwht(&x);
        for (x, 0..) |v, j| try t.expectEqual(@as(f32, if (j == k) 1 else 0), v);
    }
    var rng = std.Random.DefaultPrng.init(0x7177);
    const r = rng.random();
    var ints: [group]f32 = undefined;
    for (&ints) |*v| v.* = @floatFromInt(r.intRangeAtMost(i32, -64, 64));
    var twice = ints;
    mkv.fwht(&twice);
    mkv.fwht(&twice);
    try t.expectEqualSlices(f32, &ints, &twice);
    for (0..8) |_| {
        var x: [group]f32 = undefined;
        for (&x) |*v| v.* = r.floatNorm(f32) * 3;
        var y = x;
        mkv.fwht(&y);
        for (0..group) |i| {
            var want: f64 = 0;
            for (0..group) |j| want += hadamardSign(i, j) * x[j];
            try t.expectApproxEqAbs(want / 16.0, y[i], 1e-5);
        }
        try t.expectApproxEqRel(energy(&x), energy(&y), 1e-5);
        mkv.fwht(&y);
        try t.expect(errEnergy(&x, &y) <= 1e-11 * energy(&x));
    }
}

fn phi(x: f64) f64 {
    return @exp(-0.5 * x * x) / @sqrt(2.0 * std.math.pi);
}

fn simpson(comptime f: fn (f64, f64) f64, c: f64, a: f64, b: f64) f64 {
    const n = 4000;
    const h = (b - a) / n;
    var s = f(a, c) + f(b, c);
    for (1..n) |i| s += f(a + h * @as(f64, @floatFromInt(i)), c) * @as(f64, if (i % 2 == 1) 4 else 2);
    return s * h / 3.0;
}

fn mass(x: f64, _: f64) f64 {
    return phi(x);
}

fn moment(x: f64, _: f64) f64 {
    return x * phi(x);
}

fn sqErr(x: f64, c: f64) f64 {
    return (x - c) * (x - c) * phi(x);
}

test "ManifoldKV codebooks are Lloyd-Max optimal for N(0,1) at 2, 3, 4 and 5 bits" {
    const distortion = [_]f64{
        0.11748184782932924, 0.03454776078850349, 0.009501008008192124, 0.002504668355674527,
    };
    for (2..6) |b| {
        const bits: u8 = @intCast(b);
        const pos = mkv.positiveLevels(bits);
        const cuts = mkv.positiveCuts(bits);
        try t.expectEqual(@as(usize, 1) << @intCast(bits - 1), pos.len);
        try t.expectEqual(pos.len - 1, cuts.len);
        var d: f64 = 0;
        for (pos, 0..) |l, i| {
            if (i > 0) try t.expect(pos[i - 1] < l);
            if (i < cuts.len) try t.expectEqual((l + pos[i + 1]) * 0.5, cuts[i]);
            const lo: f64 = if (i == 0) 0 else cuts[i - 1];
            const hi: f64 = if (i == cuts.len) 12 else cuts[i];
            const centroid = simpson(moment, 0, lo, hi) / simpson(mass, 0, lo, hi);
            try t.expectApproxEqAbs(centroid, l, 2e-6);
            d += 2 * simpson(sqErr, l, lo, hi);
        }
        try t.expectApproxEqAbs(distortion[bits - 2], d, 2e-7);
        const half: u8 = @intCast(pos.len);
        for (0..2 * half) |c| {
            const code: u8 = @intCast(c);
            try t.expectEqual(-mkv.level(bits, code), mkv.level(bits, 2 * half - 1 - code));
            if (c > 0) try t.expect(mkv.level(bits, code - 1) < mkv.level(bits, code));
        }
    }
}

test "ManifoldKV quantize picks the nearest level, is odd-symmetric and breaks cut ties toward zero" {
    var rng = std.Random.DefaultPrng.init(5);
    const r = rng.random();
    for (2..6) |b| {
        const bits: u8 = @intCast(b);
        const n: usize = @as(usize, 1) << @intCast(bits);
        for (0..4000) |_| {
            const sigma = r.float(f32) * 4 + 0.25;
            const v = r.floatNorm(f32) * sigma * 1.5;
            const u = v / sigma;
            var best: u8 = 0;
            for (0..n) |c| {
                if (@abs(u - mkv.level(bits, @intCast(c))) < @abs(u - mkv.level(bits, best))) best = @intCast(c);
            }
            var near_cut = false;
            for (mkv.positiveCuts(bits)) |c| near_cut = near_cut or @abs(@abs(u) - c) < 1e-5;
            if (!near_cut) try t.expectEqual(best, mkv.quantize(bits, v, sigma));
            const mirror = @as(u8, @intCast(n - 1)) - mkv.quantize(bits, v, sigma);
            if (v != 0) try t.expectEqual(mirror, mkv.quantize(bits, -v, sigma));
        }
        const half: u8 = @intCast(n / 2);
        try t.expectEqual(half, mkv.quantize(bits, 0, 1));
        try t.expectEqual(half, mkv.quantize(bits, -0.0, 1));
        try t.expectEqual(half, mkv.quantize(bits, mkv.positiveCuts(bits)[0], 1));
        try t.expectEqual(half - 1, mkv.quantize(bits, -mkv.positiveCuts(bits)[0], 1));
        try t.expectEqual(@as(u8, @intCast(n - 1)), mkv.quantize(bits, 1e30, 1));
        try t.expectEqual(@as(u8, 0), mkv.quantize(bits, -1e30, 1));
    }
}

test "ManifoldKV packs codes least significant bit first into whole bytes" {
    var buf: [2]u8 = @splat(0);
    for ([_]u8{ 5, 2, 7 }, 0..) |c, i| mkv.packCode(&buf, 3, i, c);
    try t.expectEqualSlices(u8, &.{ 0xd5, 0x01 }, &buf);
    var rng = std.Random.DefaultPrng.init(11);
    const r = rng.random();
    for (2..6) |b| {
        const bits: u8 = @intCast(b);
        try t.expectEqual(@as(usize, 32) * bits, mkv.codeBytes(bits));
        var packed_codes: [160]u8 = undefined;
        @memset(&packed_codes, 0xff);
        const dst = packed_codes[0..mkv.codeBytes(bits)];
        var codes: [group]u8 = undefined;
        for (&codes, 0..) |*c, i| {
            c.* = r.uintLessThan(u8, @as(u8, 1) << @intCast(bits));
            mkv.packCode(dst, bits, i, c.*);
        }
        for (codes, 0..) |c, i| try t.expectEqual(c, mkv.unpackCode(dst, bits, i));
        for (packed_codes[dst.len..]) |x| try t.expectEqual(@as(u8, 0xff), x);
    }
}

test "ManifoldKV layout byte sizes and offsets are exact, and too-large streams are refused" {
    const sizes = [_]usize{ 68, 100, 132, 164 };
    for (2..6) |b| try t.expectEqual(sizes[b - 2], mkv.groupBytes(@intCast(b)));
    const l = try mkv.Layout.init(.{ .head_dim = 512, .key_bits = 3, .value_bits = 5 });
    try t.expectEqual(@as(usize, 2), l.groups());
    try t.expectEqual(@as(usize, 1024), l.sinkBytes());
    try t.expectEqual(@as(usize, 200), l.codedBytes(.key));
    try t.expectEqual(@as(usize, 328), l.codedBytes(.value));
    const key_offsets = [_]usize{ 0, 1024, 2048, 3072, 4096, 4296, 4496 };
    for (key_offsets, 0..) |o, p| try t.expectEqual(o, try l.slotOffset(.key, p));
    try t.expectEqual(@as(usize, 4096 + 6 * 328), try l.headBytes(.value, 10));
    try t.expectEqual(@as(usize, 0), try l.headBytes(.key, 0));
    for ([_]mkv.Role{ .key, .value }) |role| {
        var sum: usize = 0;
        for (0..40) |p| {
            try t.expectEqual(sum, try l.slotOffset(role, p));
            sum += l.slotBytes(role, p);
        }
        try t.expectError(error.TooLarge, l.headBytes(role, std.math.maxInt(usize)));
    }
    const wide = try mkv.Layout.init(.{ .head_dim = mkv.max_head_dim, .key_bits = 5, .value_bits = 2 });
    try t.expectEqual(@as(usize, 256 * 164), wide.codedBytes(.key));
    try t.expectError(error.TooLarge, wide.headBytes(.key, std.math.maxInt(usize) / 1000));
    try t.expect(4 * l.codedBytes(.key) < l.sinkBytes());
}

test "ManifoldKV refuses bad head widths, bad code widths and mismatched buffers" {
    for ([_]usize{ 0, 1, 64, 128, 255, 257, 384, 1000, mkv.max_head_dim + group }) |d| {
        try t.expectError(error.BadDim, mkv.Layout.init(.{ .head_dim = d }));
    }
    for ([_]u8{ 0, 1, 6, 7, 8, 255 }) |b| {
        try t.expectError(error.BadBits, mkv.Layout.init(.{ .head_dim = 256, .key_bits = b }));
        try t.expectError(error.BadBits, mkv.Layout.init(.{ .head_dim = 256, .value_bits = b }));
        try t.expectError(error.BadBits, mkv.checkBits(b));
    }
    for ([_]usize{ 256, 768, mkv.max_head_dim }) |d| _ = try mkv.Layout.init(.{ .head_dim = d });
    const l = try mkv.Layout.init(.{ .head_dim = 256 });
    const src: [512]f16 = @splat(0.5);
    var dst: [1024]u8 = @splat(0);
    var out: [512]f32 = @splat(0);
    try t.expectError(error.BadLength, l.encode(.key, 9, src[0..255], dst[0..132]));
    try t.expectError(error.BadLength, l.encode(.key, 9, src[0..256], dst[0..512]));
    try t.expectError(error.BadLength, l.encode(.key, 3, src[0..256], dst[0..132]));
    try t.expectError(error.BadLength, l.decode(.value, 9, dst[0..131], out[0..256]));
    try t.expectError(error.BadLength, l.decode(.value, 0, dst[0..512], out[0..512]));
    var y: [group]f32 = @splat(1);
    try t.expectError(error.BadLength, mkv.encodeRotated(4, .key, &y, dst[0..131]));
    try t.expectError(error.BadBits, mkv.encodeRotated(6, .key, &y, dst[0..196]));
    try t.expectError(error.BadBits, mkv.decodeRotated(1, dst[0..36], &y));
    y[200] = std.math.inf(f32);
    try t.expectError(error.NonFinite, mkv.encodeRotated(4, .key, &y, dst[0..132]));
    try expectOverflowUntouched(4, .key);
    try expectOverflowUntouched(3, .value);
}

/// A constant f32-max group codes every channel to a level below 1 at 3 and 4 bits, so its scale overflows f32.
fn expectOverflowUntouched(bits: u8, role: mkv.Role) !void {
    const n = mkv.groupBytes(bits);
    var y: [group]f32 = @splat(std.math.floatMax(f32));
    var dst: [mkv.groupBytes(mkv.max_bits)]u8 = @splat(0xa5);
    try t.expectError(error.TooLarge, mkv.encodeRotated(bits, role, &y, dst[0..n]));
    for (dst) |x| try t.expectEqual(@as(u8, 0xa5), x);
    y = @splat(1);
    try mkv.encodeRotated(bits, role, &y, dst[0..n]);
    try t.expect(!std.mem.allEqual(u8, dst[0..mkv.codeBytes(bits)], 0xa5));
}

test "ManifoldKV f32 overflow at 3 and 4 bits leaves the destination byte-identical for keys and values" {
    for ([_]u8{ 3, 4 }) |bits| {
        for ([_]mkv.Role{ .key, .value }) |role| try expectOverflowUntouched(bits, role);
    }
}

test "ManifoldKV decodeRotated gives +0 bits for a zero scale at every width, whatever the codes" {
    for (mkv.min_bits..mkv.max_bits + 1) |w| {
        const bits: u8 = @intCast(w);
        const n = mkv.groupBytes(bits);
        var src: [mkv.groupBytes(mkv.max_bits)]u8 = undefined;
        var y: [group]f32 = @splat(-0.0);
        for ([_]f32{ 0.0, -0.0 }) |z| {
            y = @splat(z);
            try mkv.encodeRotated(bits, .key, &y, src[0..n]);
            for (src[0..n]) |x| try t.expectEqual(@as(u8, 0), x);
            y = @splat(-1);
            try mkv.decodeRotated(bits, src[0..n], &y);
            for (y) |v| try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));
        }
        @memset(src[0..mkv.codeBytes(bits)], 0x5a);
        y = @splat(-1);
        try mkv.decodeRotated(bits, src[0..n], &y);
        for (y) |v| try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));
    }
}

test "ManifoldKV refuses non-finite keys and values at sink and coded positions without writing" {
    const l = try mkv.Layout.init(.{ .head_dim = 512, .key_bits = 2, .value_bits = 5 });
    const bad = [_]f16{ std.math.nan(f16), -std.math.nan(f16), std.math.inf(f16), -std.math.inf(f16) };
    var src: [512]f16 = undefined;
    var rng = std.Random.DefaultPrng.init(3);
    for (bad, 0..) |b, k| {
        gaussRow(rng.random(), &src, 1);
        src[(k * 131) % 512] = b;
        for ([_]usize{ 0, 3, 4, 1000 }) |pos| {
            for ([_]mkv.Role{ .key, .value }) |role| {
                var dst: [1024]u8 = undefined;
                @memset(&dst, 0xa5);
                const n = l.slotBytes(role, pos);
                try t.expectError(error.NonFinite, l.encode(role, pos, &src, dst[0..n]));
                for (dst) |x| try t.expectEqual(@as(u8, 0xa5), x);
            }
        }
    }
}

test "ManifoldKV sink tokens keep their FP16 bits exactly and coded tokens never alias them" {
    const l = try mkv.Layout.init(.{ .head_dim = 256, .key_bits = 2, .value_bits = 2 });
    const special = [_]u16{
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x3555,
    };
    var rng = std.Random.DefaultPrng.init(0x5151);
    const r = rng.random();
    for (0..mkv.sink_tokens) |pos| {
        var src: [256]f16 = undefined;
        for (&src, 0..) |*v, i| {
            var bits: u16 = if (i < special.len) special[i] else r.int(u16);
            if (bits & 0x7c00 == 0x7c00) bits &= 0xbfff;
            v.* = @bitCast(bits);
        }
        for ([_]mkv.Role{ .key, .value }) |role| {
            var dst: [512]u8 = undefined;
            try l.encode(role, pos, &src, &dst);
            for (src, 0..) |v, i| {
                try t.expectEqual(@as(u16, @bitCast(v)), std.mem.readInt(u16, dst[2 * i ..][0..2], .little));
            }
            var out: [256]f32 = undefined;
            try l.decode(role, pos, &dst, &out);
            for (src, out) |v, o| {
                try t.expectEqual(@as(u16, @bitCast(v)), @as(u16, @bitCast(@as(f16, @floatCast(o)))));
            }
        }
    }
    var src: [256]f16 = undefined;
    gaussRow(r, &src, 1);
    var dst: [68]u8 = undefined;
    try l.encode(.key, mkv.sink_tokens, &src, &dst);
    var out: [256]f32 = undefined;
    try t.expectError(error.BadLength, l.decode(.key, mkv.sink_tokens - 1, &dst, &out));
}

test "ManifoldKV decode refuses corrupt scales and sinks without writing" {
    const l = try mkv.Layout.init(.{ .head_dim = 512, .key_bits = 4, .value_bits = 3 });
    var rng = std.Random.DefaultPrng.init(99);
    var src: [512]f16 = undefined;
    gaussRow(rng.random(), &src, 2);
    var dst: [264]u8 = undefined;
    try l.encode(.key, 7, &src, &dst);
    const bad_scales = [_]u32{ 0x7fc00000, 0x7f800000, 0xff800000, 0xbf800000, 0x80000000 };
    for (bad_scales) |s| {
        var corrupt = dst;
        std.mem.writeInt(u32, corrupt[132 + 128 ..][0..4], s, .little);
        var out: [512]f32 = @splat(7);
        try t.expectError(error.BadScale, l.decode(.key, 7, &corrupt, &out));
        for (out) |v| try t.expectEqual(@as(f32, 7), v);
    }
    var sink: [1024]u8 = undefined;
    try l.encode(.value, 2, &src, &sink);
    std.mem.writeInt(u16, sink[1022..][0..2], 0x7e00, .little);
    var out: [512]f32 = @splat(7);
    try t.expectError(error.NonFinite, l.decode(.value, 2, &sink, &out));
    for (out) |v| try t.expectEqual(@as(f32, 7), v);
}

test "ManifoldKV zero groups store all-zero bytes and decode to +0, next to a live group" {
    const l = try mkv.Layout.init(.{ .head_dim = 512, .key_bits = 3, .value_bits = 4 });
    var src: [512]f16 = @splat(0);
    for (src[0..256], 0..) |*v, i| v.* = if (i % 2 == 0) -0.0 else 0.0;
    var rng = std.Random.DefaultPrng.init(8);
    gaussRow(rng.random(), src[256..], 1);
    for ([_]mkv.Role{ .key, .value }) |role| {
        var dst: [264]u8 = undefined;
        const n = l.codedBytes(role);
        try l.encode(role, 5, &src, dst[0..n]);
        const gb = mkv.groupBytes(l.bits(role));
        for (dst[0..gb]) |x| try t.expectEqual(@as(u8, 0), x);
        var out: [512]f32 = undefined;
        try l.decode(role, 5, dst[0..n], &out);
        for (out[0..256]) |v| try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));
        var live: [256]f32 = undefined;
        widen(src[256..], &live);
        try t.expect(db(energy(&live), errEnergy(&live, out[256..])) > 12);
    }
}

test "ManifoldKV encodes a unit vector to one repeated code and decodes it back" {
    const l = try mkv.Layout.init(.{ .head_dim = 256 });
    var src: [256]f16 = @splat(0);
    src[0] = 1;
    var key: [132]u8 = undefined;
    var value: [132]u8 = undefined;
    try l.encode(.key, 4, &src, &key);
    try l.encode(.value, 4, &src, &value);
    try t.expectEqualSlices(u8, &key, &value);
    const flip0 = l.flips[0] & 1 != 0;
    var y: [group]f32 = @splat(0);
    y[0] = 1;
    l.rotate(&y);
    for (y, 0..) |v, j| {
        try t.expectEqual(@as(f32, if (flip0) -1.0 / 16.0 else 1.0 / 16.0), v);
        try t.expectEqual(@as(u8, if (flip0) 4 else 11), mkv.unpackCode(&key, 4, j));
    }
    const s = try mkv.groupScale(4, &key);
    try t.expectApproxEqRel(1.0 / (16.0 * 0.9423404335975647), s, 1e-6);
    var out: [256]f32 = undefined;
    try l.decode(.key, 4, &key, &out);
    for (out, 0..) |v, i| try t.expectApproxEqAbs(@as(f32, if (i == 0) 1 else 0), v, 1e-6);
}

const theory_db = [_]f64{ 9.300292312352944, 14.615800961540838, 20.222303158509387, 26.012497711283572 };

fn roundTrip(l: *const mkv.Layout, role: mkv.Role, seed: u64, sd: f32, tokens: usize) !f64 {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    var sig: f64 = 0;
    var noise: f64 = 0;
    for (0..tokens) |k| {
        var src: [512]f16 = undefined;
        gaussRow(r, &src, sd);
        var dst: [328]u8 = undefined;
        const pos = mkv.sink_tokens + k;
        const n = l.slotBytes(role, pos);
        try l.encode(role, pos, &src, dst[0..n]);
        var again: [328]u8 = undefined;
        try l.encode(role, pos, &src, again[0..n]);
        try t.expectEqualSlices(u8, dst[0..n], again[0..n]);
        var out: [512]f32 = undefined;
        try l.decode(role, pos, dst[0..n], &out);
        var ref: [512]f32 = undefined;
        widen(&src, &ref);
        for (0..2) |g| {
            const a = ref[g * group ..][0..group];
            const b = out[g * group ..][0..group];
            if (role == .key) try t.expectApproxEqRel(@sqrt(energy(a)), @sqrt(energy(b)), 1e-5);
        }
        sig += energy(&ref);
        noise += errEnergy(&ref, &out);
    }
    return db(sig, noise);
}

test "ManifoldKV round-trip SNR meets the Lloyd-Max bound per width, at any input scale and seed" {
    var last = [2]f64{ 0, 0 };
    for (2..6) |b| {
        const bits: u8 = @intCast(b);
        for ([_]u64{ 1, 0xfeed }) |seed| {
            const opts: mkv.Options = .{ .head_dim = 512, .key_bits = bits, .value_bits = bits, .seed = seed };
            const l = try mkv.Layout.init(opts);
            for ([_]f32{ 0.01, 1, 300 }) |sd| {
                const k = try roundTrip(&l, .key, seed ^ b, sd, 48);
                const v = try roundTrip(&l, .value, seed ^ b, sd, 48);
                try t.expect(k > theory_db[b - 2] - 0.35 and k < theory_db[b - 2] + 0.5);
                try t.expect(v > theory_db[b - 2] - 0.35 and v < theory_db[b - 2] + 0.5);
                try t.expect(v >= k - 1e-3);
                if (sd == 1 and seed == 1) {
                    try t.expect(k > last[0] + 4.5 and v > last[1] + 4.5);
                    last = .{ k, v };
                }
            }
        }
    }
}

test "ManifoldKV codes are the nearest level to y/RMS and the value scale is the least-squares projection" {
    const l = try mkv.Layout.init(.{ .head_dim = 256, .key_bits = 3, .value_bits = 3 });
    var rng = std.Random.DefaultPrng.init(42);
    const r = rng.random();
    for (0..32) |_| {
        var src: [256]f16 = undefined;
        gaussRow(r, &src, 0.5);
        var key: [100]u8 = undefined;
        var value: [100]u8 = undefined;
        try l.encode(.key, 50, &src, &key);
        try l.encode(.value, 50, &src, &value);
        try t.expectEqualSlices(u8, key[0..96], value[0..96]);
        const sk = try mkv.groupScale(3, &key);
        const sv = try mkv.groupScale(3, &value);
        try t.expect(sv < sk and sv > 0.85 * sk);
        var y: [group]f32 = undefined;
        widen(&src, &y);
        l.rotate(&y);
        const rms = @sqrt(energy(&y) / group);
        var yq: f64 = 0;
        var qq: f64 = 0;
        for (y, 0..) |v, i| {
            const u = v / rms;
            var best: u8 = 0;
            for (0..8) |c| {
                if (@abs(u - mkv.level(3, @intCast(c))) < @abs(u - mkv.level(3, best))) best = @intCast(c);
            }
            var near_cut = false;
            for (mkv.positiveCuts(3)) |c| near_cut = near_cut or @abs(@abs(u) - c) < 1e-5;
            if (!near_cut) try t.expectEqual(best, mkv.unpackCode(&value, 3, i));
            const q: f64 = mkv.level(3, mkv.unpackCode(&value, 3, i));
            yq += @as(f64, v) * q;
            qq += q * q;
        }
        try t.expectApproxEqRel(yq / qq, sv, 1e-6);
        try t.expectApproxEqRel(@sqrt(energy(&y) / qq), sk, 1e-6);
    }
}

test "ManifoldKV rotation spreads a single outlier channel so its token still codes well" {
    var rng = std.Random.DefaultPrng.init(17);
    const r = rng.random();
    const l = try mkv.Layout.init(.{ .head_dim = 256, .key_bits = 4, .value_bits = 4 });
    var src: [256]f16 = undefined;
    gaussRow(r, &src, 0.5);
    src[37] = 200;
    var dst: [132]u8 = undefined;
    try l.encode(.value, 12, &src, &dst);
    var out: [256]f32 = undefined;
    try l.decode(.value, 12, &dst, &out);
    var ref: [256]f32 = undefined;
    widen(&src, &ref);
    try t.expect(db(energy(&ref), errEnergy(&ref, &out)) > 24);
    try t.expectApproxEqRel(@as(f32, 200), out[37], 0.01);
}

test "ManifoldKV sign flips come from the seed, are balanced and are their own inverse" {
    const a = mkv.signFlips(1);
    try t.expectEqualSlices(u64, &a, &mkv.signFlips(1));
    try t.expect(!std.mem.eql(u64, &a, &mkv.signFlips(2)));
    var ones: usize = 0;
    for (a) |w| ones += @popCount(w);
    try t.expect(ones > 96 and ones < 160);
    const l = try mkv.Layout.init(.{ .head_dim = 256, .seed = 1 });
    try t.expectEqualSlices(u64, &a, &l.flips);
    var ints: [group]f32 = undefined;
    for (&ints, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 17)) - 8);
    var x = ints;
    l.rotate(&x);
    l.unrotate(&x);
    try t.expectEqualSlices(f32, &ints, &x);
}

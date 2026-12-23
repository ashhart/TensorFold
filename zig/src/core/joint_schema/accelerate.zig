//! Metal and Accelerate share the bounded workspace and BF16 boundaries of the Clef-2 readout.
const std = @import("std");
const bf16 = @import("bf16_round");
const ref = @import("reference.zig");
const tensors = @import("tensors.zig");
const expf = @import("exp.zig").expf;
const Tensor = tensors.Tensor;
const Allocator = std.mem.Allocator;

extern "c" fn @"cblas_sgemm$NEWLAPACK"(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

const block = 256;

// CUDA block_sum_serial sums 256 strided lanes, then the 8 warp totals in order.
const Sum = struct {
    lanes: [256]f32 = @splat(0),

    fn add(s: *Sum, i: usize, x: f32) void {
        @setFloatMode(.strict);
        s.lanes[i % s.lanes.len] += x;
    }

    fn total(s: *Sum) f32 {
        @setFloatMode(.strict);
        var value: f32 = 0;
        for (0..8) |warp| {
            const row = s.lanes[warp * 32 ..][0..32];
            inline for (.{ 16, 8, 4, 2, 1 }) |d| {
                for (0..d) |i| row[i] += row[i + d];
            }
            value += row[0];
        }
        return value;
    }

    fn divisor(s: *Sum, eps: f32) f32 {
        return bf16.round32(@max(bf16.round32(@sqrt(s.total())), eps));
    }
};

inline fn narrow(x: f64) f32 {
    return @floatCast(x);
}

fn layerNorm(x: []const f64, norm: tensors.Norm, out: []f64) void {
    @setFloatMode(.strict);
    const width = norm.weight.dim(0);
    const n: f32 = @floatFromInt(width);
    for (0..x.len / width) |r| {
        const row = x[r * width ..][0..width];
        var sum: Sum = .{};
        for (row, 0..) |v, i| sum.add(i, narrow(v));
        const mean = sum.total() / n;
        var squares: Sum = .{};
        for (row, 0..) |v, i| {
            const d = narrow(v) - mean;
            squares.add(i, d * d);
        }
        const inv = 1 / @sqrt(squares.total() / n + 1e-5);
        for (row, out[r * width ..][0..width], 0..) |v, *dst, i| {
            const normalized = (narrow(v) - mean) * inv;
            dst.* = bf16.round32(normalized * narrow(ref.at(norm.weight, i)) + narrow(ref.at(norm.bias, i)));
        }
    }
}

extern "c" fn erff(x: f32) f32;

fn gelu(x: []f64) void {
    @setFloatMode(.strict);
    for (x) |*v| {
        const a = narrow(v.*);
        v.* = bf16.round32(0.5 * a * (1 + erff(a * 0.70710678118654752)));
    }
}

fn summary(routed: []const f64, field: []const f64, weights: []f64, out: []f64) void {
    @setFloatMode(.strict);
    const width = field.len;
    const root = @sqrt(@as(f32, @floatFromInt(width)));
    var high = -std.math.inf(f32);
    for (weights, 0..) |*w, j| {
        var dot: Sum = .{};
        for (routed[j * width ..][0..width], field, 0..) |x, y, i| dot.add(i, narrow(x) * narrow(y));
        const score = bf16.round32(bf16.round32(dot.total()) / root);
        w.* = score;
        high = @max(high, score);
    }
    var sum: Sum = .{};
    for (weights, 0..) |*w, j| {
        const p = expf(narrow(w.*) - high);
        sum.add(j, p);
        w.* = p;
    }
    const denom = sum.total();
    for (weights) |*w| w.* = bf16.round32(narrow(w.*) / denom);
    for (out, 0..) |*v, i| {
        var acc: f32 = 0;
        for (weights, 0..) |w, j| acc += bf16.round32(narrow(w) * narrow(routed[j * width + i]));
        v.* = bf16.round32(acc);
    }
}

// Only cosine rounds products of normalized BF16 components before accumulation.
fn similarity(x: []const f64, y: []const f64, global: ?[]const f64) f32 {
    @setFloatMode(.strict);
    var sx: Sum = .{};
    var sy: Sum = .{};
    for (x, y, 0..) |vx, vy, i| {
        const a = if (global) |g| bf16.round32(narrow(vx) + narrow(g[i])) else narrow(vx);
        sx.add(i, a * a);
        sy.add(i, narrow(vy) * narrow(vy));
    }
    const eps: f32 = if (global != null) 1e-12 else 1e-8;
    const dx = sx.divisor(eps);
    const dy = sy.divisor(eps);
    var dot: Sum = .{};
    for (x, y, 0..) |vx, vy, i| {
        const a = if (global) |g| bf16.round32(narrow(vx) + narrow(g[i])) else narrow(vx);
        const product = bf16.round32(a / dx) * bf16.round32(narrow(vy) / dy);
        dot.add(i, if (global != null) product else bf16.round32(product));
    }
    return bf16.round32(dot.total());
}

fn prior(q: []const f64, g: []const f64, lex: []const f64, scale: f32) f32 {
    return bf16.round32(scale * similarity(q, lex, g));
}

fn cosine(f: []const f64, o: []const f64) f32 {
    return similarity(f, o, null);
}

fn alignTerm(magnitude: u32, shift: i32, negative: bool) i32 {
    const t: i32 = @intCast(magnitude >> @as(u5, @intCast(@min(shift, 31))));
    return if (negative) -t else t;
}

// Opt-in clef_gb10_mma.metal only. Each BF16 product and the incoming FP32 accumulator share two guard bits.
fn mma(comptime width: usize, acc: f32, a: *const [width]f64, b: *const [width]f64) f32 {
    const bits: u32 = @bitCast(acc);
    const ea: i32 = @as(i32, @intCast((bits >> 23) & 255)) - 127;
    var special = ea == 128;
    var max_exp: i32 = @max(-126, ea);
    var powers: [width]i32 = undefined;
    var magnitudes: [width]u32 = undefined;
    var negative: [width]bool = undefined;
    for (a, b, 0..) |ax, bx, j| {
        const x: u32 = @bitCast(narrow(ax));
        const y: u32 = @bitCast(narrow(bx));
        const ex: i32 = @intCast((x >> 23) & 255);
        const ey: i32 = @intCast((y >> 23) & 255);
        special = special or ex == 255 or ey == 255;
        powers[j] = if (ex == 0 or ey == 0) -512 else ex + ey - 254;
        max_exp = @max(max_exp, powers[j]);
        magnitudes[j] = (128 | ((x >> 16) & 127)) * (128 | ((y >> 16) & 127));
        negative[j] = (x ^ y) >> 31 != 0;
    }
    if (special) {
        @setFloatMode(.strict);
        var value = acc;
        for (a, b) |ax, bx| value += narrow(ax) * narrow(bx);
        return value;
    }
    // A full tile of same-sign products plus the carry can exceed maxInt(i32).
    var sum: i64 = if (ea == -127) 0 else alignTerm(((bits & 0x7fffff) | 0x800000) << 2, max_exp - ea, bits >> 31 != 0);
    for (magnitudes, powers, negative) |m, p, neg| sum += alignTerm(m << 11, max_exp - p, neg);
    if (sum == 0) return 0;
    const v: u32 = @intCast(@abs(sum));
    const top: u5 = @intCast(31 - @clz(v));
    const frac = if (top >= 23) v >> (top - 23) else v << (23 - top);
    const exponent = max_exp + @as(i32, top) + 102;
    if (exponent <= 0) return 0;
    if (exponent >= 255) return if (sum < 0) -std.math.inf(f32) else std.math.inf(f32);
    const sign: u32 = @intFromBool(sum < 0);
    return @bitCast((sign << 31) | (@as(u32, @intCast(exponent)) << 23) | (frac & 0x7fffff));
}

// GB10 cuBLAS 130101, 32 MiB, 16 heads of width 64. Odd score strides can select algorithm 24, tile 15.
fn shortTile(queries: usize, keys: usize) bool {
    if (keys % 2 == 0) return false;
    return switch (queries) {
        2 => switch (keys) {
            1345...1535, 1633...1727, 1985...2111, 2177...2303, 2497...2591, 2625...6911, 7201...7775, 8065...8191 => true,
            else => false,
        },
        3 => switch (keys) {
            683...767, 1249...1275, 1281...1333, 1345...6089, 6145...6911, 7009...7295, 7393...7775 => true,
            else => false,
        },
        4 => switch (keys) {
            577...767, 1153...1163, 1185...1187, 1217...5183, 5281...6047, 6145...6527, 6625...6741, 6817...6911, 7681...7775 => true,
            else => false,
        },
        5 => switch (keys) {
            577...643, 673...703, 1153...5183, 5377...6047, 6145...6335, 6433...6449, 6465...6467, 6625...6719, 7681...7775 => true,
            else => false,
        },
        6 => switch (keys) {
            1089...5183, 5377...6047, 6241...6335, 7681...7775 => true,
            else => false,
        },
        7 => switch (keys) {
            1057...4415, 4609...5183, 5377...5767, 5857...6047, 7681...7775 => true,
            else => false,
        },
        8 => switch (keys) {
            1057...4319, 4609...5183, 5377...5567, 5665...5759, 5857...5951, 7681...7775 => true,
            else => false,
        },
        9 => switch (keys) {
            1053...4319, 4609...5183, 5377...5567, 5857...5951, 7681...7775 => true,
            else => false,
        },
        10 => switch (keys) {
            1025...4319, 4609...5183, 5377...5567, 6241...6271, 7681...7775 => true,
            else => false,
        },
        11 => switch (keys) {
            1025...3505, 3553...3659, 3745...4319, 4609...5183, 5377...5567, 6241...6319, 7681...7775 => true,
            else => false,
        },
        12 => switch (keys) {
            1025...3455, 3553...3639, 3745...3799, 3809, 3841...4319, 4609...5015, 5025...5029, 5089...5183, 5377...5567, 7681...7775 => true,
            else => false,
        },
        13 => switch (keys) {
            851...863, 1025...3455, 3841...4319, 4609...4991, 5089...5183, 5377...5567, 7681...7775 => true,
            else => false,
        },
        14 => switch (keys) {
            833...863, 993...3455, 3841...4319, 4609...4991, 5089...5119, 5473...5567, 5665...5759, 7681...7775 => true,
            else => false,
        },
        15 => switch (keys) {
            801...863, 993...3455, 3841...4319, 4609...4991, 5089...5183, 5473...5567, 5665...5759, 7681...7775 => true,
            else => false,
        },
        16 => switch (keys) {
            769...863, 993...2899, 2913...2915, 2977...3455, 3841...4319, 4609...4991, 5089...5183, 5473...5567, 5665...5759, 7681...7775 => true,
            else => false,
        },
        else => false,
    };
}

// GEMV lanes read adjacent values or every fourth value depending on vector length and alignment.
fn singletonDot(q: []const f64, key: []const f64, len: usize) ?f32 {
    @setFloatMode(.strict);
    if (len % 8 == 0) {
        if (len >= 488) return null;
    } else if (len % 2 == 0 and ((len >= 50 and len <= 90) or len >= 1426)) return null;
    const width: usize = if (len % 8 == 0) (if (len >= 208) 16 else 1) else switch (len) {
        1, 6, 10, 12, 14 => 4,
        2...5, 7, 9, 11, 13, 15 => 16,
        17...59 => 8,
        else => 1,
    };
    const lanes: usize = if (width == 1) 4 else 64 / width;
    var partial: [16]f32 = @splat(0);
    for (q, key, 0..) |x, y, i| {
        const lane = if (width == 1) i % 4 else i / width;
        partial[lane] = @mulAdd(f32, narrow(x), narrow(y), partial[lane]);
    }
    var gap = lanes / 2;
    while (gap != 0) : (gap /= 2) {
        for (0..gap) |i| partial[i] += partial[i + gap];
    }
    return partial[0];
}

fn queryKey(q: []const f64, key: []const f64, queries: usize, keys: usize) f32 {
    @setFloatMode(.strict);
    if (queries == 1 or keys == 1) {
        if (singletonDot(q, key, @max(queries, keys))) |dot| return dot;
    }
    var acc: f32 = 0;
    var d: usize = 0;
    if (shortTile(queries, keys)) {
        while (d < q.len) : (d += 8) acc = mma(8, acc, q[d..][0..8], key[d..][0..8]);
    } else {
        while (d < q.len) : (d += 16) acc = mma(16, acc, q[d..][0..16], key[d..][0..16]);
    }
    return acc;
}

fn contextValue(p: []const f64, v: []const f64, stride: usize, queries: usize) f32 {
    @setFloatMode(.strict);
    if (queries == 1) {
        var lanes: [32]f32 = @splat(0);
        const width: usize = if (p.len <= 128) 4 else if (p.len < 253) 1 else 64;
        const count: usize = if (p.len <= 128) 32 else if (p.len <= 640) 4 else 8;
        for (p, 0..) |x, i| {
            const lane = (i / width) % count;
            lanes[lane] = @mulAdd(f32, narrow(x), narrow(v[i * stride]), lanes[lane]);
        }
        inline for (.{ 16, 8, 4, 2, 1 }) |d| {
            for (0..d) |i| lanes[i] += lanes[i + d];
        }
        return lanes[0];
    }
    // Small batches partition keys into quarters, then sum each quarter in 128-element products.
    const width = if (queries <= 16) (p.len + 3) / 4 else p.len;
    const tile = if (queries <= 16) 128 else p.len;
    var sum: f32 = 0;
    var start: usize = 0;
    while (start < p.len) : (start += width) {
        var part: f32 = 0;
        var base = start;
        const end = @min(start + width, p.len);
        while (base < end) : (base += tile) {
            var acc: f32 = 0;
            for (base..@min(base + tile, end)) |i| acc = @mulAdd(f32, narrow(p[i]), narrow(v[i * stride]), acc);
            part += acc;
        }
        sum += part;
    }
    return sum;
}

fn strictDot(a: []const f64, b: []const f64, stride: usize) f32 {
    @setFloatMode(.strict);
    var acc: f32 = 0;
    for (a, 0..) |x, i| acc = @mulAdd(f32, narrow(x), narrow(b[i * stride]), acc);
    return acc;
}

fn attention(comptime gb10: bool, q: []const f64, k: []const f64, v: []const f64, stride: usize, queries: usize, p: []f64, out: []f64) void {
    @setFloatMode(.strict);
    const scale = narrow(1 / @sqrt(@as(f64, @floatFromInt(q.len))));
    var high = -std.math.inf(f32);
    for (p, 0..) |*x, j| {
        const key = k[j * stride ..][0..q.len];
        const s = (if (gb10) queryKey(q, key, queries, p.len) else strictDot(q, key, 1)) * scale;
        high = @max(high, s);
        x.* = s;
    }
    var sum: Sum = .{};
    for (p, 0..) |*x, j| {
        const weight = expf(narrow(x.*) - high);
        sum.add(j, weight);
        x.* = weight;
    }
    const denom = sum.total();
    for (p) |*x| x.* = narrow(x.*) / denom;
    for (out, 0..) |*x, d| x.* = bf16.round32(if (gb10) contextValue(p, v[d..], stride, queries) else strictDot(p, v[d..], stride));
}

fn mathFor(comptime gb10: bool) ref.DeviceMath {
    const Impl = struct {
        fn apply(q: []const f64, k: []const f64, v: []const f64, stride: usize, queries: usize, p: []f64, out: []f64) void {
            attention(gb10, q, k, v, stride, queries, p, out);
        }
    };
    return .{
        .layer_norm = layerNorm,
        .gelu = gelu,
        .attention = Impl.apply,
        .summary = summary,
        .prior = prior,
        .cosine = cosine,
    };
}
const strict_math = mathFor(false);
const gb10_math = mathFor(true);

test "Clef-2 strict head preserves a cancellation residual and the smallest BF16 subnormal" {
    const ones: [16]f64 = @splat(1);
    var x: [16]f64 = @splat(0);
    @memcpy(x[0..3], &[_]f64{ 1, -1, 0x1p-30 });
    try std.testing.expectEqual(@as(u32, 0x30800000), @as(u32, @bitCast(strictDot(&x, &ones, 1))));
    try std.testing.expectEqual(@as(f32, 0), queryKey(&x, &ones, 3, 300));
    x = @splat(0);
    x[0] = 0x1p-133;
    try std.testing.expectEqual(@as(u16, 1), bf16.bits(strictDot(&x, &ones, 1)));
    try std.testing.expectEqual(@as(f32, 0), queryKey(&x, &ones, 3, 300));
    const interleaved = [_]f64{ 1, 5, -1, 5, 0x1p-30, 5 };
    try std.testing.expectEqual(@as(f32, 0x1p-30), strictDot(ones[0..3], &interleaved, 2));
}

test "Clef-2 joint attention selects strict query-key arithmetic unless GB10 replay is requested" {
    const q: [64]f64 = @splat(1);
    var keys: [128]f64 = @splat(0);
    @memcpy(keys[0..3], &[_]f64{ 0x1p20, -0x1p20, 0x1p-6 });

    var p: [2]f64 = undefined;
    var out: [1]f64 = undefined;
    var v: [128]f64 = @splat(0);
    v[0] = 1;
    v[64] = -1;
    strict_math.attention(&q, &keys, &v, 64, 3, &p, &out);
    try std.testing.expect(out[0] > 0);
    gb10_math.attention(&q, &keys, &v, 64, 3, &p, &out);
    try std.testing.expectEqual(@as(f64, 0), out[0]);
}

test "Clef-2 device sums preserve lane, warp and block cancellation" {
    var sum: Sum = .{};
    sum.add(0, 0x1p26);
    sum.add(1, 2);
    sum.add(16, -0x1p26);
    sum.add(256, 1);
    try std.testing.expectEqual(@as(f32, 2), sum.total());
    sum = .{};
    sum.add(0, 2);
    sum.add(32, 0x1p26);
    sum.add(64, -0x1p26);
    sum.add(96, 1);
    try std.testing.expectEqual(@as(f32, 1), sum.total());
}

test "Clef-2 score alignment selects eight or sixteen product tiles and singleton GEMV" {
    const q: [64]f64 = @splat(1);
    var key: [64]f64 = @splat(0);
    key[0] = 0x1p27;
    key[4] = -0x1p27;
    key[8] = 1;
    for (2..8) |queries| {
        try std.testing.expectEqual(@as(f32, 0), queryKey(&q, &key, queries, 2048));
        try std.testing.expectEqual(@as(f32, 1), queryKey(&q, &key, queries, 2049));
        try std.testing.expectEqual(@as(f32, 0), queryKey(&q, &key, queries, 2050));
        try std.testing.expectEqual(@as(f32, 1), queryKey(&q, &key, queries, 2051));
    }
    try std.testing.expectEqual(@as(f32, 0), queryKey(&q, &key, 1, 1690));
    try std.testing.expectEqual(@as(f32, 1), queryKey(&q, &key, 1, 1691));
}

test "Clef-2 attention carries nonfinite products through 8 and 16 element tiles" {
    const q: [64]f64 = @splat(1);
    for ([_]usize{ 2048, 2049 }) |keys| {
        var key: [64]f64 = @splat(0);
        key[0] = std.math.nan(f64);
        try std.testing.expect(std.math.isNan(queryKey(&q, &key, 3, keys)));
        key[0] = -std.math.inf(f64);
        try std.testing.expectEqual(-std.math.inf(f32), queryKey(&q, &key, 3, keys));
        key[32] = std.math.inf(f64);
        try std.testing.expect(std.math.isNan(queryKey(&q, &key, 3, keys)));
    }
}

test "Clef-2 sixteen aligned BF16 products and carry preserve both signs" {
    const hi: [16]f64 = @splat(255.0 / 128.0);
    const lo: [16]f64 = @splat(-255.0 / 128.0);
    const expected: f32 = 16 * (255.0 / 128.0) * (255.0 / 128.0) + 255.0 / 128.0;
    try std.testing.expectEqual(expected, mma(16, 255.0 / 128.0, &hi, &hi));
    try std.testing.expectEqual(-expected, mma(16, -255.0 / 128.0, &hi, &lo));
}

test "Clef-2 attention retains guard bits and rounds each partition before cancellation" {
    const q: [64]f64 = @splat(1);
    var key: [64]f64 = @splat(0);
    key[0] = 1;
    @memset(key[16..32], 0x1p-25);
    try std.testing.expectEqual(@as(f32, 1 + 0x1p-21), queryKey(&q, &key, 3, 300));
    @memset(key[16..32], 0x1p-26);
    try std.testing.expectEqual(@as(f32, 1), queryKey(&q, &key, 3, 300));

    const p: [1024]f64 = @splat(0x1p-10);
    var v: [1024]f64 = @splat(0);
    v[0] = 0x1p26;
    v[128] = -0x1p26;
    v[129] = 2;
    try std.testing.expectEqual(@as(f32, 0), contextValue(&p, &v, 1, 3));
    try std.testing.expectEqual(@as(f32, 0x1p-9), contextValue(&p, &v, 1, 17));
}

/// Reuse the widened weight across blocks. Release the three FP32 arrays in reverse order and keep the result.
fn project(a: Allocator, x: []const f64, n: usize, w: Tensor, bias: ?Tensor, first: usize, out: usize) Allocator.Error![]f64 {
    const k = w.dim(1);
    const y = try a.alloc(f64, n * out);
    const wide = try a.alloc(f32, out * k);
    defer a.free(wide);
    const inputs = try a.alloc(f32, @min(n, block) * k);
    defer a.free(inputs);
    const outputs = try a.alloc(f32, @min(n, block) * out);
    defer a.free(outputs);
    const bytes = w.bytes[first * k * 2 ..];
    for (wide, 0..) |*v, i| v.* = bf16.value(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
    const ki: c_int = @intCast(k);
    const oi: c_int = @intCast(out);
    var start: usize = 0;
    while (start < n) : (start += block) {
        const rows = @min(n - start, block);
        for (inputs[0 .. rows * k], x[start * k ..][0 .. rows * k]) |*v, src| v.* = @floatCast(src);
        // CBLAS row-major, A normal, B transposed.
        @"cblas_sgemm$NEWLAPACK"(101, 111, 112, @intCast(rows), oi, ki, 1, inputs.ptr, ki, wide.ptr, ki, 0, outputs.ptr, oi);
        for (0..rows) |r| {
            const dst = y[(start + r) * out ..][0..out];
            for (dst, outputs[r * out ..][0..out], 0..) |*v, value, i| {
                const b: f32 = if (bias) |t| @floatCast(ref.at(t, first + i)) else 0;
                v.* = bf16.round32(value + b);
            }
        }
    }
    return y;
}

const Space = struct {
    record: usize,
    layer: usize,

    fn plan(h: usize, w: usize, rows: usize, q: usize, t: usize) Space {
        // FP32 weights, input and output. The largest projection is [4W,W] or its transpose.
        const gemm = (4 * w * w + block * 5 * w) * @sizeOf(f32);
        // FP64 record: hidden and normed, memory, pooled rows, queries, summaries, scorer.
        const persistent = (2 * rows + q + 3 * t + 3) * h + (rows + 4 * q + 9 * t + 1) * w + 3 * t;
        // One layer at a time. Softmax stores just one row of scores per attention.
        const evidence = (3 * rows + 10 * t) * w + rows;
        const decoder = (2 * rows + 16 * q) * w + rows + q;
        return .{
            .record = persistent * @sizeOf(f64) + gemm,
            .layer = @max(evidence, decoder) * @sizeOf(f64) + gemm,
        };
    }
};

/// Clef-2 admission, excluding the caller's hidden rows, mapped weights and logits.
pub fn scratchBytes(rows: usize, questions: usize, options: usize) usize {
    const size = Space.plan(2048, 1024, rows, questions, options);
    return size.record + size.layer;
}

/// One validated lane record, with row-major BF16 final-norm activations and lexical table.
pub fn forward(a: Allocator, w: *const tensors.Weights, hidden: []const u16, rec: ref.Record, table: ref.Table, out: []u16) !void {
    return projected(a, w, hidden, rec, table, out, null, false);
}

pub fn projected(a: Allocator, w: *const tensors.Weights, hidden: []const u16, rec: ref.Record, table: ref.Table, out: []u16, projector: ?ref.Projector, gb10: bool) !void {
    const h: usize = w.cfg.hidden_size;
    const width: usize = w.cfg.width;
    const rows = rec.ids.len;
    const q = rec.question_spans.len;
    const t = rec.option_spans.len;
    if (width > 1024 or h > 4 * width or w.cfg.feedforward != 4 * width) return error.UnknownDecisionShape;
    if (rows == 0 or rows > 16384 or q == 0 or q > 64 or t == 0 or t > 1024) return error.ReadoutTooLarge;
    if (hidden.len != rows * h or table.bytes.len / (2 * h) < table.rows or rec.question_types.len != q or rec.option_question.len != t or out.len != t) return error.InvalidReadout;
    var next: usize = 0;
    for (rec.question_spans, rec.question_types, 0..) |span, kind, i| {
        if (span[0] >= span[1] or span[1] > rows or kind > 2) return error.InvalidReadout;
        const begin = next;
        while (next < t and rec.option_question[next] == i) : (next += 1) {
            const s = rec.option_spans[next];
            if (s[0] >= s[1] or s[1] > rows) return error.InvalidReadout;
        }
        if (next == begin) return error.InvalidReadoutGroups;
    }
    if (next != t) return error.InvalidReadoutGroups;

    const size = Space.plan(h, width, rows, q, t);
    const buf = try a.alloc(f64, (size.record + size.layer) / @sizeOf(f64));
    defer a.free(buf);
    const bytes = std.mem.sliceAsBytes(buf);
    var record = std.heap.FixedBufferAllocator.init(bytes[0..size.record]);
    var layer = std.heap.FixedBufferAllocator.init(bytes[size.record..]);
    const c: ref.Ctx = .{ .a = record.allocator(), .mode = .bf16, .projection = project, .projector = projector, .layer_scratch = &layer, .device_math = if (gb10) &gb10_math else &strict_math };
    const x = try c.a.alloc(f64, hidden.len);
    for (x, hidden) |*dst, src| dst.* = bf16.value(src);
    const scores = try ref.logits(c, w, x, rec, table);
    for (out, scores) |*dst, src| dst.* = bf16.bits(@floatCast(src));
}

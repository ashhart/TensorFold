//! CPU FP64 oracle for the production row operators linked from mxfp4_ref_host.cpp.

// zig test mxfp4_ref_test.zig -j4 -lc -lm -cflags -std=c++17 -fno-fast-math -ffp-contract=off -- mxfp4_ref_host.cpp
const std = @import("std");
const t = std.testing;
const math = std.math;
const nan = math.nan(f32);
const inf = math.inf(f32);

const Route = extern struct {
    experts: u32 = 512,
    topk: u32 = 10,
    routed_scale: f32 = 3.16,
    bias_on_logits: u32 = 0,
};

const Wide = extern struct {
    D: u32,
    rows: u32,
    eps: f32,
    flags: u32,
    ww: [3]f32,
    rt: [3]f32,
    f1: [3]f32,
    f2: [3]f32,
};

const Tile = extern struct {
    expert: u32,
    start: u32,
    count: u32,
    reserved: u32,
};

extern fn nc_host_bf16(f32) u16;
extern fn nc_host_decode(u8, u8, *u16) f32;
extern fn nc_host_mx([*]const u16, [*]const u8, [*]const u8, usize, usize, bool) f32;
extern fn nc_host_tile([*]const u8, [*]const u8, usize, usize, usize, [*]u16) void;
extern fn nc_host_panel([*]const u8, u8, [*]u16) void;
extern fn nc_host_panel_rows([*]const Tile, usize, usize, usize) u32;
extern fn nc_host_group([*]const u32, u32, u32, *[4]u32) u32;
extern fn nc_host_mx_pair([*]const u16, [*]const u8, [*]const u8, bool, *[2]f32) void;
extern fn nc_host_dense([*]const u16, [*]const u16, ?[*]const u32, usize, usize) f32;
extern fn nc_host_dense_rows([*]const u16, [*]const u16, [*]f32, usize, usize, usize) void;
extern fn nc_host_relu(f32, f32) u16;
extern fn nc_host_relu_f32(f32, f32) f32;
extern fn nc_host_swiglu(u16, u16) u16;
extern fn nc_host_route([*]const f32, [*]const f32, [*]u32, [*]f32, Route) void;
extern fn nc_host_gather([*]const u16, [*]const u32, [*]u32, [*]u16, [*]Tile, usize, usize, usize) usize;
extern fn nc_host_combine([*]const u16, ?[*]const u32, [*]const f32, [*]u16, usize, usize, usize) void;
extern fn nc_host_rms([*]const u16, [*]const u16, [*]u16, usize, f32) void;
extern fn nc_host_wide([*]u16, ?[*]const u16, ?[*]const u16, [*]const u16, [*]u16, ?[*]const u16, ?[*]u16, Wide) void;

fn real(i: anytype) f64 {
    return @floatFromInt(i);
}

fn val(b: u16) f64 {
    return @as(f32, @bitCast(@as(u32, b) << 16));
}

// Round the binary64 significand at a BF16 unit, independently of the kernel's binary32 bit bias.
fn bf(x: f64) u16 {
    if (math.isNan(x)) return 0x7fc0;
    const sign: u16 = if (math.signbit(x)) 0x8000 else 0;
    const e: u16 = @intCast(@as(u64, @bitCast(@abs(x))) >> 52);
    if (e > 1150) return sign | 0x7f80;
    const bin = @max(e, 897);
    const unit: f64 = @bitCast(@as(u64, bin - 7) << 52);
    const scaled = @abs(x) / unit;
    const lower: u16 = @intFromFloat(scaled);
    const rem = scaled - real(lower);
    const up = rem > 0.5 or (rem == 0.5 and lower % 2 == 1);
    return sign | (((bin - 897) << 7) + lower + @as(u16, @intFromBool(up)));
}

fn decode(code: u8, exponent: u8) f64 {
    if (exponent == 255) return math.nan(f64);
    const magnitudes = [_]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const magnitude = magnitudes[code & 7] * math.ldexp(@as(f64, 1.0), @as(i32, exponent) - 127);
    return if (code & 8 == 0) magnitude else -magnitude;
}

test "all 4096 OCP E2M1 and E8M0 combinations, signed zeros, subnormals, overflow and NaNs" {
    for (0..256) |e| for (0..16) |code| {
        const want = decode(@intCast(code), @intCast(e));
        var stored: u16 = undefined;
        const got = nc_host_decode(@intCast(code), @intCast(e), &stored);
        if (math.isNan(want)) {
            try t.expect(math.isNan(got) and math.isNan(val(stored)));
        } else {
            const rounded: f32 = @floatCast(want);
            try t.expectEqual(@as(u32, @bitCast(rounded)), @as(u32, @bitCast(got)));
            try t.expectEqual(bf(want), stored);
        }
    };
}

test "WMMA fragments match every nibble at every scale in both halves of a block" {
    var codes: [17]u8 align(16) = undefined;
    for (codes[1..], 0..) |*p, i| p.* = @intCast(((2 * i + 1) % 16) * 16 + (2 * i) % 16);
    for (0..256) |e| {
        const scales = [_]u8{@intCast(e)};
        for ([_]usize{ 0, 16 }) |offset| {
            var fragment: [16]u16 = undefined;
            nc_host_tile(codes[1..], &scales, 0, 32, offset, &fragment);
            for (fragment, 0..) |raw, i| try t.expectEqual(bf(decode(@intCast(i), @intCast(e))), raw);
        }
    }
}

test "a full MXFP4 panel unpacks one unaligned K32 group with one scale, including NaN and overflow" {
    var codes: [17]u8 align(16) = undefined;
    for (codes[1..], 0..) |*p, i| p.* = @intCast((15 - i) * 16 + i);
    for (0..256) |e| {
        var panel: [32]u16 = undefined;
        nc_host_panel(codes[1..], @intCast(e), &panel);
        for (0..16) |i| {
            try t.expectEqual(bf(decode(@intCast(i), @intCast(e))), panel[2 * i]);
            try t.expectEqual(bf(decode(@intCast(15 - i), @intCast(e))), panel[2 * i + 1]);
        }
    }
}

test "BF16 round-to-nearest-even includes every halfway case and preserves NaNs" {
    for (0..65536) |high| {
        const raw: u32 = @intCast((high << 16) | 0x8000);
        const x: f32 = @bitCast(raw);
        try t.expectEqual(bf(x), nc_host_bf16(x));
    }
    for ([_]u32{ 0x7f800001, 0xffffffff, 0xff800001, 0x7fffffff }) |raw|
        try t.expect(math.isNan(val(nc_host_bf16(@bitCast(raw)))));
}

test "MXFP4 W1 and W2 use low nibble first, distinct block scales, unaligned rows and every tail" {
    var x_buf: [4097]u16 align(16) = undefined;
    const x = x_buf[1..];
    var code_buf: [4099]u8 align(16) = undefined;
    const packed_rows = code_buf[1..];
    var scales: [258]u8 = undefined;
    for (x, 0..) |*v, i| v.* = bf((real(i % 17) - 8) * 0.25);
    for (packed_rows, 0..) |*v, i| v.* = @truncate(53 * i + 19);
    for (&scales, 0..) |*v, i| v.* = @intCast(125 + (i * 3) % 5);
    for ([_]usize{ 1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 768, 4096 }) |k| {
        const n = 1;
        const row = packed_rows[(k + 1) / 2 ..];
        const exps = scales[(k + 31) / 32 ..];
        var want: f64 = 0;
        var fragment: [16]u16 = undefined;
        for (0..k) |i| {
            const code = if (i % 2 == 0) row[i / 2] & 15 else row[i / 2] >> 4;
            const weight = decode(code, exps[i / 32]);
            want += val(x[i]) * weight;
            if (i % 16 == 0 and k - i >= 16) nc_host_tile(packed_rows, &scales, n, k, i, &fragment);
            if (i < k / 16 * 16) try t.expectEqual(bf(weight), fragment[i % 16]);
        }
        inline for (.{ true, false }) |first|
            try t.expectEqual(want, @as(f64, nc_host_mx(x, packed_rows, &scales, n, k, first)));
    }
    x[0] = bf(131072);
    @memset(packed_rows[0..16], 0);
    packed_rows[0] = 2;
    scales[0] = 127;
    try t.expectEqual(@as(f32, 131072), nc_host_mx(x, packed_rows, &scales, 0, 32, true));
    scales[0] = 255;
    try t.expect(math.isNan(nc_host_mx(x, packed_rows, &scales, 0, 32, false)));
}

test "four-hit decode groups retain one owner in rank order across all five ballots" {
    var ids: [160]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    for ([_]usize{ 0, 31, 32, 63, 64, 79, 95, 96, 100, 127, 128, 159 }) |p| ids[p] = 511;
    for ([_]usize{ 9, 55, 74, 129, 158 }) |p| ids[p] = 400;
    for (1..ids.len + 1) |n| {
        var seen: [160]bool = @splat(false);
        for (ids[0..n], 0..) |id, p| {
            var group: [4]u32 = undefined;
            const size = nc_host_group(&ids, @intCast(n), @intCast(p), &group);
            if (seen[p]) {
                try t.expectEqual(0, size);
                continue;
            }
            var expected: usize = 0;
            for (p..n) |q| {
                if (ids[q] != id) continue;
                try t.expect(expected < size and !seen[q]);
                try t.expectEqual(q, group[expected]);
                seen[q] = true;
                expected += 1;
                if (expected == 4) break;
            }
            try t.expectEqual(expected, size);
        }
    }
}

test "two verify rows use the same FP32 order as separate expert projections" {
    var x: [8192]u16 = undefined;
    var codes: [2048]u8 = undefined;
    var scales: [128]u8 = undefined;
    for (&x, 0..) |*v, i| v.* = bf((real(i % 41) - 20) / 8);
    for (&codes, 0..) |*v, i| v.* = @truncate(71 * i + 161);
    for (&scales, 0..) |*v, i| v.* = @intCast(115 + i * 7 % 25);
    for ([_]usize{ 768, 4096 }) |k| {
        x[k] = bf(0x1p25);
        x[k + 64] = bf(-0x1p25);
        var acc: [2]f32 = undefined;
        nc_host_mx_pair(&x, &codes, &scales, k == 768, &acc);
        for (acc, 0..) |v, r| {
            const solo = nc_host_mx(x[r * k ..].ptr, &codes, &scales, 0, k, k == 768);
            try t.expectEqual(@as(u32, @bitCast(solo)), @as(u32, @bitCast(v)));
        }
    }
}

test "MXFP4 reductions pin the eight-lane W1 and wave32 W2 cancellation order" {
    // At 2^25 an FP32 accumulator loses a unit. W1 pairs lanes 0,1 first; W2 pairs 0,2 before 1.
    const k = 32 * 32;
    var x: [k]u16 = @splat(0);
    x[0] = bf(33554432);
    x[32] = bf(1);
    x[64] = bf(-33554432);
    const codes: [k / 2]u8 = @splat(0x22);
    const scales: [k / 32]u8 = @splat(127);
    try t.expectEqual(@as(f32, 0), nc_host_mx(&x, &codes, &scales, 0, k, true));
    try t.expectEqual(@as(f32, 1), nc_host_mx(&x, &codes, &scales, 0, k, false));
}

fn sigmoid(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn checkRoute(logits: *const [512]f32, bias: *const [512]f32, a: Route) !void {
    var ids: [11]u32 = @splat(0xffffffff);
    var weights: [11]f32 = @splat(-1);
    nc_host_route(logits, bias, &ids, &weights, a);
    var seen: [512]bool = @splat(false);
    var scores: [10]f64 = undefined;
    var sum: f64 = 0;
    for (0..10) |rank| {
        var best: ?usize = null;
        var high: f64 = -math.inf(f64);
        for (0..a.experts) |i| {
            if (seen[i]) continue;
            const base = if (a.bias_on_logits != 0) @as(f64, logits[i]) else sigmoid(logits[i]);
            const key = base + bias[i];
            const ordered = if (math.isNan(key)) math.inf(f64) else key;
            if (best == null or ordered > high) {
                best = i;
                high = ordered;
            }
        }
        const id = best.?;
        try t.expectEqual(id, @as(usize, ids[rank]));
        seen[id] = true;
        scores[rank] = sigmoid(logits[id]);
        sum += scores[rank];
    }
    const scale = if (sum > 0) a.routed_scale / sum else 0;
    for (0..10) |i| {
        const want = scores[i] * scale;
        if (math.isNan(want)) {
            try t.expect(math.isNan(weights[i]));
        } else {
            try t.expectApproxEqAbs(want, @as(f64, weights[i]), 2e-7);
        }
    }
    try t.expectEqual(@as(u32, 0xffffffff), ids[10]);
    try t.expectEqual(@as(f32, -1), weights[10]);
}

test "router ranks 512 scores by bias then low id, but normalizes the unmodified sigmoid" {
    var logits: [512]f32 = @splat(0);
    var bias: [512]f32 = @splat(0);
    try checkRoute(&logits, &bias, .{});
    for (&logits, &bias, 0..) |*l, *b, i| {
        l.* = @floatCast((real(i % 23) - 11.0) / 4.0);
        b.* = @floatCast(real((i * 7) % 19) / 32.0);
    }
    bias[511] = 100;
    try checkRoute(&logits, &bias, .{});
    try checkRoute(&logits, &bias, .{ .bias_on_logits = 1 });
}

test "router NaN keys rank first, all-NaN and negative-infinity rows return ten distinct valid ids" {
    var logits: [512]f32 = @splat(nan);
    var bias: [512]f32 = @splat(0);
    try checkRoute(&logits, &bias, .{});
    @memset(&logits, -inf);
    try checkRoute(&logits, &bias, .{});
    @memset(&bias, -inf);
    try checkRoute(&logits, &bias, .{ .experts = 33 });
    @memset(&bias, 0);
    logits[511] = nan;
    logits[65] = inf;
    logits[40] = -0.0;
    bias[64] = nan;
    try checkRoute(&logits, &bias, .{});
}

test "checkpoint W1 squares a BF16-rounded tanh clamp, separately from BF16 SwiGLU" {
    for ([_]f32{ -inf, -32, -0.5, -0.0, 0.25, 1.25, 4, 7, 16, 33, 100000, inf, nan }) |x| {
        const c = if (x > 0) val(bf(16.0 * math.tanh(@as(f64, x) / 16.0))) else 0;
        try t.expectEqual(bf(c * c), nc_host_relu(x, 16));
        try t.expectEqual(c * c, @as(f64, nc_host_relu_f32(x, 16)));
        try t.expectEqual(bf(x), nc_host_relu(x, 0));
        if (!math.isNan(x)) try t.expectEqual(x, nc_host_relu_f32(x, 0));
    }
    for ([_]f64{ -7.5, -2, -0.125, 0, 1.25, 2.5, 33, 131072 }) |g| {
        const gate = bf(g);
        const up = bf(-3.125);
        const silu = val(bf(val(gate) * sigmoid(val(gate))));
        try t.expectEqual(bf(silu * val(up)), nc_host_swiglu(gate, up));
    }
}

test "expert buckets keep stable pair order, partial 16-row tiles, invalid ids and coalesced gather tails" {
    const rows = 17;
    const topk = 10;
    const pairs = rows * topk;
    var ids: [pairs]u32 = undefined;
    for (0..rows) |r| {
        ids[r * topk] = 511;
        ids[r * topk + 1] = if (r < 16) 0 else 31;
        ids[r * topk + 2] = if (r < 15) 32 else 33;
        for (3..topk) |j| ids[r * topk + j] = @intCast(64 + r * 7 + j);
    }
    ids[79] = 0xffffffff;
    var x: [rows * 768]u16 = undefined;
    for (&x, 0..) |*v, i| v.* = @intCast(i + 1);
    for ([_]usize{ 35, 768 }) |width| {
        var sorted: [pairs * 768]u16 = @splat(0xbeef);
        var where: [pairs]u32 = @splat(0);
        var tiles: [512 + (pairs + 15) / 16]Tile = undefined;
        const n = nc_host_gather(&x, &ids, &where, &sorted, &tiles, rows, topk, width);
        var next: usize = 0;
        var tile: usize = 0;
        for (0..512) |e| {
            const first = next;
            for (ids, 0..) |id, p| {
                if (id != e) continue;
                try t.expectEqual(next, where[p]);
                try t.expectEqualSlices(u16, x[p / topk * width ..][0..width], sorted[next * width ..][0..width]);
                next += 1;
            }
            var start = first;
            while (start < next) : (start += 16) {
                try t.expect(tile < n);
                try t.expectEqual(e, tiles[tile].expert);
                try t.expectEqual(start, tiles[tile].start);
                try t.expectEqual(@min(next - start, 16), tiles[tile].count);
                tile += 1;
            }
        }
        try t.expectEqual(tile, n);
        try t.expectEqual(@as(usize, pairs - 1), next);
        try t.expectEqual(@as(u32, 0xffffffff), where[79]);
        try t.expectEqual(@as(u16, 0xbeef), sorted[next * width]);
    }
}

test "MXFP4 pairs only contiguous full tiles, relative to each expert's first tile" {
    const ids = [_]u32{ 0, 1, 1, 1, 1, 1, 8, 8, 9 };
    const want = [_]u32{ 16, 32, 0, 32, 0, 16, 16, 1, 16 };
    var tiles: [ids.len]Tile = undefined;
    var start: u32 = 0;
    for (&tiles, ids, 0..) |*tile, id, i| {
        tile.* = .{ .expert = id, .start = start, .count = if (i == 7) 1 else 16, .reserved = 0 };
        start += tile.count;
    }
    for (want, 0..) |rows, i| try t.expectEqual(rows, nc_host_panel_rows(&tiles, tiles.len, i, start));
    tiles[2].start += 1;
    for (1..3) |i| try t.expectEqual(16, nc_host_panel_rows(&tiles, tiles.len, i, start));
    try t.expectEqual(16, nc_host_panel_rows(&tiles, tiles.len, 3, 79));
}

test "weighted MoE combine respects original top-10 order and inverse gather before rounding" {
    const dim = 768;
    var values: [20 * dim]u16 = undefined;
    var weights: [20]f32 = undefined;
    var where: [20]u32 = undefined;
    var out: [dim]u16 = undefined;
    for (&values, 0..) |*v, i| v.* = bf(real(i % 35) - 17);
    for (&weights, &where, 0..) |*w, *p, i| {
        w.* = @floatCast(real(1 + i % 10) / 32.0);
        p.* = @intCast((i * 7 + 1) % 20);
    }
    where[12] = 0xffffffff;
    inline for (.{ false, true }) |gathered| {
        nc_host_combine(&values, if (gathered) &where else null, &weights, &out, 1, dim, 10);
        for (out, 0..) |got, d| {
            var want: f64 = 0;
            for (10..20) |p| {
                const pos = if (gathered) where[p] else p;
                if (pos != 0xffffffff) want += weights[p] * val(values[pos * dim + d]);
            }
            try t.expectEqual(bf(want), got);
        }
    }
}

fn checkNorm(x: []const u16, w: []const u16, out: []const u16, eps: f64) !void {
    var total: f64 = 0;
    for (x) |v| total += val(v) * val(v);
    const inv = 1.0 / @sqrt(total / real(x.len) + eps);
    for (x, w, out) |v, weight, y| try t.expectEqual(bf(val(v) * inv * val(weight)), y);
}

test "RMSNorm uses FP32 variance and epsilon before inverse square root" {
    var x: [3072]u16 = undefined;
    var w: [3072]u16 = undefined;
    var y: [3072]u16 = undefined;
    for (&x, &w, 0..) |*v, *weight, i| {
        v.* = bf((real(i % 31) - 15) / 128.0);
        weight.* = bf((real(i % 11) + 1) / 8.0);
    }
    const eps: f32 = 1e-5;
    for ([_]usize{ 1, 37, 768, 3072 }) |d| {
        nc_host_rms(&x, &w, &y, d, eps);
        try checkNorm(x[0..d], w[0..d], y[0..d], eps);
    }
    x[3031] = bf(nan);
    nc_host_rms(&x, &w, &y, x.len, eps);
    for (y) |v| try t.expect(math.isNan(val(v)));
}

test "three wide streams apply rounded extra update, retention, two ordered reads and RMSNorm" {
    const a = Wide{
        .D = 3072,
        .rows = 2,
        .eps = 1e-5,
        .flags = 3,
        .ww = .{ 0.25, 0.75, 0.5 },
        .rt = .{ 0.9375, 1, 0.90625 },
        .f1 = .{ 0.125, 0.5, 0.375 },
        .f2 = .{ 0.75, 0.1875, 0.0625 },
    };
    const size = a.rows * a.D;
    var s: [3 * size]u16 = undefined;
    var u: [size]u16 = undefined;
    var e: [size]u16 = undefined;
    var w: [a.D]u16 = undefined;
    var y1: [size]u16 = undefined;
    var y2: [size]u16 = undefined;
    for (&s, 0..) |*v, i| v.* = bf((real(i % 31) - 15.0) / 8);
    for (&w, 0..) |*v, i| v.* = bf(1 + real(i % 3) / 8.0);
    for (&u, &e, 0..) |*v, *extra, i| {
        v.* = bf(real(i % 17) / 8.0 - 1);
        extra.* = bf(real(i % 9) / 1024.0);
    }
    const old = s;
    nc_host_wide(&s, &u, &e, &w, &y1, &w, &y2, a);
    for (0..a.rows) |r| {
        var m1: [a.D]u16 = undefined;
        var m2: [a.D]u16 = undefined;
        const base = r * a.D;
        for (0..a.D) |d| {
            const update = val(bf(val(u[base + d]) + val(e[base + d])));
            var one: f64 = 0;
            var two: f64 = 0;
            for (0..3) |j| {
                const idx = base * 3 + j * a.D + d;
                const want = bf(val(old[idx]) * a.rt[j] + update * a.ww[j]);
                try t.expectEqual(want, s[idx]);
                one += a.f1[j] * val(want);
                two += a.f2[j] * val(want);
            }
            m1[d] = bf(one);
            m2[d] = bf(two);
        }
        try checkNorm(&m1, &w, y1[base..][0..a.D], a.eps);
        try checkNorm(&m2, &w, y2[base..][0..a.D], a.eps);
    }
    const after = s;
    const expected = y1;
    var read_only = a;
    read_only.flags = 0;
    nc_host_wide(&s, null, null, &w, &y1, null, null, read_only);
    try t.expectEqualSlices(u16, &expected, &y1);
    try t.expectEqualSlices(u16, &after, &s);
}

test "wide write without an extra update covers a partial pack after the first 256 threads" {
    const a = Wide{
        .D = 2053,
        .rows = 1,
        .eps = 1e-5,
        .flags = 0,
        .ww = .{ 0.25, 0.75, 0.5 },
        .rt = .{ 1, 0.984375, 0.9375 },
        .f1 = .{ 0.5, 0.25, 0.25 },
        .f2 = @splat(0),
    };
    var streams: [3 * a.D + 1]u16 = @splat(bf(1));
    var u: [a.D]u16 = undefined;
    var mix: [a.D]u16 = undefined;
    const weights: [a.D]u16 = @splat(bf(1));
    var out: [a.D + 1]u16 = @splat(0xbeef);
    for (&u, 0..) |*v, i| v.* = bf((real(i % 9) - 4.0) / 8.0);
    nc_host_wide(&streams, &u, null, &weights, &out, null, null, a);
    for (u, 0..) |v, d| {
        var m: f64 = 0;
        for (0..3) |j| {
            const want = bf(a.rt[j] + val(v) * a.ww[j]);
            try t.expectEqual(want, streams[j * a.D + d]);
            m += a.f1[j] * val(want);
        }
        mix[d] = bf(m);
    }
    try checkNorm(&mix, &weights, out[0..a.D], a.eps);
    try t.expectEqual(bf(1), streams[3 * a.D]);
    try t.expectEqual(@as(u16, 0xbeef), out[a.D]);
}

test "BF16 shared-weight decode preserves each row for 1 to 16 rows including non-tile K and stride" {
    const stride = 3081;
    var x: [16 * stride]u16 = undefined;
    var w: [3072]u16 = undefined;
    for (&x, 0..) |*v, i| v.* = bf((real(i % 27) - 13) / 8.0);
    for (&w, 0..) |*v, i| v.* = bf((real(i % 19) - 9) / 16.0);
    for ([_]usize{ 17, 768, 1025, 3072 }) |k| {
        for (1..17) |rows| {
            var result: [17]f32 = @splat(-inf);
            nc_host_dense_rows(&x, &w, &result, k, stride, rows);
            for (0..rows) |r| {
                var want: f64 = 0;
                for (0..k) |i| want += val(x[r * stride + i]) * val(w[i]);
                try t.expectEqual(want, @as(f64, result[r]));
                try t.expectEqual(result[r], nc_host_dense(x[r * stride ..].ptr, &w, null, 0, k));
            }
            try t.expectEqual(-inf, result[rows]);
        }
    }
}

test "sixteen BF16 verify rows keep the ordered FP32 chain across a fourth K stripe" {
    const stride = 4097;
    var x: [16 * stride]u16 = undefined;
    const w: [4096]u16 = @splat(bf(1));
    for ([_]usize{ 768, 1536, 3072, 4096 }) |k| {
        const stripe: usize = if (k <= 768) 64 else 256;
        @memset(&x, 0);
        for (0..16) |r| {
            const row = x[r * stride ..];
            row[2 * stripe] = bf(33554432);
            row[3 * stripe] = bf(1);
            row[4 * stripe] = bf(-33554432);
            row[5 * stripe] = bf(real(r + 1));
        }
        for (1..17) |rows| {
            var result: [17]f32 = @splat(-inf);
            nc_host_dense_rows(&x, &w, &result, k, stride, rows);
            for (0..rows) |r| try t.expectEqual(real(r + 1), @as(f64, result[r]));
            try t.expectEqual(-inf, result[rows]);
        }
    }
}

test "dense FFN and remapped ASCII shortlist retain full-range BF16 inputs and FP32 logits" {
    var xb: [12289]u16 align(16) = undefined;
    const x = xb[1..];
    var wb: [3 * 12288 + 1]u16 align(16) = undefined;
    const w = wb[1..];
    const lut = [_]u32{ 2, 0, 1 };
    for (x, 0..) |*v, i| v.* = bf((real(i % 19) - 9) / 8.0);
    for (w, 0..) |*v, i| v.* = bf((real(i % 23) - 11) / 16.0);
    for ([_]usize{ 15, 16, 17, 768, 3072, 12288 }) |k| {
        for (lut, 0..) |id, n| {
            var want: f64 = 0;
            for (0..k) |i| want += val(x[i]) * val(w[id * k + i]);
            const full = nc_host_dense(x, w, null, id, k);
            try t.expectEqual(want, @as(f64, full));
            try t.expectEqual(full, nc_host_dense(x, w, &lut, n, k));
        }
    }
    @memset(x, bf(1));
    @memset(w, bf(0));
    x[0] = bf(1048576);
    x[1] = bf(1);
    x[2] = bf(-1048576);
    @memset(w[0..3], bf(1));
    try t.expectEqual(@as(f32, 1), nc_host_dense(x, w, null, 0, 3072));
    w[2] = 0;
    try t.expectEqual(@as(f32, 1048577), nc_host_dense(x, w, null, 0, 3072));
}

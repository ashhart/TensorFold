//! Seeded numeric contracts: NaN-safe top-k, BF16 ties-to-even against `bf16_round`, checked shape offsets.
const std = @import("std");
const prop = @import("root.zig");
const bf16_round = @import("bf16_round");
const t = std.testing;

/// The index a selector returns for an empty slot: every candidate was NaN, as `bf16_topk.invalid_token`.
pub const no_index: u32 = std.math.maxInt(u32);

// NaN ranks below -Inf, -0.0 ties +0.0, and an exact tie goes to the lower index.
fn before(xs: []const f32, a: u32, b: u32) bool {
    const an = std.math.isNan(xs[a]);
    const bn = std.math.isNan(xs[b]);
    if (an != bn) return bn;
    if (!an and xs[a] != xs[b]) return xs[a] > xs[b];
    return a < b;
}

pub fn argmax(xs: []const f32) u32 {
    var best = no_index;
    for (xs, 0..) |x, i| {
        if (std.math.isNan(x)) continue;
        if (best == no_index or x > xs[best]) best = @intCast(i);
    }
    return best;
}

/// Fills `out` with the best non-NaN indices in rank order and `no_index` past them; returns how many it found.
pub fn topK(xs: []const f32, out: []u32) usize {
    if (out.len == 0) return 0;
    var count: usize = 0;
    for (xs, 0..) |x, i| {
        if (std.math.isNan(x)) continue;
        const id: u32 = @intCast(i);
        if (count == out.len and !before(xs, id, out[out.len - 1])) continue;
        var at = @min(count, out.len - 1);
        while (at > 0 and before(xs, id, out[at - 1])) : (at -= 1) out[at] = out[at - 1];
        out[at] = id;
        count = @min(count + 1, out.len);
    }
    @memset(out[count..], no_index);
    return count;
}

const max_len = 64;

// The oracle's order by a total-order key, independent of `before`: NaN keys 0, below -Inf's.
fn orderKey(x: f32) u32 {
    if (std.math.isNan(x)) return 0;
    const u: u32 = @bitCast(if (x == 0) 0.0 else x);
    return if (u >> 31 == 1) ~u else u | 0x8000_0000;
}

fn oracleBefore(xs: []const f32, a: u32, b: u32) bool {
    const ka = orderKey(xs[a]);
    const kb = orderKey(xs[b]);
    return ka > kb or (ka == kb and a < b);
}

const Selector = struct {
    all_nan_rows: *usize,
    ties: *usize,

    pub fn run(self: Selector, rng: *prop.Rng, _: usize) !void {
        var xs: [max_len]f32 = undefined;
        const n = rng.range(usize, 1, max_len);
        const v = xs[0..n];
        for (v) |*x| x.* = prop.genF32Edge(rng);
        if (rng.boolChance(1, 8)) {
            const nans = [_]u32{ 0x7fc0_0000, 0xffc0_0000, 0x7f80_0001, 0x7fff_ffff };
            for (v) |*x| x.* = @bitCast(nans[rng.range(usize, 0, nans.len - 1)]);
        }
        for (0..rng.range(usize, 0, n / 2)) |_| v[rng.range(usize, 0, n - 1)] = v[rng.range(usize, 0, n - 1)];
        var order: [max_len]u32 = undefined;
        for (order[0..n], 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(u32, order[0..n], @as([]const f32, v), oracleBefore);
        var finite: usize = 0;
        for (v) |x| finite += @intFromBool(!std.math.isNan(x));
        const k = rng.range(usize, 1, @min(n, 16));
        var got: [16]u32 = undefined;
        var got_again: [16]u32 = undefined;
        const count = topK(v, got[0..k]);
        try t.expectEqual(@as(usize, 0), topK(v, got_again[0..0]));
        try t.expectEqual(count, topK(v, got_again[0..k]));
        try t.expectEqualSlices(u32, got[0..k], got_again[0..k]);
        try t.expectEqual(@min(k, finite), count);
        try t.expectEqualSlices(u32, order[0..count], got[0..count]);
        for (got[count..k]) |id| try t.expectEqual(no_index, id);
        for (got[0..count]) |id| try t.expect(!std.math.isNan(v[id]));
        const best = argmax(v);
        if (finite == 0) {
            try t.expectEqual(no_index, best);
            self.all_nan_rows.* += 1;
        } else {
            try t.expectEqual(got[0], best);
            for (v, 0..) |x, i| if (x == v[best] and i < best) return error.TieNotLowestIndex;
            for (v[best + 1 ..]) |x| self.ties.* += @intFromBool(x == v[best]);
        }
    }
};

test "prop numeric: 256 seeded edge vectors pick no NaN, break ties low and report all-NaN rows" {
    var all_nan_rows: usize = 0;
    var ties: usize = 0;
    try prop.check(.{}, Selector{ .all_nan_rows = &all_nan_rows, .ties = &ties });
    try t.expect(all_nan_rows > 0 and ties > 0);
    const fixed = [_]f32{ std.math.nan(f32), -std.math.inf(f32), -0.0, 0.0, std.math.inf(f32), std.math.inf(f32) };
    try t.expectEqual(@as(u32, 4), argmax(&fixed));
    try t.expectEqual(@as(u32, 2), argmax(fixed[0..4]));
    try t.expectEqual(@as(u32, 1), argmax(fixed[0..2]));
    try t.expectEqual(no_index, argmax(fixed[0..1]));
}

test "prop numeric: topK with zero output capacity returns 0 for empty, finite, NaN and Inf input" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const inputs = [_][]const f32{ &.{}, &.{1.0}, &.{ 1.0, -2.5, 0.0, -0.0 }, &.{ nan, -nan }, &.{ inf, -inf, nan, 3.0 } };
    var none: [0]u32 = .{};
    for (inputs) |xs| try t.expectEqual(@as(usize, 0), topK(xs, &none));
    var one: [1]u32 = undefined;
    try t.expectEqual(@as(usize, 1), topK(inputs[4], &one));
    try t.expectEqual(@as(u32, 0), one[0]);
}

// Reference ties-to-even split into high and low halves, written apart from `bf16_round.bits`' add-and-shift.
fn rneBits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    const hi: u16 = @truncate(u >> 16);
    if (std.math.isNan(v)) return hi | 0x40;
    const lo: u16 = @truncate(u);
    const up = lo > 0x8000 or (lo == 0x8000 and hi & 1 == 1);
    return hi + @intFromBool(up);
}

fn expectRounding(v: f32) !void {
    const got = bf16_round.bits(v);
    try t.expectEqual(rneBits(v), got);
    try t.expectEqual(std.math.signbit(v), got & 0x8000 != 0);
    if (std.math.isNan(v)) return t.expect(std.math.isNan(bf16_round.value(got)));
    const wide: f32 = @floatCast(bf16_round.bf16(v));
    try t.expectEqual(@as(u32, @bitCast(wide)), @as(u32, @bitCast(bf16_round.value(got))));
    try t.expectEqual(@as(u32, @bitCast(bf16_round.value(got))), @as(u32, @bitCast(bf16_round.round32(v))));
}

test "prop numeric: BF16 rounding is ties-to-even at every exponent and keeps 2^-30, -22.627417 and -0.0" {
    const mantissas = [_]u16{ 0x00, 0x01, 0x7e, 0x7f };
    for (0..2) |sign| for (0..255) |exp| for (mantissas) |m| for ([_]u16{ 0x7fff, 0x8000, 0x8001 }) |lo| {
        const hi: u16 = @intCast((sign << 15) | (exp << 7) | m);
        const v: f32 = @bitCast((@as(u32, hi) << 16) | lo);
        try expectRounding(v);
        const want = if (lo == 0x7fff or (lo == 0x8000 and hi & 1 == 0)) hi else hi + 1;
        try t.expectEqual(want, bf16_round.bits(v));
    };
    var rng = prop.Rng.init((prop.Config{}).seed);
    for (0..4096) |_| try expectRounding(prop.genF32Edge(&rng));
    for (0..1024) |_| {
        const h = prop.genBf16Bits(&rng);
        if (!std.math.isNan(bf16_round.value(h))) try t.expectEqual(h, bf16_round.bits(bf16_round.value(h)));
    }
    const p: f32 = 0x1p-30;
    try t.expectEqual(@as(u32, 0x3080_0000), @as(u32, @bitCast(p)));
    try t.expectEqual(@as(u16, 0x3080), bf16_round.bits(p));
    try t.expectEqual(p, bf16_round.round32(p));
    try t.expectEqual(@as(u16, 0), @as(u16, @bitCast(@as(f16, @floatCast(p)))));
    const clip: f32 = -22.627417;
    try t.expectEqual(@as(u16, 0xc1b5), bf16_round.bits(clip));
    try t.expectEqual(@as(f32, -22.625), bf16_round.round32(clip));
    try t.expectEqual(@as(u16, 0xcda8), @as(u16, @bitCast(@as(f16, @floatCast(clip)))));
    try t.expectEqual(@as(u16, 0x8000), bf16_round.bits(-0.0));
    try t.expectEqual(@as(u16, 0x8000), bf16_round.bits(@bitCast(@as(u32, 0x8000_0001))));
    try t.expectEqual(@as(u16, 0x7f80), bf16_round.bits(@bitCast(@as(u32, 0x7f7f_8000))));
    try t.expectEqual(@as(u16, 0x7f7e), bf16_round.bits(@bitCast(@as(u32, 0x7f7e_8000))));
}

pub const Shape = struct { rows: usize, cols: usize, head_dim: usize, stride: usize, elem_bytes: usize };
pub const row_align = 16;

/// Byte length of a row-major `[rows][stride]` buffer whose rows hold `cols * head_dim` elements without overlap.
pub fn checkedBytes(s: Shape) error{ Overflow, BadShape, Misaligned }!usize {
    if (s.rows == 0 or s.cols == 0 or s.head_dim == 0 or s.elem_bytes == 0) return error.BadShape;
    const row_elems = try std.math.mul(usize, s.cols, s.head_dim);
    if (s.stride < row_elems) return error.BadShape;
    const head_bytes = try std.math.mul(usize, s.head_dim, s.elem_bytes);
    const row_bytes = try std.math.mul(usize, s.stride, s.elem_bytes);
    if (head_bytes % row_align != 0 or row_bytes % row_align != 0) return error.Misaligned;
    return std.math.mul(usize, s.rows, row_bytes);
}

pub fn offset(s: Shape, r: usize, c: usize, d: usize) error{Overflow}!usize {
    const elem = try std.math.add(usize, try std.math.mul(usize, r, s.stride), try std.math.mul(usize, c, s.head_dim));
    return std.math.mul(usize, try std.math.add(usize, elem, d), s.elem_bytes);
}

fn genDim(rng: *prop.Rng) usize {
    return if (rng.boolChance(1, 4)) prop.genInt(usize, rng) else rng.range(usize, 1, 512);
}

const ShapeContract = struct {
    valid: *usize,
    overflow: *usize,

    pub fn run(self: ShapeContract, rng: *prop.Rng, _: usize) !void {
        const elem_sizes = [_]usize{ 1, 2, 4, 8 };
        var s: Shape = .{
            .rows = genDim(rng),
            .cols = genDim(rng),
            .head_dim = 16 * rng.range(usize, 1, 16),
            .stride = 0,
            .elem_bytes = elem_sizes[rng.range(usize, 0, 3)],
        };
        if (rng.boolChance(1, 8)) s.head_dim = prop.genInt(usize, rng);
        const max: u256 = std.math.maxInt(usize);
        const row_elems: u256 = @as(u256, s.cols) * s.head_dim;
        const padded = row_elems + 16 * rng.range(usize, 0, 4);
        s.stride = if (rng.boolChance(1, 8)) prop.genInt(usize, rng) else @intCast(@min(padded, max));
        const head_bytes: u256 = @as(u256, s.head_dim) * s.elem_bytes;
        const row_bytes: u256 = @as(u256, s.stride) * s.elem_bytes;
        const wide: u256 = s.rows * row_bytes;
        const total = checkedBytes(s) catch |err| {
            const fits = row_elems <= max and head_bytes <= max and row_bytes <= max and wide <= max;
            switch (err) {
                error.Overflow => try t.expect(!fits),
                error.BadShape => try t.expect(s.rows == 0 or s.cols == 0 or s.head_dim == 0 or s.stride < row_elems),
                error.Misaligned => try t.expect(head_bytes % row_align != 0 or row_bytes % row_align != 0),
            }
            self.overflow.* += @intFromBool(err == error.Overflow);
            return;
        };
        self.valid.* += 1;
        try t.expectEqual(wide, @as(u256, total));
        const last = try offset(s, s.rows - 1, s.cols - 1, s.head_dim - 1);
        try t.expectEqual(total - (s.stride - @as(usize, @intCast(row_elems))) * s.elem_bytes - s.elem_bytes, last);
        for (0..16) |_| {
            const r = rng.range(usize, 0, s.rows - 1);
            const c = rng.range(usize, 0, s.cols - 1);
            const d = rng.range(usize, 0, s.head_dim - 1);
            const at = try offset(s, r, c, d);
            try t.expect(at < total and at % s.elem_bytes == 0);
            try t.expect((try offset(s, r, c, 0)) % row_align == 0);
            if (d + 1 < s.head_dim) try t.expectEqual(at + s.elem_bytes, try offset(s, r, c, d + 1));
            if (c + 1 < s.cols) try t.expect(try offset(s, r, c + 1, 0) > at);
            if (r + 1 < s.rows) try t.expect(try offset(s, r + 1, 0, 0) > try offset(s, r, s.cols - 1, s.head_dim - 1));
        }
    }
};

test "prop numeric: 256 seeded shapes keep checked offsets in range, ordered and aligned, refusing overflow" {
    var valid: usize = 0;
    var overflow: usize = 0;
    try prop.check(.{}, ShapeContract{ .valid = &valid, .overflow = &overflow });
    try t.expect(valid > 64 and overflow > 0);
    const huge = std.math.maxInt(usize) / 2 + 1;
    try t.expectError(error.Overflow, checkedBytes(.{ .rows = 2, .cols = 1, .head_dim = 16, .stride = huge, .elem_bytes = 2 }));
    try t.expectError(error.BadShape, checkedBytes(.{ .rows = 1, .cols = 2, .head_dim = 16, .stride = 31, .elem_bytes = 2 }));
}

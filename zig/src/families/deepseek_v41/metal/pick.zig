// The greedy and sampled picks over a logits row; kept apart from target.zig to keep it under the 600-line cap.
const std = @import("std");
const host = @import("dsv41");
const target_ = @import("target.zig");
const picks = @import("picks.zig");
const lanes = host.lanes;
const Target = target_.Target;

pub const allowsAll = picks.allowsAll;
pub const maskWords = picks.maskWords;
pub const rowMask = picks.rowMask;

/// The keyed choice of a logits row over the whole vocabulary (greedy: the first maximum, ties to the lower id).
pub fn choose(t: *const Target, row: []const f32, draw: u64, smp: ?lanes.Sampling) !u32 {
    return chooseMasked(t, row, &.{}, draw, smp);
}

/// The keyed choice of a logits row restricted to tokens allowed by `mask` (empty / all-ones: unmasked).
pub fn chooseMasked(t: *const Target, row: []const f32, mask: []const u32, draw: u64, smp: ?lanes.Sampling) !u32 {
    const s = smp orelse return argmaxMasked(row, mask);
    if (s.temperature <= 0) return argmaxMasked(row, mask);
    return picks.sampleRow(t.a, row, mask, draw, s, t.pick_vals[0..row.len], t.pick_ids[0..row.len]);
}

/// Every row of a window segment picked under `masks` (threaded for sampled multi-row windows).
pub fn chooseWindow(t: *const Target, lg: []const f32, masks: []const u32, draws: []const u64, smp: ?lanes.Sampling, out: []u32) !void {
    const n = draws.len;
    const V: usize = t.env.c.vocab;
    const keyed = if (smp) |s| s.temperature > 0 and n > 1 else false;
    if (keyed) return picks.keyedMasked(lg, masks, draws, smp.?, t.pick_vals, t.pick_ids, out);
    const words = try picks.maskWords(masks, n);
    for (0..n) |r| out[r] = try chooseMasked(t, lg[r * V ..][0..V], picks.rowMask(masks, words, r), draws[r], smp);
}

/// The first maximum among tokens allowed by `mask`, ties to the lower id (fast-paths to `argmax` when unmasked).
pub fn argmaxMasked(row: []const f32, mask: []const u32) u32 {
    if (picks.allowsAll(mask, row.len)) return argmax(row);
    var best: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    var found = false;
    var first_allowed: ?usize = null;
    const words = @min(mask.len, (row.len + 31) / 32);
    for (mask[0..words], 0..) |bits_in, w| {
        var bits = bits_in;
        const base = w * 32;
        while (bits != 0) : (bits &= bits - 1) {
            const i = base + @ctz(bits);
            if (i >= row.len) break;
            if (first_allowed == null) first_allowed = i;
            const x = row[i];
            if (x > best_v) {
                best = i;
                best_v = x;
                found = true;
            }
        }
    }
    return @intCast(if (found) best else (first_allowed orelse 0));
}

/// The first maximum, ties to the lower id, in 16-wide steps; a row holding a NaN takes the scalar scan.
pub fn argmax(row: []const f32) u32 {
    const L = 16;
    const V = @Vector(L, f32);
    var top: V = @splat(-std.math.inf(f32));
    var nan = false;
    var i: usize = 0;
    while (i + L <= row.len) : (i += L) {
        const v: V = row[i..][0..L].*;
        nan = nan or @reduce(.Or, v != v);
        top = @max(top, v);
    }
    var m = @reduce(.Max, top);
    for (row[i..]) |x| {
        nan = nan or x != x;
        m = @max(m, x);
    }
    if (nan) return scan(row);
    var j: usize = 0;
    while (j + L <= row.len) : (j += L) {
        const v: V = row[j..][0..L].*;
        if (@reduce(.Or, v == @as(V, @splat(m)))) break;
    }
    while (j < row.len) : (j += 1) if (row[j] == m) return @intCast(j);
    return 0;
}

pub fn scan(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |x, i| if (x > row[best]) {
        best = i;
    };
    return @intCast(best);
}

test "argmax: the first maximum, NaN rows as the scalar scan" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const row = try a.alloc(f32, 129280);
    defer a.free(row);
    for (0..200) |k| {
        for (row) |*x| x.* = rnd.floatNorm(f32);
        if (k % 5 == 1) row[rnd.uintLessThan(usize, row.len)] = 9.0;
        if (k % 5 == 2) row[rnd.uintLessThan(usize, row.len)] = std.math.nan(f32);
        if (k % 5 == 3) @memset(row, -std.math.inf(f32));
        if (k % 5 == 4) row[rnd.uintLessThan(usize, 7)] = std.math.nan(f32);
        try std.testing.expectEqual(scan(row), argmax(row));
    }
}

test "argmaxMasked: respects bits, ties, NaN, partial words and unmasked fast path" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(19);
    const rnd = prng.random();
    const V = 135;
    const row = try a.alloc(f32, V);
    defer a.free(row);
    const masked = try a.alloc(f32, V);
    defer a.free(masked);
    var bits: [(V + 31) / 32]u32 = undefined;
    for (0..100) |k| {
        for (row) |*x| x.* = rnd.floatNorm(f32) * 4;
        @memset(&bits, 0);
        for (0..V) |i| {
            const on = (i + k) % 7 == 0 or i == V - 1;
            if (on) bits[i / 32] |= @as(u32, 1) << @intCast(i % 32);
            masked[i] = if (on) row[i] else -std.math.inf(f32);
        }
        if (k % 4 == 1) {
            row[0] = 99.0; // disallowed peak must be ignored; allowed peak must win
            masked[0] = if ((bits[0] & 1) != 0) 99.0 else -std.math.inf(f32);
        }
        if (k % 4 == 3) {
            const bad_id: usize = 7 - (k % 7);
            row[bad_id] = std.math.nan(f32);
            masked[bad_id] = std.math.nan(f32);
        }
        if (k % 4 == 2) {
            const tie_a: usize = 7 - (k % 7);
            const tie_b: usize = tie_a + 7;
            row[tie_a] = 50.0;
            row[tie_b] = 50.0;
            masked[tie_a] = 50.0;
            masked[tie_b] = 50.0;
        }
        try std.testing.expectEqual(scan(masked), argmaxMasked(row, &bits));
    }
    // partial-word all-ones matches unmasked argmax; short mask excludes upper tokens
    var all_partial: [(V + 31) / 32]u32 = @splat(std.math.maxInt(u32));
    all_partial[all_partial.len - 1] = (@as(u32, 1) << @intCast(V % 32)) - 1;
    try std.testing.expect(allowsAll(&all_partial, V));
    try std.testing.expectEqual(argmax(row), argmaxMasked(row, &all_partial));
    const short = [_]u32{std.math.maxInt(u32)};
    try std.testing.expect(!allowsAll(&short, V));
    row[100] = 1e6;
    try std.testing.expect(argmaxMasked(row, &short) < 32);
}

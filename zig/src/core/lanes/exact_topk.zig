//! core/exact_topk.metal's rows [count, flags, ids...] for the host keyed draws, and the kernel's scalar reference.
const std = @import("std");

/// Candidates a row holds at most: the host top-k draws' capacity.
pub const max_k = 128;
/// Words a row's output takes: count, flags and max_k ids.
pub const row_words = 2 + max_k;
pub const row_bytes = row_words * 4;
/// A flag the GPU sets where it might key a value differently from the host: the host draws that row.
pub const host = 1;
/// Threads one row's threadgroup runs.
pub const threads = 1024;

/// Mini's f32 key: a logit times 1 / T, keyed as lanes.gpu_rule.key; null where the GPU might key it differently.
pub fn f32Key(logit: f32, inv_t: f32) ?u32 {
    const raw: u32 = @bitCast(logit);
    const e = raw & 0x7f80_0000;
    if (e == 0x7f80_0000 or (e == 0 and raw & 0x007f_ffff != 0)) return null; // non-finite or subnormal input
    const v: u32 = @bitCast(logit * inv_t);
    const ve = v & 0x7f80_0000;
    if (ve == 0x7f80_0000 or (ve == 0 and raw & 0x7fff_ffff != 0)) return null; // the product left the normal range
    return if (v & 0x8000_0000 != 0) ~v else v | 0x8000_0000;
}

/// Qwen's bf16 key: lanes.sampling_row.key (both zeros alike); null for a non-finite word.
pub fn bf16Key(word: u16) ?u32 {
    if (word & 0x7f80 == 0x7f80) return null;
    const w: u32 = word;
    return if (w & 0x8000 != 0) (0x1_0000 - w) & 0xffff else w ^ 0x8000;
}

/// The kernel's steps on the host: a radix select of the k-th key, then the keys above it and its first ties.
pub fn reference(comptime Logit: type, row: []const Logit, top_k: u32, inv_t: f32, out: *[row_words]u32) void {
    const digits: u5 = if (Logit == f32) 4 else 2;
    const n: u32 = @intCast(row.len);
    const k = @min(top_k, n);
    out[0] = 0;
    out[1] = 0;
    if (k == 0) return;
    if (k > max_k) {
        out[1] = host;
        return;
    }
    for (row) |x| if (keyOf(Logit, x, inv_t) == null) {
        out[1] = host;
        return;
    };
    var prefix: u32 = 0;
    var mask: u32 = 0;
    var need: u32 = k;
    for (0..digits) |d| {
        const shift: u5 = @intCast((digits - 1 - d) * 8);
        var hist: [256]u32 = @splat(0);
        for (row) |x| {
            const key = keyOf(Logit, x, inv_t).?;
            if (key & mask == prefix) hist[(key >> shift) & 255] += 1;
        }
        var b: u32 = 256;
        var above: u32 = 0;
        while (b > 0) {
            b -= 1;
            if (above + hist[b] >= need) break;
            above += hist[b];
        }
        prefix |= b << shift;
        mask |= @as(u32, 255) << shift;
        need -= above;
    }
    const gt = k - need;
    var keys: [max_k]u32 = undefined;
    var ids: [max_k]u32 = undefined;
    var above: u32 = 0;
    var ties: u32 = 0;
    for (row, 0..) |x, i| {
        const key = keyOf(Logit, x, inv_t).?;
        if (key > prefix) {
            keys[above] = key;
            ids[above] = @intCast(i);
            above += 1;
        } else if (key == prefix and ties < need) {
            keys[gt + ties] = key;
            ids[gt + ties] = @intCast(i);
            ties += 1;
        }
    }
    std.debug.assert(above == gt and ties == need);
    for (0..k) |t| {
        var rank: usize = 0;
        for (0..k) |j| rank += @intFromBool(keys[j] > keys[t] or (keys[j] == keys[t] and ids[j] < ids[t]));
        out[2 + rank] = ids[t];
    }
    out[0] = k;
}

fn keyOf(comptime Logit: type, x: Logit, inv_t: f32) ?u32 {
    return if (Logit == f32) f32Key(x, inv_t) else bf16Key(x);
}

/// The full sort the reference must equal: every id by key, larger first, ties to the lower id.
fn sorted(comptime Logit: type, a: std.mem.Allocator, row: []const Logit, inv_t: f32) ![]u32 {
    const ids = try a.alloc(u32, row.len);
    for (ids, 0..) |*id, i| id.* = @intCast(i);
    const Ctx = struct {
        row: []const Logit,
        inv_t: f32,
        fn better(c: @This(), x: u32, y: u32) bool {
            const kx = keyOf(Logit, c.row[x], c.inv_t).?;
            const ky = keyOf(Logit, c.row[y], c.inv_t).?;
            return kx > ky or (kx == ky and x < y);
        }
    };
    std.mem.sort(u32, ids, Ctx{ .row = row, .inv_t = inv_t }, Ctx.better);
    return ids;
}

fn randomF32(r: std.Random, shape: usize) f32 {
    return switch (shape) {
        0 => @as(f32, @floatFromInt(r.uintLessThan(u32, 9))) / 4.0 - 1.0, // few values: many ties, both zeros
        1 => if (r.boolean()) 0.0 else -0.0,
        2 => 1.0 + @as(f32, @floatFromInt(r.uintLessThan(u32, 4))) * std.math.floatEps(f32), // adjacent floats
        3 => (if (r.boolean()) @as(f32, 3.0e38) else -3.0e38) * r.float(f32), // extreme finite
        else => r.floatNorm(f32) * 8.0,
    };
}

test "exact top-k: the reference is the full sort's first k, over ties, zeros, adjacent and extreme values" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x70b);
    const r = prng.random();
    var row: [700]f32 = undefined;
    var words: [700]u16 = undefined;
    var compared: usize = 0;
    for (0..300) |case| {
        const n = 1 + r.uintLessThan(usize, row.len);
        const shape = case % 5;
        for (row[0..n]) |*x| x.* = randomF32(r, if (r.uintLessThan(u8, 4) == 0) 4 else shape);
        for (words[0..n], row[0..n]) |*w, x| w.* = @intCast(@as(u32, @bitCast(x)) >> 16);
        const k: u32 = 1 + r.uintLessThan(u32, max_k);
        const inv_t: f32 = if (case % 3 == 0) 1.0 else 1.0 / @as(f32, @floatCast(0.05 + r.float(f64)));
        var out: [row_words]u32 = undefined;
        reference(f32, row[0..n], k, inv_t, &out);
        if (out[1] == 0) {
            const want = try sorted(f32, a, row[0..n], inv_t);
            defer a.free(want);
            try std.testing.expectEqual(@min(k, n), out[0]);
            try std.testing.expectEqualSlices(u32, want[0..out[0]], out[2..][0..out[0]]);
            compared += 1;
        }
        reference(u16, words[0..n], k, 1.0, &out);
        if (out[1] == 0) {
            const want = try sorted(u16, a, words[0..n], 1.0);
            defer a.free(want);
            try std.testing.expectEqual(@min(k, n), out[0]);
            try std.testing.expectEqualSlices(u32, want[0..out[0]], out[2..][0..out[0]]);
            compared += 1;
        }
    }
    try std.testing.expect(compared > 450); // most of 600 rows ranked: few overflow
}

test "exact top-k: a row the GPU might key differently is flagged for the host, never ranked" {
    var out: [row_words]u32 = undefined;
    const tiny = std.math.floatTrueMin(f32);
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), tiny, -tiny }) |bad| {
        var row: [40]f32 = @splat(1.0);
        row[37] = bad;
        reference(f32, &row, 5, 1.0, &out);
        try std.testing.expectEqual(@as(u32, host), out[1]);
    }
    var big: [3]f32 = .{ 1.0, 3.0e38, 2.0 }; // finite, but times 1 / T = 2 it overflows
    reference(f32, &big, 2, 2.0, &out);
    try std.testing.expectEqual(@as(u32, host), out[1]);
    var small: [3]f32 = .{ 1.0, 1.0e-37, 2.0 }; // normal, but times 1 / T = 0.01 it is subnormal
    reference(f32, &small, 2, 0.01, &out);
    try std.testing.expectEqual(@as(u32, host), out[1]);
    var words: [33]u16 = @splat(0x3f80);
    for ([_]u16{ 0x7f80, 0xff80, 0x7fc0 }) |bad| {
        words[32] = bad;
        reference(u16, &words, 4, 1.0, &out);
        try std.testing.expectEqual(@as(u32, host), out[1]);
    }
    words[32] = 0x0001; // a subnormal bf16 is compared as bits only: ranked
    reference(u16, &words, 4, 1.0, &out);
    try std.testing.expectEqual(@as(u32, 0), out[1]);
}

test "exact top-k: both bf16 zeros share a key; f32 -0 ranks below +0, as each host draw keys them" {
    var out: [row_words]u32 = undefined;
    const words = [_]u16{ 0x8000, 0x0000, 0x8000 };
    reference(u16, &words, 3, 1.0, &out);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, out[2..5]);
    const row = [_]f32{ -0.0, 0.0, -0.0 };
    reference(f32, &row, 3, 1.0, &out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0, 2 }, out[2..5]);
}

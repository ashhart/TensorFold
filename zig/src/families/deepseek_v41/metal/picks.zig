//! A window's keyed picks, a row a thread: each row's pick is a function of its logits, mask, draw and sampling.
const std = @import("std");
const host = @import("dsv41");

const lanes = host.lanes;

/// Rows of a window picked at once (later rows wait for a thread of their own).
pub const rows = 8;

/// True when `bits` is empty or allows every token in `0..vocab`.
pub fn allowsAll(bits: []const u32, vocab: usize) bool {
    if (bits.len == 0 or vocab == 0) return true;
    const full = vocab / 32;
    const rem: u5 = @intCast(vocab % 32);
    if (bits.len < full + @intFromBool(rem != 0)) return false;
    for (bits[0..full]) |w| if (w != std.math.maxInt(u32)) return false;
    if (rem != 0) {
        const tail = (@as(u32, 1) << rem) - 1;
        if (bits[full] & tail != tail) return false;
    }
    return true;
}

/// Words per row of a segment's packed `masks` (0 when empty); refuses non-rectangular buffers.
pub fn maskWords(masks: []const u32, n: usize) error{InvalidGrammarMasks}!usize {
    if (masks.len == 0) return 0;
    if (n == 0 or masks.len % n != 0) return error.InvalidGrammarMasks;
    return masks.len / n;
}

/// Row `r`'s allowed-token bitmask slice from a segment's packed `masks` (`words == 0` -> empty).
pub fn rowMask(masks: []const u32, words: usize, r: usize) []const u32 {
    return if (words == 0) &.{} else masks[r * words ..][0..words];
}

/// True when none of a segment's `n` rows restricts `0..vocab` (safe for unmasked behind-the-verify GPU picks).
pub fn segmentUnmasked(masks: []const u32, n: usize, vocab: usize) bool {
    const words = maskWords(masks, n) catch return false;
    if (words == 0) return true;
    for (0..n) |r| if (!allowsAll(rowMask(masks, words, r), vocab)) return false;
    return true;
}

/// Keyed sampling over one f32 logits row, restricting to tokens allowed by `mask` (empty / all-ones: unmasked).
pub fn sampleRow(a: std.mem.Allocator, row: []const f32, mask: []const u32, draw: u64, s: lanes.Sampling, vals: []f64, ids: []const u64) !u32 {
    if (allowsAll(mask, row.len)) {
        for (vals, row) |*v, x| v.* = x;
        return @intCast(try lanes.sampling.choose(a, vals, ids, draw, s));
    }
    const words = @min(mask.len, (row.len + 31) / 32);
    var count: usize = 0;
    var single: usize = 0;
    for (mask[0..words], 0..) |bits_in, w| {
        var bits = bits_in;
        const base = w * 32;
        if (base + 32 > row.len) {
            const rem: u5 = @intCast(row.len - base);
            bits &= (@as(u32, 1) << rem) - 1;
        }
        if (bits == 0) continue;
        count += @popCount(bits);
        if (count == 1) single = base + @ctz(bits);
    }
    if (count == 0) return error.NoAllowedToken;
    if (count == 1 and std.math.isFinite(row[single])) return @intCast(single);
    var stack_ids: [256]u64 = undefined;
    const picked_ids = if (count <= stack_ids.len) stack_ids[0..count] else try a.alloc(u64, count);
    defer if (count > stack_ids.len) a.free(picked_ids);
    var m: usize = 0;
    for (mask[0..words], 0..) |bits_in, w| {
        var bits = bits_in;
        const base = w * 32;
        while (bits != 0) : (bits &= bits - 1) {
            const i = base + @ctz(bits);
            if (i >= row.len) break;
            vals[m] = row[i];
            picked_ids[m] = i;
            m += 1;
        }
    }
    return @intCast(try lanes.sampling.choose(a, vals[0..m], picked_ids[0..m], draw, s));
}

/// Each row's keyed pick (row r drawn at `draws[r]`): rows past the first on threads, each with its own row of `vals`.
pub fn keyed(logits: []const f32, draws: []const u64, s: lanes.Sampling, vals: []f64, ids: []const u64, out: []u32) !void {
    return keyedMasked(logits, &.{}, draws, s, vals, ids, out);
}

/// Each row's keyed pick under `masks` (packed `draws.len * words`, or empty when unmasked).
pub fn keyedMasked(logits: []const f32, masks: []const u32, draws: []const u64, s: lanes.Sampling, vals: []f64, ids: []const u64, out: []u32) !void {
    const V = ids.len;
    const words = try maskWords(masks, draws.len);
    var at: usize = 0;
    while (at < draws.len) : (at += rows) {
        const n = @min(rows, draws.len - at);
        var jobs: [rows]Job = undefined;
        var threads: [rows]?std.Thread = @splat(null);
        for (jobs[0..n], 0..) |*j, r| j.* = .{ .row = logits[(at + r) * V ..][0..V], .mask = rowMask(masks, words, at + r), .vals = vals[r * V ..][0..V], .ids = ids, .draw = draws[at + r], .s = s };
        // a thread that cannot start leaves its row to this one
        for (1..n) |r| threads[r] = std.Thread.spawn(.{ .stack_size = 1 << 20 }, Job.run, .{&jobs[r]}) catch null;
        for (0..n) |r| if (threads[r] == null) jobs[r].run();
        for (threads[1..n]) |t| if (t) |th| th.join();
        for (jobs[0..n], out[at..][0..n]) |j, *o| o.* = try j.got;
    }
}

const Job = struct {
    row: []const f32,
    mask: []const u32 = &.{},
    vals: []f64,
    ids: []const u64,
    draw: u64,
    s: lanes.Sampling,
    got: anyerror!u32 = error.NotPicked,

    fn run(j: *Job) void {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        j.got = sampleRow(arena.allocator(), j.row, j.mask, j.draw, j.s, j.vals, j.ids);
    }
};

test "keyed picks of a window's rows on threads equal each row picked alone" {
    const a = std.testing.allocator;
    const V = 3001;
    const n = 11;
    var prng = std.Random.DefaultPrng.init(4103);
    const logits = try a.alloc(f32, n * V);
    defer a.free(logits);
    for (logits) |*x| x.* = prng.random().floatNorm(f32) * 3;
    const ids = try a.alloc(u64, V);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    const vals = try a.alloc(f64, rows * V);
    defer a.free(vals);
    var draws: [n]u64 = undefined;
    for (&draws, 0..) |*d, i| d.* = 900 + i;
    // the default top-k and top-p, the whole vocabulary (one pass), a nucleus without top-k (the sort)
    const cases = [_]lanes.Sampling{ .{ .seed = 7, .temperature = 0.9 }, .{ .seed = 8, .temperature = 1.0, .top_k = 0, .top_p = 1.0 }, .{ .seed = 9, .temperature = 0.7, .top_k = 0, .top_p = 0.8 } };
    for (cases) |s| {
        var got: [n]u32 = undefined;
        try keyed(logits, &draws, s, vals, ids, &got);
        for (0..n) |r| {
            const one = vals[0..V];
            for (one, logits[r * V ..][0..V]) |*v, x| v.* = x;
            const want = try lanes.sampling.choose(a, one, ids, draws[r], s);
            try std.testing.expectEqual(@as(u32, @intCast(want)), got[r]);
        }
    }
}

test "keyedMasked and sampleRow match full-vocab -inf masking across top_k, top_p and min_p" {
    const a = std.testing.allocator;
    const V = 409;
    const n = 9;
    const words = (V + 31) / 32;
    var prng = std.Random.DefaultPrng.init(5209);
    const logits = try a.alloc(f32, n * V);
    defer a.free(logits);
    for (logits) |*x| x.* = prng.random().floatNorm(f32) * 3;
    const ids = try a.alloc(u64, V);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    const vals = try a.alloc(f64, rows * V);
    defer a.free(vals);
    const ref_vals = try a.alloc(f64, V);
    defer a.free(ref_vals);
    const masks = try a.alloc(u32, n * words);
    defer a.free(masks);
    @memset(masks, 0);
    for (0..n) |r| {
        const m = masks[r * words ..][0..words];
        if (r == 0) {
            m[12 / 32] |= @as(u32, 1) << @intCast(12 % 32); // single forced token
        } else if (r == 1) {
            @memset(m, std.math.maxInt(u32)); // unmasked row
        } else {
            for (0..V) |i| if ((i + r * 3) % 11 == 0) {
                m[i / 32] |= @as(u32, 1) << @intCast(i % 32);
            };
        }
    }
    var draws: [n]u64 = undefined;
    for (&draws, 0..) |*d, i| d.* = 300 + i;
    const cases = [_]lanes.Sampling{
        .{ .seed = 11, .temperature = 0.8, .top_k = 20, .top_p = 0.95 },
        .{ .seed = 12, .temperature = 1.0, .top_k = 0, .top_p = 1.0 },
        .{ .seed = 13, .temperature = 0.7, .top_k = 0, .top_p = 0.8, .min_p = 0.05 },
    };
    for (cases) |s| {
        var got: [n]u32 = undefined;
        try keyedMasked(logits, masks, &draws, s, vals, ids, &got);
        for (0..n) |r| {
            const m = masks[r * words ..][0..words];
            for (ref_vals, logits[r * V ..][0..V], 0..) |*v, x, i| {
                v.* = if (lanes.grammar.allows(m, i)) x else -std.math.inf(f64);
            }
            const want = try lanes.sampling.choose(a, ref_vals, ids, draws[r], s);
            try std.testing.expectEqual(@as(u32, @intCast(want)), got[r]);
            const one = try sampleRow(a, logits[r * V ..][0..V], m, draws[r], s, vals[0..V], ids);
            try std.testing.expectEqual(@as(u32, @intCast(want)), one);
        }
    }
    try std.testing.expect(!segmentUnmasked(masks, n, V));
    try std.testing.expect(segmentUnmasked(&.{}, n, V));
    try std.testing.expectError(error.InvalidGrammarMasks, maskWords(masks[0 .. masks.len - 1], n));
}

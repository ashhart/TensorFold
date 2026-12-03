//! A finite BF16 row's bounded top-k, ordered by value then id, with scratch owned by the draw.
const std = @import("std");
const sampling = @import("sampling.zig");
const grammar = @import("grammar.zig");
const capacity = 128;
const Entry = struct { key: u16, word: u16, id: u64 };

const row_draw = @import("sampling_row.zig");
const key = row_draw.key;
/// One mask word's logits: a vector compare skips 32 that are not allowed or cannot enter a full selection.
const block = 32;
const Block = @Vector(block, u16);

/// Inserts a finite allowed word that beats the k-th key, after equal keys so ties keep id order.
inline fn consider(selected: *[capacity]Entry, filled: *usize, k: usize, word: u16, id: usize, mask: []const u32) void {
    if (mask.len > 0 and !grammar.allows(mask, id)) return;
    const rank = key(word);
    if (filled.* == k and rank <= selected[k - 1].key) return;
    var at = @min(filled.*, k - 1);
    while (at > 0 and rank > selected[at - 1].key) : (at -= 1) selected[at] = selected[at - 1];
    selected[at] = .{ .key = rank, .word = word, .id = id };
    filled.* = @min(filled.* + 1, k);
}

fn value(word: u16) f64 {
    return @as(f32, @bitCast(@as(u32, word) << 16));
}

/// The k best allowed words of a finite row, ordered by key then id; skips blocks that allow nothing or can't win.
fn select(logits: []const u16, k: usize, mask: []const u32, selected: *[capacity]Entry) error{NonfiniteLogits}!usize {
    var filled: usize = 0;
    var at: usize = 0;
    while (at + block <= logits.len) : (at += block) {
        const row: Block = logits[at..][0..block].*;
        if (@reduce(.Or, row & @as(Block, @splat(0x7f80)) == @as(Block, @splat(0x7f80)))) return error.NonfiniteLogits;
        const bits = row_draw.maskWord(mask, at / block);
        if (bits == 0) continue;
        var ranks = row_draw.keys(block, row);
        if (~bits != 0) ranks = @select(u16, row_draw.spread(block, bits), ranks, @as(Block, @splat(0)));
        if (filled == k and @reduce(.Max, ranks) <= selected[k - 1].key) continue;
        var left = bits;
        while (left != 0) : (left &= left - 1) consider(selected, &filled, k, logits[at + @ctz(left)], at + @ctz(left), mask);
    }
    for (logits[at..], at..) |word, id| {
        if (word & 0x7f80 == 0x7f80) return error.NonfiniteLogits;
        consider(selected, &filled, k, word, id, mask);
    }
    return filled;
}

/// Null retains the general draw for unbounded or larger top-k and greedy requests.
pub fn draw(logits: []const u16, settings: sampling.Sampling, position: u64, mask: []const u32) !?u32 {
    if (settings.temperature <= 0 or settings.top_k == 0 or settings.top_k > capacity) return null;
    var selected: [capacity]Entry = undefined;
    // Validate the whole row, including masked tokens and candidates below the cut.
    const filled = try select(logits, settings.top_k, mask, &selected);
    if (filled == 0) return error.NoAllowedToken;
    var candidates: [capacity]sampling.Candidate = undefined;
    for (candidates[0..filled], selected[0..filled]) |*out, entry| out.* = .{ .value = value(entry.word), .id = entry.id };
    return try finish(candidates[0..filled], position, settings);
}

/// The canonical FP64 sampler over an ordered cut: it needs only the scaled values and optional probabilities.
fn finish(candidates: []const sampling.Candidate, position: u64, settings: sampling.Sampling) !u32 {
    var words: [2 * capacity]f64 = undefined;
    var scratch = std.heap.FixedBufferAllocator.init(std.mem.sliceAsBytes(&words));
    const chosen = try sampling.chooseOrdered(scratch.allocator(), candidates, position, settings);
    return @as(u32, @intCast(chosen));
}

/// `draw` over the GPU's exact candidates (lanes.exact_topk's row) of an unmasked row; null: the host draws it.
pub fn drawIds(logits: []const u16, row: []const u32, settings: sampling.Sampling, position: u64) !?u32 {
    if (settings.temperature <= 0 or settings.top_k == 0 or settings.top_k > capacity) return null;
    const k = @min(logits.len, settings.top_k);
    if (row.len < 2 + k or row[1] != 0 or row[0] != k) return null;
    var candidates: [capacity]sampling.Candidate = undefined;
    var last: u32 = 0;
    for (candidates[0..k], row[2..][0..k], 0..) |*out, id, j| {
        if (id >= logits.len) return null;
        const word = logits[id];
        if (word & 0x7f80 == 0x7f80) return null;
        const rank = key(word); // the GPU's order must be the selection's: larger keys first, ties by id
        if (j > 0 and (rank > last or (rank == last and id <= candidates[j - 1].id))) return null;
        last = rank;
        out.* = .{ .value = value(word), .id = id };
    }
    return try finish(candidates[0..k], position, settings);
}

/// The scalar walk `select` replaces: every word validated, then inserted after its equal keys.
fn selectScalar(logits: []const u16, k: usize, mask: []const u32, selected: *[capacity]Entry) !usize {
    var filled: usize = 0;
    for (logits, 0..) |word, id| {
        if (word & 0x7f80 == 0x7f80) return error.NonfiniteLogits;
        consider(selected, &filled, k, word, id, mask);
    }
    return filled;
}

test "the blocked selection equals the scalar walk over ties, zeros, masks, tails and non-finite words" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const r = prng.random();
    const words = try gpa.alloc(u16, 4099);
    defer gpa.free(words);
    var mask: [(4099 + 31) / 32]u32 = undefined;
    for (0..400) |case| {
        const n = 1 + r.uintLessThan(usize, words.len);
        const narrow = case % 2 == 1; // eight adjacent words: k-th keys and block maxima often differ by one
        for (words[0..n]) |*w| w.* = if (narrow) 0x3f80 + r.uintLessThan(u16, 8) else switch (r.uintLessThan(u8, 8)) {
            0 => 0, // +0 and -0 share a key
            1 => 0x8000,
            2 => 0x4000 | r.uintLessThan(u16, 4), // a few tied values
            else => r.int(u16) & ~@as(u16, 0x0080), // never all-ones exponents here
        };
        if (case % 3 == 0) for (0..n / 64 + 1) |_| { // big values late in the row, so early blocks are full and later skipped
            words[n - 1 - r.uintLessThan(usize, @min(n, 64))] = 0x4700;
        };
        const shape = (case / 2) % 8; // no mask, dense, mostly zero words, one id, none allowed, short, dense, no mask
        const zero = shape == 3 or shape == 4;
        for (&mask) |*m| m.* = if (zero or shape == 2 and r.uintLessThan(u8, 8) != 0) 0 else r.int(u32);
        if (shape == 3) mask[r.uintLessThan(usize, n) / 32] = @as(u32, 1) << @intCast(r.uintLessThan(usize, 32));
        const width = if (shape == 5) 1 + r.uintLessThan(usize, (n + 31) / 32) else (n + 31) / 32;
        const m: []const u32 = if (shape == 0 or shape == 7) &.{} else mask[0..width];
        if (case % 5 == 2) words[r.uintLessThan(usize, n)] = if (case % 2 == 0) 0x7fc0 else 0xff80; // NaN or -inf
        const k = 1 + r.uintLessThan(usize, capacity);
        var a: [capacity]Entry = undefined;
        var b: [capacity]Entry = undefined;
        const want = selectScalar(words[0..n], k, m, &a);
        const got = select(words[0..n], k, m, &b);
        if (want) |filled| {
            try std.testing.expectEqual(filled, try got);
            for (a[0..filled], b[0..filled]) |x, y| {
                try std.testing.expectEqual(x.id, y.id);
                try std.testing.expectEqual(x.word, y.word);
            }
        } else |err| try std.testing.expectError(err, got);
    }
}

test "a non-finite word inside a block the selection skips is still refused" {
    var words: [96]u16 = @splat(0x3f80); // 1.0
    for (words[0..32]) |*w| w.* = 0x4000; // 2.0 fills k = 4 in the first block
    words[70] = 0xff80; // -inf in the third block, whose largest key is below the selection's
    var selected: [capacity]Entry = undefined;
    try std.testing.expectError(error.NonfiniteLogits, select(&words, 4, &.{}, &selected));
}

test "the draw over exact GPU candidates is the host draw, over ties, zeros, adjacent and extreme words" {
    const exact = @import("exact_topk.zig");
    var prng = std.Random.DefaultPrng.init(0xb16);
    const r = prng.random();
    var words: [3000]u16 = undefined;
    var drawn: usize = 0;
    for (0..240) |case| {
        const n = 1 + r.uintLessThan(usize, words.len);
        for (words[0..n]) |*w| w.* = switch (case % 4) {
            0 => 0x3f80 + r.uintLessThan(u16, 6), // adjacent values: k-th ties
            1 => if (r.boolean()) 0x8000 else r.uintLessThan(u16, 3), // both zeros and subnormals
            2 => (if (r.boolean()) @as(u16, 0x7f00) else 0xff00) | r.uintLessThan(u16, 0x7f), // extreme finite
            else => r.int(u16) & ~@as(u16, 0x0080),
        };
        const s: sampling.Sampling = .{ .seed = r.int(u64), .temperature = 0.2 + r.float(f64), .top_k = 1 + r.uintLessThan(u32, capacity), .top_p = 0.5 + r.float(f64) / 2, .min_p = if (r.boolean()) 0 else 0.05 };
        const position = r.uintLessThan(u64, 1 << 20);
        var row: [exact.row_words]u32 = undefined;
        exact.reference(u16, words[0..n], s.top_k, 1.0, &row);
        const want = draw(words[0..n], s, position, &.{}) catch |err| {
            try std.testing.expectEqual(@as(u32, exact.host), row[1]);
            try std.testing.expectEqual(error.NonfiniteLogits, err);
            continue;
        };
        try std.testing.expectEqual(want, try drawIds(words[0..n], &row, s, position));
        drawn += 1;
    }
    try std.testing.expect(drawn > 200);
}

test "a row the GPU flagged, miscounted or misordered is the host's" {
    var words: [8]u16 = .{ 0x3f80, 0x4000, 0x3f80, 0x4040, 0x0, 0x8000, 0x3f00, 0x4000 };
    const s: sampling.Sampling = .{ .seed = 9, .top_k = 3 };
    var row: [5]u32 = .{ 3, 0, 3, 1, 7 };
    try std.testing.expect(try drawIds(&words, &row, s, 4) != null);
    row[1] = 1;
    try std.testing.expectEqual(@as(?u32, null), try drawIds(&words, &row, s, 4));
    row = .{ 2, 0, 3, 1, 7 };
    try std.testing.expectEqual(@as(?u32, null), try drawIds(&words, &row, s, 4));
    row = .{ 3, 0, 3, 7, 1 };
    try std.testing.expectEqual(@as(?u32, null), try drawIds(&words, &row, s, 4));
    row = .{ 3, 0, 3, 1, 9 };
    try std.testing.expectEqual(@as(?u32, null), try drawIds(&words, &row, s, 4));
    words[6] = 0x7fc0;
    row = .{ 3, 0, 3, 1, 6 };
    try std.testing.expectEqual(@as(?u32, null), try drawIds(&words, &row, s, 4));
}

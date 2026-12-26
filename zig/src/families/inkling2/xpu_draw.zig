//! A keyed draw over one logits row on the host: the top_k largest logits as candidates, all of them at top_k 0.
const std = @import("std");
const lanes = @import("lanes");

/// The widest top_k the scan keeps sorted as it goes; past it the whole row goes to the draw, which sorts once.
const scan_max = 256;

pub fn draw(gpa: std.mem.Allocator, logits: []const f32, s: lanes.Sampling, position: u64) !u32 {
    const k: usize = if (s.top_k == 0) logits.len else @min(logits.len, s.top_k);
    const n = if (k > scan_max) logits.len else k;
    const values = try gpa.alloc(f64, n);
    defer gpa.free(values);
    const ids = try gpa.alloc(u64, n);
    defer gpa.free(ids);
    if (k > scan_max) {
        for (logits, values, ids, 0..) |word, *v, *id, i| {
            if (!std.math.isFinite(word)) return error.NonfiniteLogits;
            v.* = word;
            id.* = i;
        }
        return @intCast(try lanes.sampling.choose(gpa, values, ids, position, s));
    }
    var filled: usize = 0;
    for (logits, 0..) |word, id| {
        const x: f64 = word;
        if (!std.math.isFinite(x)) return error.NonfiniteLogits;
        if (filled == k and x <= values[k - 1]) continue;
        var at = @min(filled, k - 1);
        while (at > 0 and x > values[at - 1]) : (at -= 1) {
            values[at] = values[at - 1];
            ids[at] = ids[at - 1];
        }
        values[at] = x;
        ids[at] = id;
        filled = @min(filled + 1, k);
    }
    return @intCast(try lanes.sampling.choose(gpa, values[0..filled], ids[0..filled], position, s));
}

test "draw: the whole row, and a wide top_k, give the sorted scan's token (ties included)" {
    const Scan = struct {
        /// The scan the draw replaced: every candidate inserted in order, quadratic past a few hundred.
        fn inserted(gpa: std.mem.Allocator, logits: []const f32, s: lanes.Sampling, position: u64) !u32 {
            const k: usize = if (s.top_k == 0) logits.len else @min(logits.len, s.top_k);
            const values = try gpa.alloc(f64, k);
            defer gpa.free(values);
            const ids = try gpa.alloc(u64, k);
            defer gpa.free(ids);
            var filled: usize = 0;
            for (logits, 0..) |word, id| {
                const x: f64 = word;
                if (filled == k and x <= values[k - 1]) continue;
                var at = @min(filled, k - 1);
                while (at > 0 and x > values[at - 1]) : (at -= 1) {
                    values[at] = values[at - 1];
                    ids[at] = ids[at - 1];
                }
                values[at] = x;
                ids[at] = id;
                filled = @min(filled + 1, k);
            }
            return @intCast(try lanes.sampling.choose(gpa, values[0..filled], ids[0..filled], position, s));
        }
    };
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const row = try gpa.alloc(f32, 1500);
    defer gpa.free(row);
    for (row) |*x| x.* = @floatFromInt(prng.random().intRangeAtMost(i32, -40, 40)); // many equal values
    for ([_]u32{ 0, 1, 20, 256, 257, 700, 5000 }) |top_k| {
        for (0..8) |seed| {
            const s: lanes.Sampling = .{ .seed = seed, .top_k = top_k, .top_p = 1.0 };
            try std.testing.expectEqual(try Scan.inserted(gpa, row, s, seed + 3), try draw(gpa, row, s, seed + 3));
            const g: lanes.Sampling = .{ .seed = seed, .temperature = 0, .top_k = top_k };
            try std.testing.expectEqual(try Scan.inserted(gpa, row, g, 1), try draw(gpa, row, g, 1));
        }
    }
}

test "draw: a vocabulary-wide row draws in linear time and refuses a non-finite logit" {
    const gpa = std.testing.allocator;
    const row = try gpa.alloc(f32, 200_000);
    defer gpa.free(row);
    for (row, 0..) |*x, i| x.* = @floatFromInt(@as(i32, @intCast(i % 977)) - 400);
    const s: lanes.Sampling = .{ .seed = 1, .top_k = 0, .top_p = 1.0 };
    _ = try draw(gpa, row, s, 5);
    row[17] = std.math.nan(f32);
    try std.testing.expectError(error.NonfiniteLogits, draw(gpa, row, s, 5));
}

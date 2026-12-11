//! The backend's draw: greedy and a sampled request read the same fp32 row, so top_k 1 at temperature 1 is greedy.
const std = @import("std");
const core = @import("core");
const lanes = @import("lanes");
const draw = @import("backend.zig").Ernie.draw;
const t = std.testing;

fn topOne(seed: u64) lanes.Sampling {
    return .{ .seed = seed, .temperature = 1, .top_k = 1, .top_p = 1 };
}

test "top_k 1 at temperature 1 draws greedy's token: a near tie, an exact tie, -0 and +0" {
    const rows = [_][4]f32{ .{ 1.0, 1.0000001, -3, -5 }, .{ 1.0, 1.0, -3, -5 }, .{ -0.0, 0.0, -3, -5 }, .{ 0.0, -0.0, -3, -5 } };
    for (rows, [_]u32{ 1, 0, 0, 0 }) |row, want| for (1..17) |position| {
        var g = row;
        var s = row;
        try t.expectEqual(want, try draw(t.allocator, &g, null, position));
        try t.expectEqual(want, try draw(t.allocator, &s, topOne(9), position));
    };
}

test "top_k 1 at temperature 1 equals greedy on random rows, half with a near tie at the top" {
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    var row: [4096]f32 = undefined;
    var copy: [4096]f32 = undefined;
    for (0..500) |n| {
        for (&row) |*x| x.* = r.floatNorm(f32) * 3;
        if (n % 2 == 0) {
            const best = try draw(t.allocator, &row, null, 1);
            row[r.uintLessThan(usize, row.len)] = std.math.nextAfter(f32, row[best], -std.math.inf(f32));
        }
        copy = row;
        try t.expectEqual(try draw(t.allocator, &copy, null, n + 1), try draw(t.allocator, &row, topOne(n), n + 1));
    }
}

test "control: the near tie rounded to bf16 first draws token 0, not greedy's 1" {
    var row = [_]f32{ 1.0, 1.0000001, -3, -5 };
    for (&row) |*f| f.* = @bitCast(@as(u32, core.bf16_round.bits(f.*)) << 16);
    try t.expectEqual(@as(u32, 0), try draw(t.allocator, &row, topOne(9), 1));
}

test "a row with a non-finite logit is refused" {
    var row = [_]f32{ 1.0, std.math.nan(f32), -3 };
    try t.expectError(error.NonFiniteLogits, draw(t.allocator, &row, null, 1));
    row[1] = std.math.inf(f32);
    try t.expectError(error.NonFiniteLogits, draw(t.allocator, &row, topOne(9), 1));
}

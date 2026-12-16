//! The backend's draw (top_k 1 at temperature 1 is greedy on the same fp32 row) and prompt_rows.zig's prompt rows.
const std = @import("std");
const core = @import("core");
const lanes = @import("lanes");
const draw = @import("backend.zig").Ernie.draw;
const prompt_rows = @import("prompt_rows.zig");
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

test "a prompt's rows score its tokens after the first: the last row scores the reply, a call past it none" {
    const scored = prompt_rows.scored;
    try t.expectEqual(@as(usize, 4), scored(5, 0, 8)); // a 5-token prompt in one call: rows 0..3
    try t.expectEqual(@as(usize, 2), scored(5, 0, 2)); // a call that ends before the last row
    try t.expectEqual(@as(usize, 1), scored(5, 3, 2)); // the call with the last row: it scores none
    try t.expectEqual(@as(usize, 0), scored(5, 4, 1));
    try t.expectEqual(@as(usize, 0), scored(1, 0, 1)); // a 1-token prompt has no scored row
}

test "a prompt row: f32Row's words, and the token's rank counts every logit at or above it" {
    const l = [_]f32{ 2.0, 5.0, 2.0, -1.0, 5.0, 0.5 };
    for ([_]u32{ 0, 1, 3, 5 }, [_]u32{ 4, 2, 6, 5 }) |pick, rank| {
        const r = try prompt_rows.row(&l, pick, 3);
        const want = lanes.logprob.f32Row(&l, pick, 3);
        try t.expectEqual(rank, r.rank);
        try t.expectEqual(want.logprob, r.logprob);
        try t.expectEqual(want.count, r.count);
        try t.expectEqualSlices(u32, want.ids[0..3], r.ids[0..3]);
    }
}

test "a prompt row with a non-finite logit is refused, as the draw refuses it" {
    var l = [_]f32{ 1.0, std.math.nan(f32), -3 };
    try t.expectError(error.NonFiniteLogits, prompt_rows.row(&l, 0, 0));
    l[1] = -std.math.inf(f32);
    try t.expectError(error.NonFiniteLogits, prompt_rows.row(&l, 0, 0));
}

test "a chunk's last row refuses an out-of-vocabulary next token the next chunk has not checked yet" {
    const v = 6;
    const prompt = [_]u32{ 1, 2, 3, 4, v, 5 };
    const chunk = 4; // positions 0..3: the embedding checked 1, 2, 3 and 4; the row at 3 scores prompt[4]
    try t.expectEqual(@as(usize, chunk), prompt_rows.scored(prompt.len, 0, chunk));
    var host: [chunk * v]f32 = undefined;
    for (&host, 0..) |*x, i| x.* = @floatFromInt(i % v);
    var out: std.ArrayList(lanes.LogprobRow) = .empty;
    defer out.deinit(t.allocator);
    try t.expectError(error.TokenOutOfVocab, prompt_rows.words(t.allocator, &out, &host, v, &prompt, 0, 2));
    try t.expectEqual(@as(usize, chunk - 1), out.items.len);
    for (out.items, prompt[1..chunk], 0..) |r, pick, i| {
        const want = try prompt_rows.row(host[i * v ..][0..v], pick, 2);
        try t.expectEqual(want.rank, r.rank);
        try t.expectEqual(want.logprob, r.logprob);
        try t.expectEqualSlices(u32, want.ids[0..want.count], r.ids[0..r.count]);
    }
    try t.expectError(error.TokenOutOfVocab, prompt_rows.row(host[0..v], v, 2));
    try t.expectError(error.TokenOutOfVocab, prompt_rows.row(host[0..v], std.math.maxInt(u32), 2));
    try t.expectEqual(@as(u32, 1), (try prompt_rows.row(host[0..v], v - 1, 2)).rank);
}

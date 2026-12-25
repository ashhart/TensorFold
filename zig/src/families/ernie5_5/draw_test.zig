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

const sampled = @import("sampled.zig");

const Source = struct {
    words: []const f32,
    first: []f32,
    extra: bool = false,
    fail_at: ?usize = null,
    calls: usize = 0,

    pub fn download(src: *Source, offset: usize, out: []u8) !void {
        if (src.fail_at == src.calls) return error.Download;
        try t.expectEqual(src.calls * out.len, offset);
        try t.expectEqual(src.first.len * @sizeOf(f32), out.len);
        src.extra = src.extra or out.ptr != @as([*]u8, @ptrCast(src.first.ptr));
        @memcpy(out, std.mem.sliceAsBytes(src.words)[offset..][0..out.len]);
        src.calls += 1;
    }
};

test "sampled windows keep each position's draw and use separate rows only past two with top-k off" {
    const width = 1088;
    var words: [8][width]f32 = undefined;
    var host: [sampled.limit * width]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(5);
    for (&words, 0..) |*row, i| {
        for (row) |*x| x.* = prng.random().floatNorm(f32);
        switch (i % 4) {
            0 => @memset(row, 0),
            1 => row[17] = 40,
            2 => @memset(row, -0.0),
            else => {},
        }
    }
    const cases = [_]lanes.Sampling{
        .{ .seed = 1234, .top_k = 0, .top_p = 0.95 },
        .{ .seed = 37, .top_k = 0, .top_p = 0.95, .min_p = 0.05 },
        .{ .seed = 1234, .top_k = 20 },
        .{ .seed = 123, .top_k = 0, .top_p = 1 },
        .{ .seed = 123, .top_k = 0, .top_p = 0 },
        .{ .seed = 556, .top_k = 0, .top_p = 0.9999, .temperature = 0.7 },
    };
    for (cases) |s| {
        var want: [words.len]u32 = undefined;
        for (&words, &want, 0..) |*row, *tok, i| {
            var copy = row.*;
            tok.* = try draw(t.allocator, &copy, s, 2049 + i);
        }
        for ([_]usize{ 1, 2, 4, 5, 7, 8 }) |n| {
            var got: [words.len]u32 = @splat(0xffffffff);
            var src: Source = .{ .words = @as([*]const f32, @ptrCast(&words))[0 .. words.len * width], .first = host[0..width] };
            try sampled.read(t.allocator, &src, &host, s, 2049, got[0..n]);
            try t.expectEqualSlices(u32, want[0..n], got[0..n]);
            try t.expectEqual(n, src.calls);
            try t.expectEqual(s.top_k == 0 and n > 2 and !@import("builtin").single_threaded, src.extra);
        }
    }
}

test "a late nonfinite row fails the same draw even when the prefix is usable" {
    var words: [48]f32 = @splat(0);
    var host: [sampled.limit * 8]f32 = undefined;
    var got: [6]u32 = undefined;
    const s: lanes.Sampling = .{ .seed = 99, .top_k = 0, .top_p = 0.95 };
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        words[words.len - 1] = bad;
        try t.expectError(error.NonFiniteLogits, draw(t.allocator, words[40..], s, 4096));
        var src: Source = .{ .words = &words, .first = host[0..8] };
        try t.expectError(error.NonFiniteLogits, sampled.read(t.allocator, &src, &host, s, 4091, &got));
    }
}

test "a transfer failure yields to an earlier row's draw failure" {
    var words = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var host: [sampled.limit * 2]f32 = undefined;
    var got: [4]u32 = undefined;
    const s: lanes.Sampling = .{ .seed = 19, .top_k = 0, .top_p = 0.95 };
    var src: Source = .{ .words = &words, .first = host[0..2], .fail_at = 2 };
    try t.expectError(error.Download, sampled.read(t.allocator, &src, &host, s, 21, &got));
    words[3] = std.math.nan(f32);
    src.calls = 0;
    try t.expectError(error.NonFiniteLogits, sampled.read(t.allocator, &src, &host, s, 21, &got));
}

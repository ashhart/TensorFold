//! TDT decoder tests: anti-stall, the symbol bound, duration skips and exact margins.
const std = @import("std");
const dec = @import("decode.zig");
const t = std.testing;

fn blankEval(ctx: *anyopaque, frame: usize, out: []f32) anyerror!void {
    _ = ctx;
    _ = frame;
    @memset(out, 0);
    out[2] = 5; // blank
    // durations: 0, 1, 2; index 0 wins with the zero skip
}

fn countEmit(ctx: *anyopaque, token: usize) anyerror!void {
    _ = token;
    const n: *usize = @ptrCast(@alignCast(ctx));
    n.* += 1;
}

test "decode: blank with duration zero advances and terminates" {
    const a = t.allocator;
    var emits: usize = 0;
    var r = try dec.greedy(a, .{ .ctx = &emits, .eval = blankEval, .emit = countEmit }, .{ .frames = 5, .vocab = 3, .blank = 2, .durations = &.{ 0, 1, 2 }, .max_symbols = 2 });
    defer r.deinit(a);
    try t.expectEqual(@as(usize, 0), r.tokens.len);
    try t.expectEqual(@as(usize, 5), r.steps.len);
    for (r.steps) |s| try t.expect(s.blank);
}

const TokenCtx = struct { seen: usize = 0, emits: usize = 0 };

fn tokenEval(ctx: *anyopaque, frame: usize, out: []f32) anyerror!void {
    const s: *TokenCtx = @ptrCast(@alignCast(ctx));
    s.seen = frame;
    @memset(out, 0);
    out[1] = 9;
    out[3] = 8;
}

fn tokenEmit(ctx: *anyopaque, token: usize) anyerror!void {
    _ = token;
    const s: *TokenCtx = @ptrCast(@alignCast(ctx));
    s.emits += 1;
}

test "decode: max_symbols_per_step caps a frame of zero durations" {
    const a = t.allocator;
    var s: TokenCtx = .{};
    var r = try dec.greedy(a, .{ .ctx = &s, .eval = tokenEval, .emit = tokenEmit }, .{
        .frames = 3,
        .vocab = 4,
        .blank = 3,
        .durations = &.{ 0, 1, 2 },
        .max_symbols = 2,
    });
    defer r.deinit(a);
    try t.expectEqual(@as(usize, 6), r.tokens.len);
    try t.expectEqual(@as(usize, 6), s.emits);
    try t.expectEqual(@as(usize, 2), s.seen);
}

const SkipEval = struct {};

fn skipEval(ctx: *anyopaque, frame: usize, out: []f32) anyerror!void {
    _ = ctx;
    @memset(out, 0);
    if (frame == 0) {
        out[1] = 9; // token 1
        out[6] = 9; // duration index 2 -> skip 3
    } else {
        out[3] = 9; // blank
    }
}

test "decode: a duration above one skips frames" {
    const a = t.allocator;
    var emits: usize = 0;
    var r = try dec.greedy(a, .{ .ctx = &emits, .eval = skipEval, .emit = countEmit }, .{
        .frames = 6,
        .vocab = 4,
        .blank = 3,
        .durations = &.{ 0, 1, 3 },
        .max_symbols = 3,
    });
    defer r.deinit(a);
    try t.expectEqualSlices(u32, &.{1}, r.tokens);
    try t.expectEqual(@as(usize, 0), r.steps[0].frame);
    try t.expectEqual(@as(usize, 3), r.steps[1].frame);
    try t.expectEqual(@as(usize, 3), r.steps[0].duration);
}

const MarginEval = struct {
    fn eval(ctx: *anyopaque, frame: usize, out: []f32) anyerror!void {
        _ = ctx;
        _ = frame;
        @memset(out, 0);
        out[0] = 0;
        out[1] = 3;
        out[2] = 1;
        out[3] = -1; // blank
        out[4] = 2; // durations: 0, 2, 3
        out[5] = 5;
        out[6] = 4;
    }
};

test "decode: top-2 token and duration margins are exact" {
    const a = t.allocator;
    var emits: usize = 0;
    var r = try dec.greedy(a, .{ .ctx = &emits, .eval = MarginEval.eval, .emit = countEmit }, .{
        .frames = 4,
        .vocab = 4,
        .blank = 3,
        .durations = &.{ 0, 2, 3 },
        .max_symbols = 2,
    });
    defer r.deinit(a);
    try t.expectEqual(@as(usize, 1), r.steps[0].token);
    try t.expectApproxEqAbs(@as(f32, 2), r.steps[0].token_margin, 1e-6);
    try t.expectEqual(@as(usize, 1), r.steps[0].duration_index);
    try t.expectApproxEqAbs(@as(f32, 1), r.steps[0].duration_margin, 1e-6);
    try t.expectEqual(@as(usize, 2), r.steps[1].frame);
}

const BadEval = struct {
    at: usize,
    fn eval(ctx: *anyopaque, frame: usize, out: []f32) anyerror!void {
        _ = frame;
        const s: *BadEval = @ptrCast(@alignCast(ctx));
        @memset(out, 0);
        out[s.at] = std.math.nan(f32);
    }
};

fn ignoreEmit(ctx: *anyopaque, token: usize) anyerror!void {
    _ = ctx;
    _ = token;
}

test "decode: NaN logits at the first and a later index are errors" {
    const a = t.allocator;
    for ([_]usize{ 0, 2 }) |at| {
        var s: BadEval = .{ .at = at };
        try t.expectError(error.NonFiniteLogit, dec.greedy(a, .{ .ctx = &s, .eval = BadEval.eval, .emit = ignoreEmit }, .{
            .frames = 2,
            .vocab = 3,
            .blank = 2,
            .durations = &.{ 0, 1 },
            .max_symbols = 2,
        }));
    }
}

const TieEval = struct {
    fn eval(ctx: *anyopaque, frame: usize, out: []f32) anyerror!void {
        _ = ctx;
        _ = frame;
        @memset(out, 1.0);
    }
};

test "decode: finite equal ties yield margin zero" {
    const a = t.allocator;
    var emits: usize = 0;
    var r = try dec.greedy(a, .{ .ctx = &emits, .eval = TieEval.eval, .emit = countEmit }, .{
        .frames = 2,
        .vocab = 3,
        .blank = 0,
        .durations = &.{ 1, 1 },
        .max_symbols = 2,
    });
    defer r.deinit(a);
    try t.expectEqual(@as(f32, 0), r.steps[0].token_margin);
    try t.expectEqual(@as(f32, 0), r.steps[0].duration_margin);
}

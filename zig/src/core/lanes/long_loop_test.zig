//! The loop guard on a stream: its cap, a short cycle's latch, and a long repeated passage's close at one token.
const std = @import("std");
const stream = @import("stream.zig");
const long_loop = @import("long_loop.zig");

/// The emitted length where the guard fired on a repeated 300-token passage, `step` tokens a round.
fn closesAt(step: usize) !usize {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    for (0..200) |_| try tokens.append(gpa, 1000 + r.uintLessThan(u32, 50000));
    var passage: [300]u32 = undefined;
    for (&passage) |*t| t.* = 1000 + r.uintLessThan(u32, 50000);
    while (tokens.items.len < 4000) try tokens.append(gpa, passage[(tokens.items.len - 200) % passage.len]);
    var s = try stream.Stream.init(gpa, .{ .id = "long", .prompt = &.{1}, .max_new = 8000, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .loop_guard = true });
    defer s.deinit(gpa);
    var at: usize = 0;
    while (at < tokens.items.len and s.loop_period == null) {
        const window = tokens.items[at..@min(at + step, tokens.items.len)];
        const take = if (stream.loopCut(&s, window)) |cut| window[0 .. cut + 1] else window;
        _ = try s.commit(gpa, take, &.{});
        at += take.len;
    }
    try std.testing.expectEqual(@as(?u32, passage.len), s.loop_period);
    try std.testing.expect(!s.think_open and std.mem.eql(u32, s.force.items, &.{ 90, 91, 92 }));
    return s.emitted().len;
}

test "the loop guard closes a long repeated passage's reasoning at one token, a token at a time or in windows" {
    // a 300-token passage repeats from token 200: 1,024 repeated tokens after its first copy
    const want = 200 + 300 + long_loop.min_repeat;
    try std.testing.expectEqual(want, try closesAt(1));
    try std.testing.expectEqual(want, try closesAt(6));
}

test "loop guard stops at the cap even when no cycle fires" {
    const gpa = std.testing.allocator;
    var tokens: [20]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast(100 + i);
    var guarded = try stream.Stream.init(gpa, .{ .id = "guarded", .prompt = &.{1}, .max_new = 10, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .loop_guard = true });
    defer guarded.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 10), try guarded.commit(gpa, &tokens, &.{}));
    try std.testing.expect(guarded.finished and guarded.reason == .length);
}

test "loop guard fires, closes thinking, and latches once" {
    const gpa = std.testing.allocator;
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    for (0..stream.loop_warm_in) |i| try tokens.append(gpa, @intCast(1000 + i));
    for (0..257) |_| try tokens.append(gpa, 7);
    var s = try stream.Stream.init(gpa, .{ .id = "loop", .prompt = &.{1}, .max_new = 400, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .loop_guard = true });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 321), try s.commit(gpa, tokens.items, &.{}));
    try std.testing.expectEqual(@as(u32, 1), s.loop_period.?);
    try std.testing.expect(!s.finished and !s.think_open and s.force.items.len == 3);
    while (s.popForce()) |token| _ = try s.commit(gpa, &.{token}, &.{});
    try std.testing.expect(!s.finished and s.force.items.len == 0);
    _ = try s.commit(gpa, &.{8}, &.{});
    try std.testing.expect(!s.finished and s.loop_period.? == 1);
}

test "answer-phase loop guard catches short and long cycles without cutting normal boilerplate" {
    const gpa = std.testing.allocator;
    // 1. Short cycle (period=2) in answer phase: 300 tokens (< 512) must not trip; 512+ after warm_in stops cleanly.
    {
        var s = try stream.Stream.init(gpa, .{
            .id = "ans-short",
            .prompt = &.{1},
            .max_new = 2000,
            .think_close = &.{ 90, 91, 92 },
            .think_end = 91,
            .loop_guard = true,
        });
        defer s.deinit(gpa);
        var thk: [21]u32 = undefined;
        for (0..20) |i| thk[i] = @intCast(500 + i);
        thk[20] = 91;
        _ = try s.commit(gpa, &thk, &.{});
        try std.testing.expect(!s.think_open and s.answer_from.? == 21);

        var ans: std.ArrayList(u32) = .empty;
        defer ans.deinit(gpa);
        for (0..stream.answer_warm_in) |i| try ans.append(gpa, @intCast(2000 + i));
        for (0..300) |i| try ans.append(gpa, if (i % 2 == 0) 40 else 41);
        try std.testing.expectEqual(ans.items.len, try s.commit(gpa, ans.items, &.{}));
        try std.testing.expect(!s.finished and s.answer_loop_period == null);

        var more: [250]u32 = undefined;
        for (0..more.len) |i| more[i] = if ((300 + i) % 2 == 0) 40 else 41;
        const landed = try s.commit(gpa, &more, &.{});
        try std.testing.expect(s.finished and s.reason == .stop);
        try std.testing.expectEqual(@as(?u32, 2), s.answer_loop_period);
        // Fires at answer_warm_in + period(2) + answer_short_min_run(512) = 578 answer tokens -> 214 of `more`.
        try std.testing.expectEqual(@as(usize, 214), landed);
    }

    // 2. Long heredoc cycle (period=48) in answer phase: 1-token vs 6-token windows stop at the exact same token.
    const runLongAns = struct {
        fn go(step: usize) !usize {
            var prng = std.Random.DefaultPrng.init(17);
            const r = prng.random();
            var s = try stream.Stream.init(gpa, .{
                .id = "ans-long",
                .prompt = &.{1},
                .max_new = 4000,
                .think_close = &.{ 90, 91, 92 },
                .think_end = 91,
                .loop_guard = true,
            });
            defer s.deinit(gpa);
            _ = try s.commit(gpa, &.{ 101, 102, 91 }, &.{});
            var tokens: std.ArrayList(u32) = .empty;
            defer tokens.deinit(gpa);
            for (0..100) |_| try tokens.append(gpa, 1000 + r.uintLessThan(u32, 40000));
            var heredoc: [48]u32 = undefined;
            for (&heredoc) |*t| t.* = 1000 + r.uintLessThan(u32, 40000);
            while (tokens.items.len < 2000) try tokens.append(gpa, heredoc[(tokens.items.len - 100) % heredoc.len]);
            var at: usize = 0;
            while (at < tokens.items.len and !s.finished) {
                const win = tokens.items[at..@min(at + step, tokens.items.len)];
                const take = if (stream.loopCut(&s, win)) |cut| win[0 .. cut + 1] else win;
                _ = try s.commit(gpa, take, &.{});
                at += take.len;
            }
            try std.testing.expect(s.finished and s.reason == .stop);
            try std.testing.expectEqual(@as(?u32, 48), s.answer_loop_period);
            return s.emitted().len - s.answer_from.?;
        }
    }.go;
    const want_ans = 100 + 48 + stream.answer_long_min_repeat;
    try std.testing.expectEqual(want_ans, try runLongAns(1));
    try std.testing.expectEqual(want_ans, try runLongAns(6));

    // 3. Copying a 1500-token solution verbatim once from thinking into the answer must not false-trigger.
    {
        var prng = std.Random.DefaultPrng.init(29);
        const r = prng.random();
        var s = try stream.Stream.init(gpa, .{
            .id = "think-to-ans-copy",
            .prompt = &.{1},
            .max_new = 4000,
            .think_close = &.{ 90, 91, 92 },
            .think_end = 91,
            .loop_guard = true,
        });
        defer s.deinit(gpa);
        var code_block: [1500]u32 = undefined;
        for (&code_block) |*t| t.* = 5000 + r.uintLessThan(u32, 40000);
        _ = try s.commit(gpa, &code_block, &.{});
        _ = try s.commit(gpa, &.{91}, &.{});
        try std.testing.expect(!s.finished and !s.think_open);
        _ = try s.commit(gpa, &code_block, &.{});
        try std.testing.expect(!s.finished and s.answer_loop_period == null);
    }

    // 4. Non-thinking stream (think_open=false) with loop_guard catches repeated heredoc lines cleanly.
    {
        var prng = std.Random.DefaultPrng.init(41);
        const r = prng.random();
        var s = try stream.Stream.init(gpa, .{
            .id = "no-think-guard",
            .prompt = &.{1},
            .max_new = 3072,
            .think_close = &.{91},
            .think_end = 91,
            .think_open = false,
            .loop_guard = true,
        });
        defer s.deinit(gpa);
        var line: [20]u32 = undefined;
        for (&line) |*t| t.* = 3000 + r.uintLessThan(u32, 30000);
        var tokens: std.ArrayList(u32) = .empty;
        defer tokens.deinit(gpa);
        try tokens.append(gpa, 200001);
        try tokens.append(gpa, 200004);
        while (tokens.items.len < 2000) try tokens.append(gpa, line[(tokens.items.len - 2) % line.len]);
        var at: usize = 0;
        while (at < tokens.items.len and !s.finished) {
            const win = tokens.items[at..@min(at + 6, tokens.items.len)];
            const take = if (stream.loopCut(&s, win)) |cut| win[0 .. cut + 1] else win;
            _ = try s.commit(gpa, take, &.{});
            at += take.len;
        }
        try std.testing.expect(s.finished and s.reason == .stop);
        try std.testing.expectEqual(@as(?u32, 20), s.answer_loop_period);
        try std.testing.expectEqual(@as(usize, 2 + 20 + stream.answer_long_min_repeat), s.emitted().len);
    }

    // 5. Single batch crossing think_end into >32 answer tokens reserves answer_long_loop atomically.
    {
        var s = try stream.Stream.init(gpa, .{
            .id = "cross-think-end",
            .prompt = &.{1},
            .max_new = 500,
            .think_close = &.{91},
            .think_end = 91,
            .loop_guard = true,
        });
        defer s.deinit(gpa);
        var batch: [45]u32 = undefined;
        for (0..4) |i| batch[i] = @intCast(100 + i);
        batch[4] = 91;
        for (5..batch.len) |i| batch[i] = @intCast(300 + i);
        try std.testing.expectEqual(@as(usize, 45), try s.commit(gpa, &batch, &.{}));
        try std.testing.expect(!s.think_open and s.answer_from.? == 5 and s.answer_long_loop.upto == 40);
    }
}

test "strict loop guard catches short thinking/answer cycles early while default stays off" {
    const ll = @import("long_loop.zig");
    var think_buf: [120]u32 = undefined;
    for (0..40) |i| think_buf[i] = @intCast(500 + i);
    for (40..think_buf.len) |i| think_buf[i] = @intCast(10 + ((i - 40) % 4));
    try std.testing.expectEqual(@as(?u32, null), ll.shortCycleAt(&think_buf, &.{}, think_buf.len));
    try std.testing.expectEqual(@as(?u32, 4), ll.strictThinkShortCycle(&think_buf, &.{}, think_buf.len));

    var ans_buf: [140]u32 = undefined;
    for (0..40) |i| ans_buf[i] = @intCast(700 + i);
    for (40..ans_buf.len) |i| ans_buf[i] = @intCast(20 + ((i - 40) % 3));
    try std.testing.expectEqual(@as(?u32, null), ll.answerShortCycleAt(&ans_buf, &.{}, ans_buf.len));
    try std.testing.expectEqual(@as(?u32, 3), ll.strictAnswerShortCycle(&ans_buf, &.{}, ans_buf.len));
}

test "think prefix: a loop in a reply that skips its thought fires as an answer's, at one token in windows" {
    const gpa = std.testing.allocator;
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    for (0..stream.answer_warm_in) |i| try tokens.append(gpa, @intCast(1000 + i));
    for (0..600) |_| try tokens.append(gpa, 7);
    const want = stream.answer_warm_in + 1 + stream.answer_short_min_run;
    for ([_]usize{ 1, 6, 4096 }) |step| {
        var s = try stream.Stream.init(gpa, .{
            .id = "skip",
            .prompt = &.{1},
            .max_new = 2000,
            .think_close = &.{ 90, 91 },
            .think_end = 90,
            .think_prefix = &.{ 1000, 5 },
            .loop_guard = true,
        });
        defer s.deinit(gpa);
        try std.testing.expect(s.think_open);
        var at: usize = 0;
        while (!s.finished and at < tokens.items.len) {
            const window = tokens.items[at..@min(at + step, tokens.items.len)];
            const take = if (stream.loopCut(&s, window)) |cut| window[0 .. cut + 1] else window;
            try std.testing.expectEqual(take.len, try s.commit(gpa, take, &.{}));
            at += take.len;
        }
        try std.testing.expectEqual(want, s.emitted().len);
        try std.testing.expect(s.reason == .stop and s.force.items.len == 0);
        try std.testing.expectEqual(@as(?u32, 1), s.answer_loop_period);
    }
}

test "loop guard closes repeated thinking and lets a grammar complete a required repeated literal" {
    const grammar = @import("grammar.zig");
    const gpa = std.testing.allocator;
    var literal: [750]u32 = undefined;
    @memset(&literal, 8);
    var sequence: grammar.Sequence = .{ .want = &literal, .stop = 9, .gpa = gpa };
    defer sequence.log.deinit(gpa);
    var constraint = grammar.Constraint.init(sequence.rules(), 3, 91);
    var s = try stream.Stream.init(gpa, .{
        .id = "structured",
        .prompt = &.{1},
        .max_new = 2000,
        .think_end = 91,
        .think_close = &.{91},
        .loop_guard = true,
        .grammar = &constraint,
    });
    defer s.deinit(gpa);

    var thinking: [stream.loop_warm_in + 257]u32 = undefined;
    for (thinking[0..stream.loop_warm_in], 0..) |*token, i| token.* = @intCast(1000 + i);
    @memset(thinking[stream.loop_warm_in..], 7);
    try std.testing.expectEqual(thinking.len - 1, stream.loopCut(&s, &thinking).?);
    try std.testing.expectEqual(thinking.len, try s.commit(gpa, &thinking, &.{}));
    try std.testing.expectEqual(@as(?u32, 1), s.loop_period);
    try std.testing.expectEqual(@as(?u32, 91), s.popForce());
    _ = try s.commit(gpa, &.{91}, &.{});

    var at: usize = 0;
    while (at < literal.len) {
        const window = literal[at..@min(at + 6, literal.len)];
        try std.testing.expect(stream.loopCut(&s, window) == null);
        try std.testing.expectEqual(window.len, try s.commit(gpa, window, &.{}));
        at += window.len;
    }
    try std.testing.expect(!s.finished and s.answer_loop_period == null and s.answer_long_loop.upto == 0);
    _ = try s.commit(gpa, &.{9}, &.{});
    try std.testing.expect(s.finished and s.reason == .stop and constraint.finished());
}

test "intra-batch long cycle with period smaller than window fires at the exact 1-token boundary" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 10, 33 }) |period| {
        var prng = std.Random.DefaultPrng.init(@as(u64, period) + 7);
        const r = prng.random();
        var tokens: std.ArrayList(u32) = .empty;
        defer tokens.deinit(gpa);
        for (0..500) |_| try tokens.append(gpa, 1000 + r.uintLessThan(u32, 40000));
        var passage: std.ArrayList(u32) = .empty;
        defer passage.deinit(gpa);
        for (0..period) |_| try passage.append(gpa, 1000 + r.uintLessThan(u32, 40000));
        while (tokens.items.len < 2200) try tokens.append(gpa, passage.items[(tokens.items.len - 500) % period]);
        const want = 500 + period + long_loop.min_repeat;
        for ([_]usize{ 1, 16, 64 }) |step| {
            var s = try stream.Stream.init(gpa, .{
                .id = "intra",
                .prompt = &.{1},
                .max_new = 3000,
                .think_close = &.{ 90, 91, 92 },
                .think_end = 91,
                .loop_guard = true,
            });
            defer s.deinit(gpa);
            var at: usize = 0;
            while (at < tokens.items.len and s.loop_period == null) {
                const win = tokens.items[at..@min(at + step, tokens.items.len)];
                const take = if (stream.loopCut(&s, win)) |cut| win[0 .. cut + 1] else win;
                const landed = try s.commit(gpa, take, &.{});
                try std.testing.expectEqual(take.len, landed);
                at += landed;
            }
            try std.testing.expectEqual(@as(?u32, @intCast(period)), s.loop_period);
            try std.testing.expectEqual(want, s.emitted().len);
            try std.testing.expect(!s.finished and !s.think_open);
            try std.testing.expectEqualSlices(u32, &.{ 90, 91, 92 }, s.force.items);
        }
    }
}

test "speculative engine matches 1-token decode and keeps cache_len synced on period-10 thinking loop" {
    const gpa = std.testing.allocator;
    const Engine = @import("engine.zig").Engine;
    const fake = @import("fake.zig");
    const et = @import("engine_test.zig");
    const SuffixLookup = @import("proposer.zig").SuffixLookup;
    const pattern = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };

    for ([_]usize{ 55, 60, 65, 70 }) |cycle_after| {
        var plain_out: []u32 = &.{};
        defer gpa.free(plain_out);
        for ([_]bool{ false, true }) |drafts| {
            var cfg = try et.model();
            defer cfg.deinit(gpa);
            var target: fake.Fake = .{ .gpa = gpa, .cycle_after = cycle_after, .probe_prompt = et.p2.len, .pattern = &pattern };
            defer target.deinit();
            var clock: fake.FixedClock = .{};
            var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
            defer engine.deinit();
            var proposer = try SuffixLookup.init(gpa, .{ .min_match = 4 });
            defer proposer.deinit();
            var s = try stream.Stream.init(gpa, .{
                .id = "p10",
                .prompt = &et.p2,
                .max_new = 1500,
                .eos = &.{96},
                .drafts = drafts,
                .proposer = proposer.proposer(),
                .think_close = &.{ 90, 91, 92 },
                .think_end = 91,
                .loop_guard = true,
            });
            defer s.deinit(gpa);
            try engine.addStream(&s);
            var steps: usize = 0;
            while (engine.activeCount() > 0 and steps < 5000) : (steps += 1) {
                try engine.step();
                if (!s.finished and s.pending != null) {
                    const want_cache: u64 = @intCast(if (s.inflight != null) s.context.items.len else s.context.items.len - 1);
                    try std.testing.expectEqual(want_cache, s.cache_len);
                    try std.testing.expectEqual(s.context.items[s.context.items.len - 1], s.pending.?);
                }
            }
            try std.testing.expect(s.finished and s.reason == .stop);
            try std.testing.expectEqual(@as(?u32, 10), s.loop_period);
            if (!drafts) {
                plain_out = try gpa.dupe(u32, s.emitted());
            } else {
                try std.testing.expectEqualSlices(u32, plain_out, s.emitted());
            }
        }
    }
}

test "Engine.conclude trims speculative path, cache_len, and pending when commit breaks early without finishing" {
    const gpa = std.testing.allocator;
    const Engine = @import("engine.zig").Engine;
    const fake = @import("fake.zig");
    const et = @import("engine_test.zig");
    const win = @import("windows.zig");

    var cfg = try et.model();
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();

    const prefix: usize = 500;
    const period: usize = 35;
    var passage: [period]u32 = undefined;
    for (&passage, 0..) |*t, i| t.* = @intCast(20001 + i);

    var s = try stream.Stream.init(gpa, .{
        .id = "early-cut-trim",
        .prompt = &.{1},
        .max_new = 3000,
        .eos = &.{96},
        .think_close = &.{ 90, 91, 92 },
        .think_end = 91,
        .loop_guard = true,
    });
    defer s.deinit(gpa);

    // Unindexed context makes loopCut miss; commit indexes on token 0 and fires on token 1 without finishing.
    const pre_emitted = prefix + period + long_loop.min_repeat - 1;
    try s.context.ensureUnusedCapacity(gpa, pre_emitted);
    for (0..prefix) |i| s.context.appendAssumeCapacity(@intCast(30000 + i));
    for (prefix..pre_emitted) |i| s.context.appendAssumeCapacity(passage[(i - prefix) % period]);

    const start_cache: u64 = @intCast(s.context.items.len - 1);
    s.cache_len = start_cache;
    s.pending = s.context.items[s.context.items.len - 1];

    var next: [4]u32 = undefined;
    for (&next, 0..) |*t, i| t.* = passage[(pre_emitted + i - prefix) % period];
    const tokens = [_]u32{ s.pending.?, next[0], next[1], next[2] };
    const parents = [_]i32{ -1, 0, 1, 2 };
    const positions = [_]u64{ start_cache, start_cache + 1, start_cache + 2, start_cache + 3 };
    const plan: win.Plan = .{ .stream = &s, .position = start_cache, .kind = .copy };

    const out = try engine.conclude(&s, plan, &next, &.{}, &tokens, &parents, &positions);
    try std.testing.expect(!s.finished and !s.think_open);
    try std.testing.expectEqual(@as(?u32, period), s.loop_period);
    try std.testing.expectEqualSlices(u32, &.{ 90, 91, 92 }, s.force.items);
    try std.testing.expectEqual(@as(usize, 2), out.got.len);
    try std.testing.expectEqual(@as(usize, 2), out.path.len);
    try std.testing.expectEqual(@as(usize, 2), out.follow.len);
    try std.testing.expectEqualSlices(u32, next[0..2], out.got);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, out.path);
    try std.testing.expectEqualSlices(u32, next[0..2], out.follow);
    try std.testing.expectEqual(@as(u64, s.context.items.len - 1), s.cache_len);
    try std.testing.expectEqual(next[1], s.pending.?);
    try std.testing.expectEqual(s.context.items[s.context.items.len - 1], s.pending.?);
}

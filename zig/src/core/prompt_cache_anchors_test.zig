//! Regression tests for pre-reasoning prefix anchors (<think>/[THINK]) and mutated-turn split deferral.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const anchors = @import("prompt_anchors.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const fresh = @import("prompt_cache_test.zig").fresh;
const t = std.testing;

const tok_think_open: u32 = 151667;
const tok_bracket_think: u32 = 151668;
const reasoning_tokens = [_]u32{ tok_think_open, tok_bracket_think };

fn makeTokens(a: std.mem.Allocator, len: usize, salt: u32) ![]u32 {
    const out = try a.alloc(u32, len);
    for (out, 0..) |*v, i| v.* = @intCast(100 + (i * 13 + salt) % 50000);
    return out;
}

fn hasMark(marks: []const u32, at: u32) bool {
    return std.mem.indexOfScalar(u32, marks, at) != null;
}

test "prompt_cache_anchors: open <think> and [THINK] anchor complete-message boundary before header for Turn N+1" {
    const gpa = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    for ([_]u32{ tok_think_open, tok_bracket_think }) |open_tok| {
        for ([_]u32{ 0, 1 }) |lookahead| {
            const rules: pc.Rules = .{
                .lookahead = lookahead,
                .min_prompt = 0,
                .min_gap = 256,
                .reasoning_open_tokens = &reasoning_tokens,
            };
            var f: Fake = .{ .gpa = gpa };
            var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 24);
            defer s.deinit();

            // Turn N: messages at 0, 2000, 4000, 6000, 8000; assistant header at 8000..8002, reasoning opens at 8002.
            const turn_n = try makeTokens(a, 9216, 17);
            turn_n[8002] = open_tok;
            const msg_starts = [_]u32{ 0, 2000, 4000, 6000, 8000 };
            s.message_starts = &msg_starts;

            const plan_n = try s.beginUser(a, turn_n, 9200, 0, 0, &.{}, &.{}, null, &.{});
            try t.expect(hasMark(plan_n.marks, 8000));
            try t.expect(hasMark(plan_n.marks, 9200));
            try t.expectEqual(fresh(turn_n), f.pass(&s, turn_n, plan_n));

            // Turn N+1 strips the reasoning block starting at 8002 and keeps final answer + new user message.
            const turn_next = try a.alloc(u32, 8600);
            @memcpy(turn_next[0..8002], turn_n[0..8002]);
            for (turn_next[8002..], 0..) |*v, i| v.* = @intCast(60000 + i);
            s.message_starts = &.{ 0, 2000, 4000, 6000, 8000, 8250 };

            const plan_next = try s.beginUser(a, turn_next, 8590, 0, 0, &.{}, &.{}, null, &.{});
            try t.expectEqual(@as(u32, 8000), plan_next.from);
            try t.expectEqual(@as(u64, 1), s.counts.hits);
            try t.expectEqual(fresh(turn_next), f.pass(&s, turn_next, plan_next));
        }
    }
}

test "prompt_cache_anchors: pre-reasoning anchor survives warm-pass extension under budget pressure" {
    const gpa = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const rules: pc.Rules = .{
        .warm = .on,
        .min_prompt = 0,
        .min_gap = 256,
        .reasoning_open_tokens = &reasoning_tokens,
    };
    const msg_starts = [_]u32{ 0, 2000, 4000, 8000 };
    const turn_n = try makeTokens(a, 8004, 29);
    turn_n[8002] = tok_think_open;

    // Budget fits the 8000 anchor + 9500 warm state + 1 other state, but forces eviction when a new state arrives.
    const budget: u64 = (100 + 8000) + (100 + 9500) + (100 + 3000);
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), rules, budget);
    defer s.deinit();

    // Seed an unrelated non-anchor superseded state that should be evicted before the pre-reasoning anchor.
    const other_short = try makeTokens(a, 1508, 99);
    const other_long = try a.alloc(u32, 3008);
    @memcpy(other_long[0..1508], other_short);
    for (other_long[1508..], 0..) |*v, i| v.* = @intCast(70000 + i);
    _ = f.pass(&s, other_short, try s.beginUser(a, other_short, 1500, 0, 0, &.{}, &.{}, null, &.{}));
    _ = f.pass(&s, other_long, try s.beginUser(a, other_long, 3000, 0, 0, &.{}, &.{}, null, &.{}));

    // Turn N ends at history=8000 with generation prompt opening <think> at 8002 -> anchor=8000, no extra split.
    s.message_starts = &msg_starts;
    const plan_n = try s.beginUser(a, turn_n, 8000, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqualSlices(u32, &.{8000}, plan_n.marks);
    try t.expectEqual(fresh(turn_n), f.pass(&s, turn_n, plan_n));

    // Warm pass extends 8000 through reasoning + answer to 9500; 8000 must stay protected as an anchor.
    const warm = try a.alloc(u32, 9504);
    @memcpy(warm[0..8004], turn_n);
    for (warm[8004..], 0..) |*v, i| v.* = @intCast(40000 + i);
    s.message_starts = &msg_starts;
    const plan_warm = try s.beginUser(a, warm, 9500, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 8000), plan_warm.from);
    try t.expectEqual(fresh(warm), f.pass(&s, warm, plan_warm));

    // Turn N+1 strips <think>...reasoning and diverges at 8002 -> hits the preserved 8000 anchor!
    const stripped = try a.alloc(u32, 8400);
    @memcpy(stripped[0..8002], turn_n[0..8002]);
    for (stripped[8002..], 0..) |*v, i| v.* = @intCast(80000 + i);
    const plan_next = try s.beginUser(a, stripped, 8390, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 8000), plan_next.from);
    try t.expectEqual(fresh(stripped), f.pass(&s, stripped, plan_next));
}

test "prompt_cache_anchors: no split-allowance double charge and strip-preserves-prefix skips redundant split" {
    const gpa = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const msg_starts = [_]u32{ 1000, 3000, 5000, 7000, 9000, 11000 };
    const prompt = try makeTokens(a, 12008, 41);
    prompt[11002] = tok_bracket_think;

    // With message_starts=4, placing the pre-reasoning boundary at 11000 must count inside the 4-split allowance.
    var f1: Fake = .{ .gpa = gpa };
    var s1 = pc.Store.init(gpa, f1.snapshots(), .{
        .min_prompt = 0,
        .min_gap = 256,
        .message_starts = 4,
        .reasoning_open_tokens = &reasoning_tokens,
    }, 1 << 24);
    defer s1.deinit();
    s1.message_starts = &msg_starts;
    const p1 = try s1.beginUser(a, prompt, 12000, 0, 0, &.{}, &.{}, null, &.{});
    try t.expect(hasMark(p1.marks, 11000));
    try t.expect(hasMark(p1.marks, 12000));
    try t.expectEqual(@as(usize, 5), p1.marks.len);

    // When template stays an exact prefix after stripping reasoning (history <= open_at), no extra split is added.
    const prompt_gen = try makeTokens(a, 11008, 43);
    prompt_gen[11002] = tok_think_open;
    var f2: Fake = .{ .gpa = gpa };
    var s2 = pc.Store.init(gpa, f2.snapshots(), .{
        .min_prompt = 0,
        .min_gap = 256,
        .reasoning_open_tokens = &reasoning_tokens,
        .reasoning_strip_preserves_prefix = true,
    }, 1 << 24);
    defer s2.deinit();
    s2.message_starts = &msg_starts;
    const p2 = try s2.beginUser(a, prompt_gen, 11000, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqualSlices(u32, &.{11000}, p2.marks);
    try t.expectEqual(@as(u32, 0), s2.active_anchor_at);
}

test "prompt_cache_anchors: mutated trailing assistant turn snaps to preceding complete-message anchor" {
    const gpa = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 256 };
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 24);
    defer s.deinit();

    const msg_starts = [_]u32{ 0, 2000, 4000, 6000, 8000 };
    const turn1 = try makeTokens(a, 9008, 53);
    s.message_starts = &msg_starts;
    const p1 = try s.beginUser(a, turn1, 9000, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(fresh(turn1), f.pass(&s, turn1, p1));

    // Turn 2 mutates trailing assistant turn at 8050 (inside message starting at 8000) and appends new user turn.
    const turn2 = try a.alloc(u32, 9208);
    @memcpy(turn2[0..9000], turn1[0..9000]);
    turn2[8050] +%= 7;
    for (turn2[9000..], 0..) |*v, i| v.* = @intCast(51000 + i);
    s.message_starts = &.{ 0, 2000, 4000, 6000, 8000, 9000 };
    const p2 = try s.beginUser(a, turn2, 9200, 0, 0, &.{}, &.{}, null, &.{});
    try t.expect(hasMark(p2.marks, 8000));
    try t.expect(!hasMark(p2.marks, 8050));
    try t.expectEqual(fresh(turn2), f.pass(&s, turn2, p2));

    // Turn 3 mutates trailing assistant turn even earlier (at 8001) -> hits complete-message anchor 8000!
    const turn3 = try a.dupe(u32, turn2);
    turn3[8001] +%= 11;
    const p3 = try s.beginUser(a, turn3, 9200, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 8000), p3.from);
    try t.expectEqual(@as(u64, 1), s.counts.hits);
    try t.expectEqual(fresh(turn3), f.pass(&s, turn3, p3));
}

test "prompt_cache_anchors: uneconomical interior splits defer when marginal new prefill is below split+copy cost" {
    const gpa = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // splitCopyCost(8150) = max(256, 8150 * 50 / 1000) = 407 tokens.
    const rules: pc.Rules = .{
        .min_prompt = 0,
        .min_gap = 256,
        .reasoning_open_tokens = &reasoning_tokens,
    };
    try t.expect(!anchors.isEconomicalSplit(rules, 8000, 8150, true));
    try t.expect(anchors.isEconomicalSplit(rules, 8000, 8600, true));

    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 24);
    defer s.deinit();

    // Turn 1 caches 8000 cleanly.
    const t1 = try makeTokens(a, 8008, 71);
    s.message_starts = &.{ 0, 4000, 8000 };
    _ = f.pass(&s, t1, try s.beginUser(a, t1, 8000, 0, 0, &.{}, &.{}, null, &.{}));

    // Turn 2 resumes from 8000 and opens <think> at 8152 (marginal new prefill 150 < 407) -> deferred!
    const t2 = try a.alloc(u32, 8508);
    @memcpy(t2[0..8000], t1[0..8000]);
    for (t2[8000..], 0..) |*v, i| v.* = @intCast(61000 + i);
    t2[8152] = tok_think_open;
    s.message_starts = &.{ 0, 4000, 8000, 8150 };
    const p2 = try s.beginUser(a, t2, 8500, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 8000), p2.from);
    try t.expect(!hasMark(p2.marks, 8150));
    try t.expectEqual(@as(u64, 1), s.deferred_splits);
    try t.expectEqual(@as(u32, 8000), s.active_anchor_at);
    try t.expectEqual(fresh(t2), f.pass(&s, t2, p2));

    // Turn 3 grows 600 tokens past 8000 to message boundary 8600 (600 >= 430) -> economical anchor admitted!
    const t3 = try a.alloc(u32, 9208);
    @memcpy(t3[0..8000], t1[0..8000]);
    for (t3[8000..], 0..) |*v, i| v.* = @intCast(63000 + i);
    t3[8602] = tok_think_open;
    s.message_starts = &.{ 0, 4000, 8000, 8600 };
    const p3 = try s.beginUser(a, t3, 9200, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 8000), p3.from);
    try t.expect(hasMark(p3.marks, 8600));
    try t.expectEqual(@as(u64, 1), s.deferred_splits);
    try t.expectEqual(fresh(t3), f.pass(&s, t3, p3));
}

test "prompt_cache_anchors: deferred uneconomical boundary is excluded by message_starts=4 planner too" {
    const gpa = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const rules: pc.Rules = .{
        .min_prompt = 0,
        .min_gap = 256,
        .message_starts = 4,
        .split_copy_cost_permille = 50,
        .reasoning_open_tokens = &reasoning_tokens,
    };
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 24);
    defer s.deinit();

    const base = try makeTokens(a, 8008, 71);
    const p0 = try s.beginUser(a, base, 8000, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(fresh(base), f.pass(&s, base, p0));

    // Resume at 8000; msg boundary 8300 with reasoning opener 8302: gain 300 < copy_cost(8300) = 415.
    const ext = try a.alloc(u32, 9200);
    @memcpy(ext[0..8008], base);
    for (ext[8008..], 0..) |*v, i| v.* = @intCast(51000 + i);
    ext[8302] = tok_think_open;
    const msg_starts = [_]u32{ 2000, 4000, 6000, 8000, 8300 };
    s.message_starts = &msg_starts;
    const plan = try s.beginUser(a, ext, 9180, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 8000), plan.from);
    try t.expect(s.deferred_splits >= 1);
    try t.expectEqual(@as(u32, 8300), s.deferred_anchor_at);
    try t.expect(!hasMark(plan.marks, 8300));
    try t.expectEqual(@as(u32, 8000), s.active_anchor_at);
    try t.expectEqual(fresh(ext), f.pass(&s, ext, plan));
}

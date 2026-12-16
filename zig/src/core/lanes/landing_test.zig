//! landing.zig on a stream: the cue and close at the plan's indices, today's tokens unarmed, and "auto" settling.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const ae = @import("adaptive_effort.zig");
const ld = @import("landing.zig");
const Row = @import("logprob.zig").Row;
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const et = @import("engine_test.zig");

const gpa = std.testing.allocator;
const t = std.testing;
const close = [_]u32{ 97, 98 }; // past the fake's vocabulary: only a forced close writes them
const cue = [_]u32{ 99, 100, 101, 102 };

/// One stream on the fake target to `max_new`, drafted or plain; the caller frees the emitted tokens.
fn run(drafts: bool, budget: u32, think_end: i64, landing: ?ld.Spec) ![]u32 {
    var cfg = try et.model();
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .probe_prompt = et.p2.len };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var p = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer p.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "land", .prompt = &et.p2, .max_new = 120, .drafts = drafts, .proposer = p.proposer(), .think_budget = budget, .think_close = &close, .think_end = think_end, .landing = landing });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    var steps: usize = 0;
    while (engine.activeCount() > 0 and steps < 5000) : (steps += 1) try engine.step();
    try t.expect(s.finished);
    return gpa.dupe(u32, s.emitted());
}

fn planOf(budget: u32) !ae.Plan {
    return (try ae.plan(budget, .{ .cue_len = cue.len, .lead = 12 })).?;
}

test "thinking landing: the cue fills the plan's indices and the close starts at close_at, plain and drafted" {
    const p = try planOf(60);
    try t.expectEqual(ae.Plan{ .warn_at = 47, .cue_len = 4, .close_at = 59 }, p);
    for ([_]bool{ false, true }) |drafts| {
        const plain = try run(drafts, 60, 98, null);
        defer gpa.free(plain);
        const landed = try run(drafts, 60, 98, .{ .plan = p, .cue = &cue });
        defer gpa.free(landed);
        try t.expectEqual(@as(usize, 120), landed.len);
        try t.expectEqualSlices(u32, plain[0..p.warn_at], landed[0..p.warn_at]);
        try t.expectEqualSlices(u32, &cue, landed[p.warn_at..][0..cue.len]);
        for (landed[p.warn_at + cue.len .. p.close_at]) |x| try t.expect(x < fake.vocab);
        try t.expectEqualSlices(u32, &close, landed[p.close_at..][0..close.len]);
        try t.expectEqualSlices(u32, &close, plain[p.close_at..][0..close.len]);
    }
}

test "thinking landing: a think block that ends before the cue commits the unarmed stream's tokens, auto's rows included" {
    for ([_]bool{ false, true }) |drafts| {
        const free = try run(drafts, 0, -1, null);
        defer gpa.free(free);
        var i: usize = 5; // the first token from 5 on that the reply had not written yet ends its think block
        while (std.mem.indexOfScalar(u32, free[0..i], free[i]) != null) i += 1;
        try t.expect(i < 40);
        const end = free[i];
        const plain = try run(drafts, 60, end, null);
        defer gpa.free(plain);
        const armed = try run(drafts, 60, end, .{ .plan = try planOf(60), .cue = &cue, .auto = .{} });
        defer gpa.free(armed);
        try t.expectEqualSlices(u32, free, plain);
        try t.expectEqualSlices(u32, plain, armed);
    }
}

test "thinking landing: a settled auto moves the cue to the end of the settling commit, keeping its lead" {
    for ([_]bool{ false, true }) |drafts| {
        const p = try planOf(100);
        const plain = try run(drafts, 100, 98, null);
        defer gpa.free(plain);
        const auto: ae.Auto = .{ .settle_nll = 1, .min_think = 8, .settle_run = 4 };
        const landed = try run(drafts, 100, 98, .{ .plan = p, .cue = &cue, .auto = auto });
        defer gpa.free(landed);
        const at = std.mem.indexOfScalar(u32, landed, cue[0]).?;
        try t.expect(at >= 11 and at < p.warn_at);
        try t.expectEqualSlices(u32, plain[0..at], landed[0..at]);
        try t.expectEqualSlices(u32, &cue, landed[at..][0..cue.len]);
        try t.expectEqualSlices(u32, &close, landed[at + p.lead() ..][0..close.len]);
        try t.expectEqual(@as(usize, 1), std.mem.count(u32, landed, &cue));
    }
}

fn rows(out: []Row, nll: f32) []Row {
    for (out) |*r| r.* = .{ .token = 1, .logprob = -nll };
    return out;
}

test "thinking landing: auto settles only after a low run past min_think and lands where its commit ends" {
    const auto: ae.Auto = .{ .alpha = 0.5, .min_think = 4, .settle_run = 3 };
    var s = try sm.Stream.init(gpa, .{ .id = "auto", .prompt = &.{ 1, 2 }, .max_new = 200, .think_budget = 100, .think_close = &close, .think_end = 98, .landing = .{ .plan = try planOf(100), .cue = &cue, .auto = auto } });
    defer s.deinit(gpa);
    try t.expectEqual(@as(?u8, 0), s.logprobs);
    var buf: [8]Row = undefined;
    const toks: [8]u32 = @splat(5);
    _ = try s.commit(gpa, toks[0..5], rows(buf[0..5], 2)); // high NLL: no run
    _ = try s.commit(gpa, toks[0..1], rows(buf[0..1], std.math.nan(f32))); // a NaN resets
    try t.expectEqual(@as(u32, 87), s.landing.?.plan.warn_at);
    try t.expect(!s.cutsNext());
    _ = try s.commit(gpa, toks[0..8], rows(buf[0..8], 0.01)); // EMA under 0.35 at its 3rd token, run 3 at the 5th
    try t.expectEqual(ae.Plan{ .warn_at = 14, .cue_len = 4, .close_at = 26 }, s.landing.?.plan);
    try t.expect(s.cutsNext() and s.budgetWithin(1) and s.draftRoom() == 1);
    try t.expectEqual(@as(u32, 99), try s.startStage(gpa, 0));
    try t.expectEqualSlices(u32, cue[1..], s.force.items);
    try t.expect(s.landing.?.cued and s.landing.?.auto == null);
    var fixed = try sm.Stream.init(gpa, .{ .id = "fixed", .prompt = &.{1}, .max_new = 8, .think_budget = 100, .think_close = &close, .landing = .{ .plan = try planOf(100), .cue = &cue } });
    defer fixed.deinit(gpa);
    try t.expectEqual(@as(?u8, null), fixed.logprobs);
}

test "thinking landing: room and within stop a round on the cue, then on the close" {
    var s = try sm.Stream.init(gpa, .{ .id = "room", .prompt = &.{1}, .max_new = 200, .think_budget = 60, .think_close = &close, .think_end = 98, .landing = .{ .plan = try planOf(60), .cue = &cue } });
    defer s.deinit(gpa);
    const toks: [40]u32 = @splat(5);
    _ = try s.commit(gpa, &toks, &.{});
    try t.expectEqual(@as(i64, 8), s.draftRoom());
    try t.expect(s.budgetWithin(8) and !s.budgetWithin(7));
    try t.expectEqual(@as(?usize, 7), s.thinkCut(&toks));
    _ = try s.commit(gpa, toks[0..7], &.{});
    try t.expectEqual(@as(u32, cue[0]), try s.startStage(gpa, 0));
    _ = try s.commit(gpa, &.{cue[0]}, &.{});
    while (s.popForce()) |x| _ = try s.commit(gpa, &.{x}, &.{});
    try t.expectEqual(@as(usize, 51), s.emitted().len);
    try t.expectEqual(@as(i64, 9), s.draftRoom());
    try t.expect(!s.cutsNext() and s.budgetWithin(9) and !s.budgetWithin(8));
    _ = try s.commit(gpa, toks[0..8], &.{});
    try t.expect(s.cutsNext());
    try t.expectEqual(@as(u32, close[0]), try s.startStage(gpa, 0));
}

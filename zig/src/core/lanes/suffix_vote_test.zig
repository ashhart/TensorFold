const std = @import("std");
const Suffix = @import("proposer.zig").SuffixLookup;
const fixture = @import("drafted_test.zig");
const a = std.testing.allocator;
const history = [_]u32{ 9, 1, 2, 3, 4, 5, 7, 1, 2, 3, 4, 5, 8, 1, 2, 3, 4, 5, 6, 1, 2, 3 };

test "suffix vote: recover short agreement without exaggerating the suffix or indexing drafted tails" {
    for ([_]bool{ true, false }) |chain| {
        var p = try Suffix.init(a, .{ .chain = chain, .vote_below = 8 });
        defer p.deinit();
        const pr = p.proposer();
        const prefix = history[0 .. history.len - 1];
        try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, try pr.proposeAfter(prefix, &.{3}, 8));
        try std.testing.expectEqual(prefix.len, p.indexed);
        try std.testing.expectEqual(@as(i64, 3), pr.lastMatch());
        try std.testing.expect(pr.eligible(8));
        try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, try pr.propose(&history, 8));
        try std.testing.expectEqual(@as(usize, 0), (try pr.propose(&history, 1)).len);
        try std.testing.expect(!pr.eligible(8));
        p.params.max_scan = 2;
        try std.testing.expectEqual(@as(usize, 0), (try pr.propose(&history, 8)).len);
        p.params.max_scan = 0;
        p.params.vote_below = 0;
        try std.testing.expectEqual(@as(usize, 0), (try pr.propose(&history, 8)).len);
    }
}

test "suffix vote: real lane verifier keeps the serial reply across shared and restored execution" {
    for ([_]?@import("sampling.zig").Sampling{ null, fixture.sampled }) |sampling| {
        const reference = try fixture.run(&.{.{ .prompt = &history, .drafts = false, .sampling = sampling }}, .plain, false);
        defer fixture.freeOut(reference);
        for ([_]u32{ 0, 6 }) |restored| for ([_]bool{ false, true }) |share| {
            const c: fixture.Case = .{ .prompt = &history, .sampling = sampling, .restored = restored, .suffix_vote = true, .root_copies = true };
            const result = try fixture.run(if (share) &.{ c, c } else &.{c}, .wrapped, share);
            defer fixture.freeOut(result);
            for (result.tokens) |ids| try std.testing.expectEqualSlices(u32, reference.tokens[0], ids);
        };
    }
}

test "suffix vote: a short match actually enters the lane plan and obeys the copy cap" {
    const fake = @import("fake.zig");
    const win = @import("windows.zig");
    var cfg = try @import("config.zig").Config.init(a, fixture.base(), 16, 15);
    defer cfg.deinit(a);
    cfg.copy_cap = null;
    var target = fake.Fake{ .gpa = a };
    defer target.deinit();
    var clock = fake.FixedClock{};
    var engine = @import("engine.zig").Engine.init(a, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var lookup = try Suffix.init(a, .{ .min_match = 4 });
    defer lookup.deinit();
    var stream = try @import("stream.zig").Stream.init(a, .{ .id = "vote", .prompt = &history, .max_new = 30, .proposer = lookup.proposer() });
    defer stream.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), (try win.copyProposal(&engine, &stream)).tokens.len);
    lookup.params.vote_below = cfg.enter_match;
    stream.proposer = lookup.proposer();
    try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, (try win.copyProposal(&engine, &stream)).tokens);
    cfg.copy_cap = 1;
    const plan = try win.plan(&engine, &stream, null);
    try std.testing.expectEqual(win.Kind.copy, plan.kind);
    try std.testing.expectEqualSlices(u32, &.{4}, plan.tokens);
}

const Result = struct { tokens: [4]u32, rounds: u64, drafted: u64, accepted: u64 };

fn verifyVote(prompt: []const u32, enabled: bool) !Result {
    const fake = @import("fake.zig");
    var model = fixture.base();
    model.gpu_tokens = false;
    var cfg = try @import("config.zig").Config.init(a, model, 16, 15);
    defer cfg.deinit(a);
    var target = fake.Fake{ .gpa = a };
    defer target.deinit();
    var clock = fake.FixedClock{};
    var lookup = try Suffix.init(a, .{ .min_match = 4, .vote_below = if (enabled) cfg.enter_match else 0 });
    defer lookup.deinit();
    var stream = try @import("stream.zig").Stream.init(a, .{ .id = "vote", .prompt = prompt, .max_new = 4, .proposer = lookup.proposer() });
    defer stream.deinit(a);
    var engine = @import("engine.zig").Engine.init(a, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    try engine.addStream(&stream);
    while (engine.activeCount() > 0) try engine.step();
    try std.testing.expectEqual(@as(usize, 4), stream.emitted().len);
    return .{ .tokens = stream.emitted()[0..4].*, .rounds = target.rounds, .drafted = stream.drafted, .accepted = stream.accepted };
}

test "suffix vote: two correct guesses save two verifier rounds and a wrong vote rolls back" {
    for ([_]u32{ 27, 28 }) |guess| {
        // Balance the first token so both prompts produce the same target sequence.
        const prompt = [_]u32{ 29 - 3 * (guess - 27), 1, 2, 3, guess, 25, 7, 1, 2, 3, guess, 25, 8, 1, 2, 3, guess, 25, 6, 1, 2 };
        const serial = try verifyVote(&prompt, false);
        const result = try verifyVote(&prompt, true);
        try std.testing.expectEqualSlices(u32, &.{ 3, 27, 25, 9 }, &serial.tokens);
        try std.testing.expectEqualSlices(u32, &serial.tokens, &result.tokens);
        try std.testing.expectEqual(@as(u64, 0), serial.drafted);
        try std.testing.expectEqual(@as(u64, 2), result.drafted);
        try std.testing.expectEqual(@as(u64, if (guess == 27) 2 else 0), result.accepted);
        try std.testing.expectEqual(serial.rounds, result.rounds + result.accepted);
    }
}

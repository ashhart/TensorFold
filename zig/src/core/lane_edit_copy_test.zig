//! Host tests for live `core/edit_copy_drafter` wiring inside `lanes/proposer.zig` (`TF_EDIT_COPY_DRAFT=1`).
const std = @import("std");
const lanes = @import("lanes");
const ecd = @import("edit_copy_drafter/root.zig");
const lane_edit_copy = @import("lane_edit_copy.zig");
const t = std.testing;

test "edit_copy_drafter live proposer: single-occurrence file-rewrite drafting, rollback on mismatch, cooldown backoff" {
    const gpa = t.allocator;
    var lookup = try lanes.SuffixLookup.init(gpa, .{ .min_match = 6 });
    defer lookup.deinit();
    try lane_edit_copy.attach(gpa, &lookup, 6, true);
    const prop = lookup.proposer();

    // 1. Single-occurrence file-rewrite prompt: 7-token match yields full copy_only + skip_chain!
    const history = [_]u32{ 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 900, 901, 902, 101, 102, 103, 104, 105, 106, 107 };
    const draft = try prop.propose(&history, 6);
    try t.expectEqualSlices(u32, &.{ 108, 109, 110, 111, 112, 113 }, draft);
    try t.expect(prop.lastMatch() >= 7);
    try t.expect(prop.vtable.skip_chain.?(prop.ptr, draft.len));

    // Positive observation keeps copy EWMA healthy.
    prop.observe(@intCast(draft.len), @intCast(draft.len));

    // 2. Rollback on mismatch / history truncation: rewinds SuffixIndex cleanly without stale suffix hits.
    const edited = [_]u32{ 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 900, 901, 902, 777, 778, 779 };
    const after_edit = try prop.propose(&edited, 6);
    try t.expectEqual(@as(usize, 0), after_edit.len);

    // 3. Cooldown backoff: 3 consecutive zero-accept rounds enter Arbiter cooldown and suppress weak proposals.
    const weak_hist = [_]u32{ 201, 202, 203, 204, 205, 206, 207, 208, 888, 201, 202, 203 };
    for (0..3) |_| {
        const w = try prop.propose(&weak_hist, 4);
        if (w.len > 0) prop.observe(@intCast(w.len), 0);
    }
    const suppressed = try prop.propose(&weak_hist, 4);
    try t.expectEqual(@as(usize, 0), suppressed.len);

    // Cooldown ticks down cleanly via `round()` and recovers proposals.
    for (0..4) |_| prop.round(1, 0);
    const recovered = try prop.propose(&weak_hist, 4);
    try t.expect(recovered.len > 0 and recovered[0] == 204);
}

test "edit_copy_drafter live proposer: 100% exactness across greedy and seeded stochastic decoding" {
    const gpa = t.allocator;

    // A. Full lanes.Engine round loop comparison: edit-copy OFF vs edit-copy ON is bit-exact for greedy & seeded!
    const prompt = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 88, 87, 10, 11, 12, 13, 14 };
    for ([_]bool{ false, true }) |sampled| {
        var out_off: [16]u32 = undefined;
        var len_off: usize = 0;
        var out_on: [16]u32 = undefined;
        var len_on: usize = 0;

        for ([_]bool{ false, true }) |use_edit_copy| {
            var target: lanes.fake.Fake = .{ .gpa = gpa };
            defer target.deinit();
            var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .copy_drafts = true, .root_copies = true }, 8, 7);
            defer cfg.deinit(gpa);
            var clock: lanes.fake.FixedClock = .{};
            var eng = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
            defer eng.deinit();

            var lookup = try lanes.SuffixLookup.init(gpa, .{ .min_match = 6 });
            defer lookup.deinit();
            if (use_edit_copy) try lane_edit_copy.attach(gpa, &lookup, 7, false);

            var stream = try lanes.Stream.init(gpa, .{
                .id = "rewrite",
                .prompt = &prompt,
                .max_new = 12,
                .drafts = true,
                .sampling = if (sampled) .{ .seed = 42, .temperature = 0.7 } else null,
                .proposer = lookup.proposer(),
            });
            defer stream.deinit(gpa);
            try eng.addStream(&stream);
            while (eng.live.items.len > 0) try eng.step();

            const generated = stream.emitted();
            if (use_edit_copy) {
                @memcpy(out_on[0..generated.len], generated);
                len_on = generated.len;
            } else {
                @memcpy(out_off[0..generated.len], generated);
                len_off = generated.len;
            }
        }
        try t.expectEqual(len_off, len_on);
        try t.expectEqualSlices(u32, out_off[0..len_off], out_on[0..len_on]);
    }

    // B. Seeded stochastic + greedy transcript exactness verification through core/edit_copy_drafter oracle.
    const Oracle = struct {
        dists: []const ecd.CandidateDist,
        pub fn nextToken(self: @This(), _: []const ecd.Token, mode: ecd.SamplingMode, seed: u64, step: u64) !ecd.Token {
            return ecd.samplePosition(self.dists[@intCast(step % self.dists.len)], mode, seed, step);
        }
    };
    const NoNeural = struct {
        pub fn draftTokens(_: @This(), _: []const ecd.Token, _: u16, _: []ecd.Token) !usize {
            return 0;
        }
    };
    const dists = [_]ecd.CandidateDist{
        .{ .tokens = &.{ 15, 42, 7 }, .weights = &.{ 50, 30, 20 } },
        .{ .tokens = &.{ 16, 43, 8 }, .weights = &.{ 40, 40, 20 } },
        .{ .tokens = &.{ 17, 44, 9 }, .weights = &.{ 60, 25, 15 } },
        .{ .tokens = &.{ 18, 45, 10 }, .weights = &.{ 45, 35, 20 } },
        .{ .tokens = &.{ 19, 46, 11 }, .weights = &.{ 55, 25, 20 } },
        .{ .tokens = &.{ 20, 47, 12 }, .weights = &.{ 70, 20, 10 } },
    };
    const oracle: Oracle = .{ .dists = &dists };
    const no_neural: NoNeural = .{};
    for ([_]ecd.SamplingMode{ .greedy, .seeded_stochastic }) |mode| {
        var idx = try ecd.SuffixIndex.init(gpa, .{ .ring_capacity = 256, .bucket_count = 128, .memory_budget = 512 * 1024 });
        defer idx.deinit();
        var arb = try ecd.Arbiter.init(.{ .max_draft_k = 4, .neural_available = false });
        const proof = try ecd.verifyTranscript(gpa, &idx, &arb, &prompt, dists.len, mode, 0xCAFE_BEEF_1234_5678, oracle, no_neural);
        try t.expect(proof.isBitExact());
        try t.expectEqual(@as(u64, dists.len), proof.tokens_emitted);
    }
}

test "edit_copy_drafter syncHistory detects deep divergence beyond 32 tokens with identical tail" {
    const gpa = t.allocator;
    var lookup = try lanes.SuffixLookup.init(gpa, .{ .min_match = 6 });
    defer lookup.deinit();
    try lane_edit_copy.attach(gpa, &lookup, 6, false);
    const prop = lookup.proposer();

    var h1: [96]u32 = undefined;
    for (&h1, 0..) |*slot, i| slot.* = @intCast(1000 + i);
    // Append a query matching earlier prefix 1005..1011 (followed by 1012..1017).
    var q1: [103]u32 = undefined;
    @memcpy(q1[0..96], &h1);
    for (0..7) |i| q1[96 + i] = @intCast(1005 + i);
    const d1 = try prop.propose(&q1, 6);
    try t.expectEqualSlices(u32, &.{ 1012, 1013, 1014, 1015, 1016, 1017 }, d1);

    // Mutate tokens >60 positions back (1012..1017 -> 5000..5005) while keeping the last 40+ tokens identical!
    var q2 = q1;
    for (0..6) |i| q2[12 + i] = @intCast(5000 + i);
    const d2 = try prop.propose(&q2, 6);
    try t.expectEqualSlices(u32, &.{ 5000, 5001, 5002, 5003, 5004, 5005 }, d2);
}

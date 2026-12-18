//! Standalone host safety tests for speculate.zig bounds, empty/short slices, and lookahead clamping.
const std = @import("std");
const spec = @import("speculate.zig");
const samp = @import("sampler.zig");

test "speculate safety: empty and short slices return safe results without assert crash or OOB" {
    var v = spec.SpecVerifier.init(2, 16);

    // Empty target_argmax or missing bonus slot must not panic or read OOB.
    const r_empty = v.verifyGreedyChain(&.{ 10, 20 }, &.{});
    try std.testing.expectEqual(@as(usize, 0), r_empty.emitted_count);
    try std.testing.expectEqual(@as(usize, 0), r_empty.kept_count);

    const r_short = v.verifyGreedyChain(&.{ 10, 20, 30 }, &.{ 10, 99 });
    try std.testing.expectEqual(@as(usize, 1), r_short.accepted_drafts);
    try std.testing.expectEqualSlices(u32, &.{ 10, 99 }, r_short.emittedSlice());
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, r_short.keptSlice());

    // Empty or mismatched-length tree inputs must not underflow n_rows - 1 or read OOB.
    const t_empty = v.verifyGreedyTree(&.{}, &.{}, &.{});
    try std.testing.expectEqual(@as(usize, 0), t_empty.emitted_count);
    try std.testing.expectEqual(@as(usize, 0), t_empty.kept_count);

    const t_short = v.verifyGreedyTree(&.{ 5, 11, 12 }, &.{ -1, 0 }, &.{ 11, 77 });
    try std.testing.expectEqual(@as(usize, 1), t_short.accepted_drafts);
    try std.testing.expectEqualSlices(u32, &.{ 11, 77 }, t_short.emittedSlice());
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, t_short.keptSlice());

    // Sampled chain verifiers with empty target distributions/logits must return cleanly.
    var rng = samp.Rng.init(42);
    const s_empty = v.verifySampledChainDists(&.{10}, &.{}, &.{}, &rng);
    try std.testing.expectEqual(@as(usize, 0), s_empty.emitted_count);
    const l_empty = try v.verifySampledChain(std.testing.allocator, &.{10}, &.{}, &.{}, .{}, &rng);
    try std.testing.expectEqual(@as(usize, 0), l_empty.emitted_count);
    const sp_empty = try v.verifySampledChainSparse(std.testing.allocator, &.{10}, &.{}, &.{}, .{}, &rng);
    try std.testing.expectEqual(@as(usize, 0), sp_empty.emitted_count);
}

test "speculate safety: updateLookahead and recordRound clamp accepted <= proposed and keep exact parity" {
    var v = spec.SpecVerifier.init(2, 16);
    v.updateLookahead(4, 99);
    try std.testing.expect(v.ema_accept_rate <= 1.0);
    v.stats.recordRound(4, 99, 5, true);
    try std.testing.expect(v.stats.acceptanceRate() <= 1.0);

    // Valid greedy chain and tree remain 100% bit-exact.
    var v2 = spec.SpecVerifier.init(2, 16);
    const r = v2.verifyGreedyChain(&.{ 1, 2, 3 }, &.{ 1, 2, 3, 9 });
    try std.testing.expectEqual(@as(usize, 3), r.accepted_drafts);
    try std.testing.expect(r.all_accepted);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 9 }, r.emittedSlice());
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, r.keptSlice());
}

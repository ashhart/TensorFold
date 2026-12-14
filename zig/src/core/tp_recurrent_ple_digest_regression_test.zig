//! Regressions for head-sharded reference enforcement and rollback acceptance-count binding.
const std = @import("std");
const td = @import("tp_recurrent_ple_digest.zig");
const host = @import("tp_recurrent_ple_digest_test.zig");
const t = std.testing;

test "head-sharded verification refuses missing or mismatched references without incrementing verified count" {
    for ([_]u32{ 2, 4 }) |world| {
        var cluster = host.Cluster.init(world, true);
        var oracle = host.Cluster.init(world, true);
        cluster.advanceAll(17);
        oracle.advanceAll(17);

        var v = try td.Verifier.init(true, world, .head_sharded);
        try t.expectError(error.MissingRecurrentReference, v.checkBoundary(.decode, 1, 0, cluster.inputs(), null));
        try t.expectEqual(@as(u64, 0), v.checkpoints_verified);

        try t.expectError(error.MissingRecurrentReference, v.capturePreDraft(.decode, 1, cluster.inputs(), null));
        try t.expectEqual(@as(u64, 0), v.checkpoints_verified);
        try t.expectEqual(@as(?td.Snapshot, null), v.pre_draft_snapshot);

        var shards: [td.max_world]td.Digest = undefined;
        const good = try oracle.shardDigests(&shards);

        try t.expectError(
            error.RankDigestCountMismatch,
            v.checkBoundary(.decode, 1, 0, cluster.inputs(), good[0 .. world - 1]),
        );
        try t.expectEqual(@as(u64, 0), v.checkpoints_verified);

        // Single-bit mismatch in the last rank's expected shard must fail without counting as verified
        shards[world - 1][0] ^= 1;
        try t.expectError(error.RecurrentDigestMismatch, v.checkBoundary(.decode, 1, 0, cluster.inputs(), good));
        try t.expectEqual(@as(u64, 0), v.checkpoints_verified);
        shards[world - 1][0] ^= 1;

        // Swapped rank references must fail because comparison is bound to rank index
        std.mem.swap(td.Digest, &shards[0], &shards[1]);
        try t.expectError(error.RecurrentDigestMismatch, v.checkBoundary(.decode, 1, 0, cluster.inputs(), good));
        try t.expectEqual(@as(u64, 0), v.checkpoints_verified);
        std.mem.swap(td.Digest, &shards[0], &shards[1]);

        // Uncounted snapshot capture for rollback baselines succeeds without incrementing verified parity
        const baseline = (try v.capturePreDraftSnapshot(.decode, 1, cluster.inputs())).?;
        try t.expectEqual(@as(u64, 0), v.checkpoints_verified);
        try t.expect(v.pre_draft_snapshot != null);
        try t.expectEqual(world, baseline.world);

        // With the valid rank-indexed oracle, verification succeeds and increments checkpoints_verified once
        _ = (try v.checkBoundary(.decode, 1, 0, cluster.inputs(), good)).?;
        try t.expectEqual(@as(u64, 1), v.checkpoints_verified);
    }
}

test "head-sharded verification orders out-of-order rank digests before reference comparison" {
    for ([_]u32{ 2, 4 }) |world| {
        var cluster = host.Cluster.init(world, true);
        var oracle = host.Cluster.init(world, true);
        cluster.advanceAll(23);
        oracle.advanceAll(23);

        var shards: [td.max_world]td.Digest = undefined;
        const expected = try oracle.shardDigests(&shards);

        var digests: [td.max_world]td.RankDigest = undefined;
        const ins = cluster.inputs();
        for (0..world) |i| {
            const rank_idx = world - 1 - i;
            digests[i] = try td.computeRankDigest(world, .decode, 2, 0, ins[rank_idx], null);
        }

        // Missing reference still fails on low-level verifyRankParity even when ranks are out of order
        try t.expectError(
            error.MissingRecurrentReference,
            td.verifyRankParity(digests[0..world], world, .head_sharded, .decode, 2, null),
        );

        // Rank-indexed ordering aligns reversed digests[i] with expected[rank]
        const snap = try td.verifyRankParity(digests[0..world], world, .head_sharded, .decode, 2, expected);
        for (0..world) |r| {
            try t.expectEqual(@as(u32, @intCast(r)), snap.ranks[r].rank);
            try t.expectEqualSlices(u8, &expected[r], &snap.ranks[r].recurrent_digest);
        }

        // Flipping rank 0's reference still catches the mismatch even though rank 0 arrived last
        shards[0][31] ^= 0x80;
        try t.expectError(
            error.RecurrentDigestMismatch,
            td.verifyRankParity(digests[0..world], world, .head_sharded, .decode, 2, expected),
        );
    }
}

test "rollback binds acceptance counts to the saved target across ranks while keeping boundary domains distinct" {
    for ([_]u32{ 2, 4 }) |world| {
        for ([_]td.Layout{ .replicated, .head_sharded }) |layout| {
            var cluster = host.Cluster.init(world, layout == .head_sharded);
            var v = try td.Verifier.init(true, world, layout);
            cluster.advanceAll(31);
            cluster.advanceAll(37);

            const target = (try v.captureSnapshot(.decode, 2, 2, cluster.inputs())).?;
            try t.expectEqual(@as(u32, 2), target.accepted_tokens);

            // Matching restored bytes and step with a wrong accepted_tokens count must be refused
            try t.expectError(error.RollbackDigestMismatch, v.verifyRollbackAgainst(target, 2, 3, cluster.inputs()));
            try t.expectError(error.RollbackDigestMismatch, v.verifyRollbackAgainst(target, 2, 0, cluster.inputs()));
            try t.expectEqual(@as(u64, 0), v.rollbacks_verified);

            // Low-level cross-rank accepted_tokens disagreement: rank 0 matches target, last rank disagrees
            var mixed: [td.max_world]td.RankDigest = undefined;
            const ins = cluster.inputs();
            for (0..world) |r| {
                const count: u32 = if (r == world - 1) 3 else 2;
                mixed[r] = try td.computeRankDigest(world, .rollback, 2, count, ins[r], null);
            }
            try t.expectError(error.RollbackDigestMismatch, td.verifyRollbackParity(target, mixed[0..world], 2));

            // Low-level uniform disagreement: every rank agrees on 1 while target saved 2
            var wrong_all: [td.max_world]td.RankDigest = undefined;
            for (0..world) |r| {
                wrong_all[r] = try td.computeRankDigest(world, .rollback, 2, 1, ins[r], null);
            }
            try t.expectError(error.RollbackDigestMismatch, td.verifyRollbackParity(target, wrong_all[0..world], 2));

            // Matching accepted_tokens succeeds while original and rollback combined_digests stay distinct
            const rolled = (try v.verifyRollbackAgainst(target, 2, 2, cluster.inputs())).?;
            try t.expectEqual(@as(u32, 2), rolled.accepted_tokens);
            try t.expectEqual(@as(u64, 1), v.rollbacks_verified);
            for (0..world) |r| {
                try t.expectEqual(@as(u32, 2), rolled.ranks[r].accepted_tokens);
                try t.expectEqualSlices(u8, &target.ranks[r].recurrent_digest, &rolled.ranks[r].recurrent_digest);
                try t.expectEqualSlices(u8, &target.ranks[r].ple_digest, &rolled.ranks[r].ple_digest);
                try t.expect(!std.mem.eql(u8, &target.ranks[r].combined_digest, &rolled.ranks[r].combined_digest));
            }
        }
    }
}

test "rollback refuses incoherent or corrupted target snapshot metadata" {
    var cluster = host.Cluster.init(2, false);
    cluster.advanceAll(41);
    var v = try td.Verifier.init(true, 2, .replicated);
    const valid = (try v.captureSnapshot(.decode, 1, 2, cluster.inputs())).?;

    var post: [2]td.RankDigest = undefined;
    const ins = cluster.inputs();
    for (0..2) |r| post[r] = try td.computeRankDigest(2, .rollback, 1, 2, ins[r], null);

    var bad_count = valid;
    bad_count.accepted_tokens = 3;
    try t.expectError(error.InvalidRollbackTarget, td.verifyRollbackParity(bad_count, &post, 1));

    var bad_rank_count = valid;
    bad_rank_count.ranks[1].accepted_tokens = 1;
    try t.expectError(error.InvalidRollbackTarget, td.verifyRollbackParity(bad_rank_count, &post, 1));

    var bad_world = valid;
    bad_world.world = 3;
    try t.expectError(error.InvalidRollbackTarget, td.verifyRollbackParity(bad_world, &post, 1));

    var bad_digest = valid;
    bad_digest.ranks[0].combined_digest[0] ^= 1;
    try t.expectError(error.InvalidRollbackTarget, td.verifyRollbackParity(bad_digest, &post, 1));

    var disabled = try td.Verifier.init(false, 2, .head_sharded);
    try t.expectEqual(@as(?td.Snapshot, null), try disabled.captureSnapshot(.decode, 1, 0, cluster.inputs()));
    try t.expectEqual(@as(?td.Snapshot, null), try disabled.capturePreDraftSnapshot(.decode, 1, cluster.inputs()));
    try t.expectEqual(@as(u64, 0), disabled.bytes_hashed);
}

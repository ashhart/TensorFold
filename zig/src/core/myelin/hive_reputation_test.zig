//! Adversarial host tests for the Hive's anti-poisoning reputation and quorum ledger.
const std = @import("std");
const t = std.testing;
const hr = @import("hive_reputation.zig");

fn corroborate(registry: *hr.TrustRegistry, key: []const u8, times: usize) !void {
    for (0..times) |_| try registry.recordCorroboration(key);
}

test "sybil duplicate vote from one key is refused and never inflates quorum" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    const key = "sybilkey0001";
    _ = try registry.registerPeer(key);
    try ledger.castVote(&registry, "genome-sybil-0001", key, .verified_exact, 1_000_000);
    try t.expectError(error.DuplicateVote, ledger.castVote(&registry, "genome-sybil-0001", key, .verified_exact, 1_001_000));
    try t.expectError(error.DuplicateVote, ledger.castVote(&registry, "genome-sybil-0001", key, .slower_or_neutral, 1_002_000));

    const metrics = try ledger.evaluate(&registry, "genome-sybil-0001");
    try t.expectEqual(hr.QuorumState.pending, metrics.state);
    try t.expectEqual(@as(u32, 1), metrics.distinct_peers);
    try t.expectEqual(@as(u64, 2000), metrics.exact_weight_bps);
    try t.expectEqual(@as(u64, 0), metrics.down_weight_bps);
}

test "three distinct corroborated peers promote a genome" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    const keys = [_][]const u8{ "peer-alpha-01", "peer-alpha-02", "peer-alpha-03" };
    for (keys, 0..) |key, index| {
        _ = try registry.registerPeer(key);
        try corroborate(&registry, key, 8);
        try ledger.castVote(&registry, "genome-promote-1", key, .verified_exact, 2_000_000 + @as(i128, index) * 1000);
    }

    const metrics = try ledger.evaluate(&registry, "genome-promote-1");
    try t.expectEqual(hr.QuorumState.promoted, metrics.state);
    try t.expectEqual(@as(u32, 3), metrics.distinct_peers);
    try t.expectEqual(@as(u64, 12000), metrics.exact_weight_bps);
    try t.expectEqual(@as(u64, 0), metrics.down_weight_bps);
    try t.expectEqual(@as(u64, 12000), metrics.total_weight_bps);
}

test "promotion requires exact weight at or above the 75 percent boundary" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    const exact_keys = [_][]const u8{ "peer-exact-01", "peer-exact-02", "peer-exact-03" };
    for (exact_keys, 0..) |key, index| {
        _ = try registry.registerPeer(key);
        try corroborate(&registry, key, 8);
        try ledger.castVote(&registry, "genome-boundary-1", key, .verified_exact, 3_000_000 + @as(i128, index) * 1000);
    }
    const down_key = "peer-down-0001";
    _ = try registry.registerPeer(down_key);
    try corroborate(&registry, down_key, 8);
    try ledger.castVote(&registry, "genome-boundary-1", down_key, .slower_or_neutral, 3_003_000);

    var metrics = try ledger.evaluate(&registry, "genome-boundary-1");
    try t.expectEqual(@as(u64, 12000), metrics.exact_weight_bps);
    try t.expectEqual(@as(u64, 4000), metrics.down_weight_bps);
    try t.expectEqual(@as(u64, 16000), metrics.total_weight_bps);
    try t.expectEqual(hr.QuorumState.promoted, metrics.state);

    const down_key_two = "peer-down-0002";
    _ = try registry.registerPeer(down_key_two);
    try ledger.castVote(&registry, "genome-boundary-1", down_key_two, .slower_or_neutral, 3_004_000);
    metrics = try ledger.evaluate(&registry, "genome-boundary-1");
    try t.expectEqual(@as(u64, 18000), metrics.total_weight_bps);
    try t.expect(metrics.exact_weight_bps * 4 < metrics.total_weight_bps * 3);
    try t.expectEqual(hr.QuorumState.contested, metrics.state);
}

test "one trusted exactness mismatch veto quarantines ten upvotes until supermajority override" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    var up_keys: [10][]const u8 = undefined;
    var up_buffers: [10][24]u8 = undefined;
    for (0..10) |index| {
        up_keys[index] = try std.fmt.bufPrint(&up_buffers[index], "peer-up-{d:0>4}", .{index});
        _ = try registry.registerPeer(up_keys[index]);
        try ledger.castVote(&registry, "genome-veto-0001", up_keys[index], .verified_exact, 4_000_000 + @as(i128, index) * 1000);
    }
    var metrics = try ledger.evaluate(&registry, "genome-veto-0001");
    try t.expectEqual(hr.QuorumState.promoted, metrics.state);
    try t.expectEqual(@as(u64, 20000), metrics.exact_weight_bps);

    const veto_key = "peer-veto-0001";
    _ = try registry.registerPeer(veto_key);
    try ledger.castVote(&registry, "genome-veto-0001", veto_key, .exactness_mismatch, 4_100_000);
    metrics = try ledger.evaluate(&registry, "genome-veto-0001");
    try t.expectEqual(hr.QuorumState.quarantined, metrics.state);
    try t.expectEqual(@as(u32, 1), metrics.veto_count);
    try t.expectEqual(@as(u64, 20000), metrics.exact_weight_bps);

    try t.expectEqual(false, try ledger.tryOverrideQuarantine(&registry, "genome-veto-0001"));
    try t.expectEqual(hr.QuorumState.quarantined, (try ledger.evaluate(&registry, "genome-veto-0001")).state);

    for (up_keys) |key| try corroborate(&registry, key, 6);
    try t.expectEqual(true, try ledger.tryOverrideQuarantine(&registry, "genome-veto-0001"));
    metrics = try ledger.evaluate(&registry, "genome-veto-0001");
    try t.expectEqual(hr.QuorumState.promoted, metrics.state);
    try t.expectEqual(@as(u32, 0), metrics.veto_count);
    try t.expectEqual(@as(u64, 35000), metrics.exact_weight_bps);

    const fresh_veto = "peer-veto-0002";
    _ = try registry.registerPeer(fresh_veto);
    try ledger.castVote(&registry, "genome-veto-0001", fresh_veto, .exactness_mismatch, 4_200_000);
    metrics = try ledger.evaluate(&registry, "genome-veto-0001");
    try t.expectEqual(hr.QuorumState.quarantined, metrics.state);
    try t.expectEqual(@as(u32, 1), metrics.veto_count);
}

test "poison strikes halve trust, auto-ban on strike two, and banned votes have zero weight" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    const poison_key = "poisonpeer0001";
    const peer = try registry.registerPeer(poison_key);
    try t.expectEqual(@as(u16, 2000), peer.trust_bps);
    try registry.recordExactnessFailure(poison_key);
    try t.expectEqual(@as(u16, 1000), peer.trust_bps);
    try t.expectEqual(@as(u16, 1), peer.poison_strikes);
    try t.expectEqual(false, peer.banned);
    try registry.recordExactnessFailure(poison_key);
    try t.expectEqual(@as(u16, 500), peer.trust_bps);
    try t.expectEqual(@as(u16, 2), peer.poison_strikes);
    try t.expectEqual(true, peer.banned);
    try t.expectEqual(@as(u16, 0), peer.votingWeight());
    try t.expectError(error.PeerBanned, ledger.castVote(&registry, "genome-ban-0001", poison_key, .verified_exact, 5_000_000));

    const voter_key = "bannedvoter01";
    _ = try registry.registerPeer(voter_key);
    try ledger.castVote(&registry, "genome-ban-0002", voter_key, .verified_exact, 5_001_000);
    try t.expectEqual(@as(u64, 2000), (try ledger.evaluate(&registry, "genome-ban-0002")).exact_weight_bps);
    try registry.recordExactnessFailure(voter_key);
    try registry.recordExactnessFailure(voter_key);
    const metrics = try ledger.evaluate(&registry, "genome-ban-0002");
    try t.expectEqual(@as(u32, 0), metrics.distinct_peers);
    try t.expectEqual(@as(u64, 0), metrics.exact_weight_bps);
    try t.expectEqual(hr.QuorumState.pending, metrics.state);
    try t.expectError(error.PeerBanned, ledger.castVote(&registry, "genome-ban-0002", voter_key, .verified_exact, 5_002_000));
}

test "vote rate limiting enforces cooldown, sliding window, and clock rollback safety" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    const key = "ratepeer0001";
    _ = try registry.registerPeer(key);
    try ledger.castVote(&registry, "genome-rate-0000", key, .verified_exact, 6_000_000);
    try t.expectError(error.RateLimited, ledger.castVote(&registry, "genome-rate-0001", key, .verified_exact, 6_000_500));
    try t.expectError(error.RateLimited, ledger.castVote(&registry, "genome-rate-0001", key, .verified_exact, 5_000_000));
    try t.expectError(error.RateLimited, ledger.castVote(&registry, "genome-rate-0001", key, .verified_exact, -10_000_000_000_000_000_000));

    var genome_buffer: [32]u8 = undefined;
    for (1..8) |index| {
        const genome_id = try std.fmt.bufPrint(&genome_buffer, "genome-rate-{d:0>4}", .{index});
        try ledger.castVote(&registry, genome_id, key, .verified_exact, 6_000_000 + @as(i128, index) * 1000);
    }
    try t.expectError(error.RateLimited, ledger.castVote(&registry, "genome-rate-0008", key, .verified_exact, 6_008_000));
    try ledger.castVote(&registry, "genome-rate-0008", key, .verified_exact, 6_060_000);
    try t.expect((ledger.findGenomeConst("genome-rate-0008") != null));
}

test "capacity bounds stop excess peers, genomes, and per-genome votes" {
    var registry: hr.TrustRegistry = .{};
    var key_buffer: [32]u8 = undefined;
    for (0..hr.max_peers) |index| {
        const key = try std.fmt.bufPrint(&key_buffer, "peer{d:0>8}", .{index});
        _ = try registry.registerPeer(key);
    }
    try t.expectError(error.RegistryFull, registry.registerPeer("overflowpeer1"));
    try t.expectEqual(hr.max_peers, registry.count);

    var ledger: hr.QuorumLedger = .{};
    var genome_buffer: [32]u8 = undefined;
    for (0..hr.max_genomes) |index| {
        const genome_id = try std.fmt.bufPrint(&genome_buffer, "genome-{d:0>4}", .{index});
        _ = try ledger.ensureGenome(genome_id);
    }
    try t.expectError(error.GenomeCapacityExceeded, ledger.ensureGenome("genome-overflow-1"));
    try t.expectEqual(hr.max_genomes, ledger.count);

    var vote_ledger: hr.QuorumLedger = .{};
    var vote_registry: hr.TrustRegistry = .{};
    var vote_buffers: [65][32]u8 = undefined;
    for (0..65) |index| {
        const key = try std.fmt.bufPrint(&vote_buffers[index], "voter{d:0>8}", .{index});
        _ = try vote_registry.registerPeer(key);
        const when = 7_000_000 + @as(i128, index);
        if (index < hr.max_votes_per_genome) {
            try vote_ledger.castVote(&vote_registry, "genome-full-0001", key, .verified_exact, when);
        } else {
            try t.expectError(error.GenomeVoteCapacityExceeded, vote_ledger.castVote(&vote_registry, "genome-full-0001", key, .verified_exact, when));
        }
    }
}

test "JSON export is canonical, escaped, redacted, and allocation failure safe" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    const secret_key = "secretkey00001";
    _ = try registry.registerPeer(secret_key);
    const genome_id = "genome\"\\\x01<script>";
    try ledger.castVote(&registry, genome_id, secret_key, .verified_exact, 8_000_000);

    const json = try ledger.formatGenomeQuorumJson(&registry, t.allocator, genome_id);
    defer t.allocator.free(json);
    try t.expect(std.mem.indexOf(u8, json, "\"genome_id\":\"genome\\\"\\\\\\u0001<script>\"") != null);
    try t.expect(std.mem.indexOfScalar(u8, json, 0x01) == null);
    try t.expect(std.mem.indexOf(u8, json, secret_key) == null);
    try t.expect(std.mem.indexOf(u8, json, "\"state\":\"pending\"") != null);
    try t.expect(std.mem.indexOf(u8, json, "\"distinct_peers\":1") != null);
    try t.expect(std.mem.indexOf(u8, json, "\"exact_weight_bps\":2000") != null);
    try t.expect(std.mem.indexOf(u8, json, "\"down_weight_bps\":0") != null);
    try t.expect(std.mem.indexOf(u8, json, "\"veto_count\":0") != null);
    const fields = [_][]const u8{ "genome_id", "state", "distinct_peers", "exact_weight_bps", "down_weight_bps", "veto_count" };
    var previous: usize = 0;
    for (fields) |field| {
        const needle = try std.fmt.allocPrint(t.allocator, "\"{s}\":", .{field});
        defer t.allocator.free(needle);
        const position = std.mem.indexOfPos(u8, json, previous, needle) orelse return error.MissingField;
        previous = position + needle.len;
    }
    try t.expectError(error.GenomeNotFound, ledger.formatGenomeQuorumJson(&registry, t.allocator, "missing-genome"));
    try t.expectError(error.InvalidKeyId, registry.registerPeer("short"));
    try t.expectError(error.InvalidKeyId, registry.registerPeer("bad key-name"));
}

fn exportForOom(allocator: std.mem.Allocator, ledger: *const hr.QuorumLedger, registry: *const hr.TrustRegistry) !void {
    const json = try ledger.formatGenomeQuorumJson(registry, allocator, "genome-oom-0001");
    allocator.free(json);
}

test "JSON export normalizes allocation failure to OutOfMemory without leaking" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    const key = "oompeer00001";
    _ = try registry.registerPeer(key);
    try ledger.castVote(&registry, "genome-oom-0001", key, .verified_exact, 9_000_000);
    try t.checkAllAllocationFailures(t.allocator, exportForOom, .{ &ledger, &registry });
}

test "case and whitespace tricks cannot split peer keys or genome ledgers" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    const p1 = try registry.registerPeer("aabbccdd11223344");
    const p2 = try registry.registerPeer("AABBCCDD11223344");
    try t.expectEqual(p1, p2);
    try t.expectEqual(@as(usize, 1), registry.count);

    try ledger.castVote(&registry, "genome-case-1", "aabbccdd11223344", .verified_exact, 10_000);
    try t.expectError(error.DuplicateVote, ledger.castVote(&registry, "genome-case-1", "AABBCCDD11223344", .verified_exact, 12_000));
    try t.expectError(error.DuplicateVote, ledger.castVote(&registry, "GENOME-CASE-1", "aabbccdd11223344", .verified_exact, 12_000));
    try t.expectError(error.InvalidGenomeId, ledger.castVote(&registry, " genome-case-1 ", "aabbccdd11223344", .verified_exact, 12_000));
    try t.expectError(error.InvalidGenomeId, ledger.castVote(&registry, "genome\t1", "aabbccdd11223344", .verified_exact, 12_000));
    try t.expectError(error.InvalidGenomeId, ledger.castVote(&registry, "genome\x00x", "aabbccdd11223344", .verified_exact, 12_000));

    try registry.recordExactnessFailure("aabbccdd11223344");
    try registry.recordExactnessFailure("AABBCCDD11223344");
    try t.expectError(error.PeerBanned, ledger.castVote(&registry, "genome-case-2", "AabbCcdd11223344", .verified_exact, 14_000));
}

test "minority cannot override heavy vetoes and post-override downgrade re-quarantines" {
    var registry: hr.TrustRegistry = .{};
    var ledger: hr.QuorumLedger = .{};
    var buf: [32]u8 = undefined;
    for (0..5) |i| {
        const key = try std.fmt.bufPrint(&buf, "up-peer-{d:0>4}", .{i});
        _ = try registry.registerPeer(key);
        try corroborate(&registry, key, 20);
        try ledger.castVote(&registry, "genome-heavy-veto", key, .verified_exact, 20_000 + @as(i128, i) * 1000);
    }
    for (0..20) |i| {
        const key = try std.fmt.bufPrint(&buf, "veto-peer-{d:0>4}", .{i});
        _ = try registry.registerPeer(key);
        try corroborate(&registry, key, 32);
        try ledger.castVote(&registry, "genome-heavy-veto", key, .exactness_mismatch, 30_000 + @as(i128, i) * 1000);
    }
    try t.expectEqual(false, try ledger.tryOverrideQuarantine(&registry, "genome-heavy-veto"));
    try t.expectEqual(hr.QuorumState.quarantined, (try ledger.evaluate(&registry, "genome-heavy-veto")).state);

    // Honest peer can escalate slower_or_neutral -> exactness_mismatch, never downvote -> upvote.
    const esc = "escalatepeer1";
    _ = try registry.registerPeer(esc);
    try ledger.castVote(&registry, "genome-esc-1", esc, .slower_or_neutral, 40_000);
    try t.expectError(error.DuplicateVote, ledger.castVote(&registry, "genome-esc-1", esc, .verified_exact, 42_000));
    try ledger.castVote(&registry, "genome-esc-1", esc, .exactness_mismatch, 42_000);
    try t.expectEqual(hr.QuorumState.quarantined, (try ledger.evaluate(&registry, "genome-esc-1")).state);

    // Banning a voter after promotion immediately drops their stale upvote and demotes the genome.
    const trio = [_][]const u8{ "postbanpeer1", "postbanpeer2", "postbanpeer3" };
    for (trio, 0..) |k, i| {
        _ = try registry.registerPeer(k);
        try corroborate(&registry, k, 8);
        try ledger.castVote(&registry, "genome-demote-1", k, .verified_exact, 50_000 + @as(i128, i) * 1000);
    }
    try t.expectEqual(hr.QuorumState.promoted, (try ledger.evaluate(&registry, "genome-demote-1")).state);
    try registry.recordExactnessFailure("postbanpeer1");
    try registry.recordExactnessFailure("postbanpeer1");
    const after_ban = try ledger.evaluate(&registry, "genome-demote-1");
    try t.expectEqual(hr.QuorumState.pending, after_ban.state);
    try t.expectEqual(@as(u32, 2), after_ban.exact_peers);

    // Extreme i64 timestamp boundaries never overflow i128 rate-limit arithmetic.
    const extremekey = "extremepeer01";
    _ = try registry.registerPeer(extremekey);
    try ledger.castVote(&registry, "genome-ts-1", extremekey, .verified_exact, std.math.minInt(i64));
    try t.expectError(error.RateLimited, ledger.castVote(&registry, "genome-ts-2", extremekey, .verified_exact, std.math.minInt(i64)));
    try ledger.castVote(&registry, "genome-ts-2", extremekey, .verified_exact, std.math.maxInt(i64));
    try t.expectError(error.RateLimited, ledger.castVote(&registry, "genome-ts-3", extremekey, .verified_exact, std.math.minInt(i64)));
}

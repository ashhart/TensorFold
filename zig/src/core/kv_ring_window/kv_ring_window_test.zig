const std = @import("std");
const t = std.testing;
const api = @import("root.zig");
const types = @import("types.zig");
const support = @import("test_support.zig");

test {
    _ = @import("allocation_test.zig");
    _ = @import("property_test.zig");
    _ = @import("boundary_test.zig");
}

test "sinks remain pinned through forty blocks and stale wrapped logical indices are rejected" {
    const cfg = support.config();
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(77);
    const input = support.contents(40);
    var expected: [40]api.Digest = undefined;
    support.chains(cfg, &input, &expected);
    for (input, 0..) |content, index| {
        const step = try manager.appendBlocks(sequence, &.{content});
        try t.expectEqual(index + 1, step.logical_blocks);
        try t.expectEqual(@max(cfg.sink_blocks, index + 1 -| cfg.window_blocks), step.window_start_block);
        try t.expectEqual(@as(u64, @intFromBool(index >= 6)), step.wrapped_evictions);
        try manager.verifyInvariants();
        for (0..index + 1) |logical| {
            if (logical >= cfg.sink_blocks and logical < step.window_start_block) {
                try t.expectError(error.EvictedWindowHole, manager.lookupPhysicalBlock(sequence, logical));
            } else {
                const block = try manager.lookupPhysicalBlock(sequence, logical);
                try t.expectEqualDeep(expected[logical], block.chain_digest);
                const physical = if (logical < 2) logical else 2 + (logical - 2) % 4;
                try t.expectEqual(physical, block.physical_slot);
            }
        }
    }
    try t.expectEqual(@as(u64, 40), manager.stats.total_appended_blocks);
    try t.expectEqual(@as(u64, 34), manager.stats.total_wrapped_evictions);
    const plan = try manager.planPrefixResume(sequence, support.request(cfg, &input));
    try t.expectEqual(api.ResumeReason.hit, plan.reason);
    try t.expectEqual(@as(u64, 320), plan.resume_tokens);
    try support.checkSpans(&manager, sequence, plan);
}

test "resume verifies sinks trailing chains and divergence in evicted history" {
    const cfg = support.config();
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(1);
    const input = support.contents(13);
    _ = try manager.appendBlocks(sequence, &input);
    const hit = try manager.planPrefixResume(sequence, support.request(cfg, &input));
    try t.expectEqual(api.ResumeReason.hit, hit.reason);
    try t.expectEqual(@as(u8, 3), hit.span_count);
    try t.expectEqual(@as(u64, 9), hit.spans[1].logical_start_block);
    try t.expectEqual(@as(usize, 1), hit.spans[1].block_count);
    try t.expectEqual(@as(usize, 3), hit.spans[2].block_count);
    try support.checkSpans(&manager, sequence, hit);
    for ([_]usize{ 3, 8, 9, 12 }) |changed| {
        var divergent_input = input;
        divergent_input[changed][1] ^= 1;
        const fallback = try manager.planPrefixResume(sequence, support.request(cfg, &divergent_input));
        try t.expectEqual(api.ResumeReason.evicted_gap_hit, fallback.reason);
        try t.expectEqual(@as(u64, 16), fallback.resume_tokens);
        try t.expectEqual(@as(u8, 1), fallback.span_count);
        try support.checkSpans(&manager, sequence, fallback);
    }
    for (0..2) |changed| {
        var divergent = input;
        divergent[changed][0] ^= 1;
        const fallback = try manager.planPrefixResume(sequence, support.request(cfg, &divergent));
        try t.expectEqual(api.ResumeReason.sink_mismatch, fallback.reason);
        try t.expectEqual(@as(u64, 0), fallback.resume_tokens);
        try t.expectEqual(@as(u8, 0), fallback.span_count);
    }
    var req = support.request(cfg, &input);
    req.weight_revision[0] ^= 1;
    try t.expectEqual(api.ResumeReason.weight_revision_mismatch, (try manager.planPrefixResume(sequence, req)).reason);
    req = support.request(cfg, &input);
    req.kv_format_id += 1;
    const format = try manager.planPrefixResume(sequence, req);
    try t.expectEqual(api.ResumeReason.kv_format_mismatch, format.reason);
    try t.expectEqual(@as(u64, 0), format.resume_tokens);
    try t.expectEqual(@as(u64, 4), manager.stats.total_evicted_gap_fallbacks);
    try t.expectEqual(@as(u64, 1), manager.stats.total_resume_hits);
}

test "prefixes needing evicted context fall back and explicit hole access returns the exact error" {
    const cfg = support.config();
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(1);
    const input = support.contents(14);
    _ = try manager.appendBlocks(sequence, &input);
    for (3..14) |candidate| {
        const result = try manager.planPrefixResume(sequence, support.request(cfg, input[0..candidate]));
        try t.expectEqual(api.ResumeReason.evicted_gap_hit, result.reason);
        try t.expectEqual(@as(u64, 16), result.resume_tokens);
        try support.checkSpans(&manager, sequence, result);
    }
    var req = support.request(cfg, &input);
    for ([_]u64{ 0, 16, 24, 72 }) |from| {
        req.attend_from_token = from;
        const snapshot = support.Snapshot.take(&manager);
        try t.expectError(error.EvictedWindowHole, manager.planPrefixResume(sequence, req));
        try snapshot.expectUnchanged(&manager);
    }
    req.attend_from_token = 112;
    const result = try manager.planPrefixResume(sequence, req);
    try t.expectEqual(@as(u64, 10), result.spans[1].logical_start_block);
    try support.checkSpans(&manager, sequence, result);
    for (17..80) |token| {
        const snapshot = support.Snapshot.take(&manager);
        try t.expectError(error.EvictedWindowHole, manager.rollbackToToken(sequence, token));
        try snapshot.expectUnchanged(&manager);
    }
}

test "planner refuses malformed requests and unwrapped divergence grants only the matching prefix" {
    const cfg = support.config();
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(11);
    const input = support.contents(6);
    _ = try manager.appendBlocks(sequence, &input);
    for (0..7) |count| {
        const plan = try manager.planPrefixResume(sequence, support.request(cfg, input[0..count]));
        try t.expectEqual(count * 8, plan.resume_tokens);
        try t.expectEqual(if (count == 0) api.ResumeReason.empty_prefix else .hit, plan.reason);
        try support.checkSpans(&manager, sequence, plan);
    }
    var divergent = input;
    divergent[4][0] ^= 1;
    const fallback = try manager.planPrefixResume(sequence, support.request(cfg, &divergent));
    try t.expectEqual(api.ResumeReason.digest_mismatch, fallback.reason);
    try t.expectEqual(@as(u64, 32), fallback.resume_tokens);
    try support.checkSpans(&manager, sequence, fallback);
    var req = support.request(cfg, &input);
    req.candidate_tokens -= 1;
    const snapshot = support.Snapshot.take(&manager);
    try t.expectError(error.UnalignedToken, manager.planPrefixResume(sequence, req));
    req.candidate_tokens = 56;
    try t.expectError(error.OutOfRange, manager.planPrefixResume(sequence, req));
    req.candidate_tokens = 40;
    try t.expectError(error.InvalidDigestCount, manager.planPrefixResume(sequence, req));
    req = support.request(cfg, &input);
    req.attend_from_token = 1;
    try t.expectError(error.UnalignedToken, manager.planPrefixResume(sequence, req));
    req.attend_from_token = 56;
    try t.expectError(error.OutOfRange, manager.planPrefixResume(sequence, req));
    try snapshot.expectUnchanged(&manager);
}

test "rollback clears reclaimed metadata preserves sinks and permits exact reappend after multiple wraps" {
    const cfg = support.config();
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(55);
    const input = support.contents(32);
    var expected: [32]api.Digest = undefined;
    support.chains(cfg, &input, &expected);
    _ = try manager.appendBlocks(sequence, &input);
    const sinks = manager.slots[0..2].*;
    const rollback = try manager.rollbackToToken(sequence, 30 * 8);
    try t.expectEqual(@as(u64, 2), rollback.reclaimed_blocks);
    try t.expectEqual(@as(u64, 28), rollback.window_start_block);
    try t.expectEqual(@as(u64, 30), rollback.logical_blocks);
    try manager.verifyInvariants();
    for (30..32) |logical| {
        try t.expectEqualDeep(types.Slot{}, manager.slots[manager.physical(0, logical)]);
        try t.expectError(error.OutOfRange, manager.lookupPhysicalBlock(sequence, logical));
    }
    _ = try manager.appendBlocks(sequence, input[30..]);
    try t.expectEqualDeep(expected[31], (try manager.lookupPhysicalBlock(sequence, 31)).chain_digest);
    _ = try manager.rollbackToToken(sequence, 28 * 8);
    try manager.verifyInvariants();
    _ = try manager.rollbackToToken(sequence, 28 * 8);
    _ = try manager.appendBlocks(sequence, input[28..]);
    try manager.verifyInvariants();
    const boundary = try manager.rollbackToToken(sequence, 16);
    try t.expectEqual(@as(u64, 4), boundary.reclaimed_blocks);
    try t.expectEqual(@as(u64, 2), boundary.window_start_block);
    try t.expectEqualDeep(sinks, manager.slots[0..2].*);
    for (manager.slots[2..6]) |slot| try t.expectEqualDeep(types.Slot{}, slot);
    _ = try manager.appendBlocks(sequence, input[2..]);
    try manager.verifyInvariants();
    _ = try manager.rollbackToToken(sequence, 0);
    for (manager.slots) |slot| try t.expectEqualDeep(types.Slot{}, slot);
    try manager.verifyInvariants();
    _ = try manager.appendBlocks(sequence, &input);
    try t.expectEqualDeep(expected[31], (try manager.lookupPhysicalBlock(sequence, 31)).chain_digest);
    try manager.verifyInvariants();
}

test "token rollback invalidates partial chains and completing a partial block restores exact history" {
    const cfg = support.config();
    for ([_]u64{ 1, 7, 9, 15, 16, 72, 73, 79, 80, 81, 87, 95, 103 }) |token| {
        var manager = try api.KvRingWindow.init(t.allocator, cfg);
        defer manager.deinit();
        const sequence = try manager.createSequence(1);
        const input = support.contents(13);
        var expected: [13]api.Digest = undefined;
        support.chains(cfg, &input, &expected);
        _ = try manager.appendBlocks(sequence, &input);
        _ = try manager.rollbackToToken(sequence, token);
        const state = try manager.sequenceState(sequence);
        try t.expectEqual(token, state.total_tokens);
        try t.expectEqual(token / 8 + @intFromBool(token % 8 != 0), state.logical_blocks);
        try manager.verifyInvariants();
        if (token % 8 != 0) {
            const tail = try manager.lookupPhysicalBlock(sequence, token / 8);
            try t.expect(!tail.digest_valid);
            try t.expectEqualDeep(types.zero_digest, tail.chain_digest);
            try t.expectEqual(token % 8, tail.token_count);
        }
        _ = try manager.appendBlocks(sequence, input[@intCast(token / 8)..]);
        try manager.verifyInvariants();
        try t.expectEqualDeep(expected[12], (try manager.lookupPhysicalBlock(sequence, 12)).chain_digest);
    }
}

test "sequence capacity reclamation and generations prevent stale handles from aliasing reused storage" {
    var cfg = support.config();
    cfg.max_sequences = 1;
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const old = try manager.createSequence(4);
    const input = support.contents(9);
    _ = try manager.appendBlocks(old, &input);
    const before = support.Snapshot.take(&manager);
    try t.expectError(error.SequenceExists, manager.createSequence(4));
    try t.expectError(error.SequenceCapacity, manager.createSequence(5));
    try t.expectError(error.OutOfRange, manager.rollbackToToken(old, 73));
    try before.expectUnchanged(&manager);
    const eviction = try manager.evictSequence(old);
    try t.expectEqual(@as(u64, 6), eviction.reclaimed_blocks);
    for (manager.slots) |slot| try t.expectEqualDeep(types.Slot{}, slot);
    try t.expectEqualDeep(types.Sequence{}, manager.sequences[0]);
    try t.expectEqualDeep(before.stats, manager.stats);
    try t.expectError(error.UnknownSequence, manager.lookupPhysicalBlock(old, 0));
    const fresh = try manager.createSequence(4);
    try t.expect(fresh.generation != old.generation);
    const snapshot = support.Snapshot.take(&manager);
    try t.expectError(error.StaleGeneration, manager.appendBlocks(old, &input));
    try t.expectError(error.StaleGeneration, manager.lookupPhysicalBlock(old, 0));
    try t.expectError(error.StaleGeneration, manager.rollbackToToken(old, 0));
    try t.expectError(error.StaleGeneration, manager.evictSequence(old));
    try t.expectError(error.StaleGeneration, manager.planPrefixResume(old, support.request(cfg, &.{})));
    try snapshot.expectUnchanged(&manager);
    _ = try manager.appendBlocks(fresh, &input);
    try manager.verifyInvariants();
}

test "all checked lifetime counters and generation overflow are atomic" {
    const cfg = support.config();
    const input = support.contents(10);
    for ([_][]const u8{ "total_appended_blocks", "total_wrapped_evictions" }) |field| {
        var manager = try api.KvRingWindow.init(t.allocator, cfg);
        defer manager.deinit();
        const sequence = try manager.createSequence(1);
        _ = try manager.appendBlocks(sequence, input[0..6]);
        if (std.mem.eql(u8, field, "total_appended_blocks")) {
            manager.stats.total_appended_blocks = std.math.maxInt(u64);
        } else manager.stats.total_wrapped_evictions = std.math.maxInt(u64);
        const snapshot = support.Snapshot.take(&manager);
        try t.expectError(error.Overflow, manager.appendBlocks(sequence, input[6..]));
        try snapshot.expectUnchanged(&manager);
        try manager.verifyInvariants();
    }
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(1);
    _ = try manager.appendBlocks(sequence, &input);
    manager.stats.total_rollbacks = std.math.maxInt(u64);
    var snapshot = support.Snapshot.take(&manager);
    try t.expectError(error.Overflow, manager.rollbackToToken(sequence, 16));
    try snapshot.expectUnchanged(&manager);
    manager.stats.total_resume_hits = std.math.maxInt(u64);
    snapshot = support.Snapshot.take(&manager);
    try t.expectError(error.Overflow, manager.planPrefixResume(sequence, support.request(cfg, &input)));
    try snapshot.expectUnchanged(&manager);
    manager.stats.total_evicted_gap_fallbacks = std.math.maxInt(u64);
    snapshot = support.Snapshot.take(&manager);
    try t.expectError(error.Overflow, manager.planPrefixResume(sequence, support.request(cfg, input[0..5])));
    try snapshot.expectUnchanged(&manager);
    manager.next_generation = std.math.maxInt(u64);
    snapshot = support.Snapshot.take(&manager);
    try t.expectError(error.Overflow, manager.createSequence(2));
    try snapshot.expectUnchanged(&manager);
    _ = try manager.evictSequence(sequence);
    for (manager.slots) |slot| try t.expectEqualDeep(types.Slot{}, slot);
}

test "slot corruption is rejected before granting physical spans" {
    const cfg = support.config();
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(1);
    const input = support.contents(10);
    _ = try manager.appendBlocks(sequence, &input);
    const physical = (try manager.lookupPhysicalBlock(sequence, 9)).physical_slot;
    const original = manager.slots[physical];
    manager.slots[physical].logical_block = 5;
    try t.expectError(error.InvalidState, manager.lookupPhysicalBlock(sequence, 9));
    try t.expectError(error.InvalidState, manager.planPrefixResume(sequence, support.request(cfg, &input)));
    manager.slots[physical] = original;
    manager.slots[physical].generation += 1;
    try t.expectError(error.InvalidState, manager.lookupPhysicalBlock(sequence, 9));
    try t.expectError(error.InvalidState, manager.verifyInvariants());
    manager.slots[physical] = original;
    manager.slots[physical].chain_digest[0] ^= 1;
    try t.expectError(error.InvalidState, manager.planPrefixResume(sequence, support.request(cfg, &input)));
    manager.slots[physical] = original;
    try manager.verifyInvariants();
}

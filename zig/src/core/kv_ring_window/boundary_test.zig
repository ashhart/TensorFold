const std = @import("std");
const t = std.testing;
const api = @import("root.zig");
const types = @import("types.zig");
const support = @import("test_support.zig");

test "domain separated SHA256 chains match independent known answers and bind every identity field" {
    const cfg = support.config();
    const input = support.contents(2);
    const genesis = api.genesisDigest(cfg);
    const first = api.chainDigest(cfg, 0, genesis, input[0]);
    var expected: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&expected, "b52635b9617a9b8e3aaf2c675976105f405426da7d303bc72b6c570f870b1338");
    try t.expectEqualDeep(expected, genesis);
    _ = try std.fmt.hexToBytes(&expected, "f4c52fe22c94c433f49513154be2ad6ca8283320993de8592321d647e8db6efc");
    try t.expectEqualDeep(expected, first);
    var changed = cfg;
    changed.weight_revision[31] ^= 1;
    try t.expect(!std.mem.eql(u8, &first, &api.chainDigest(changed, 0, genesis, input[0])));
    changed = cfg;
    changed.kv_format_id += 1;
    try t.expect(!std.mem.eql(u8, &first, &api.chainDigest(changed, 0, genesis, input[0])));
    changed = cfg;
    changed.block_tokens += 1;
    try t.expect(!std.mem.eql(u8, &first, &api.chainDigest(changed, 0, genesis, input[0])));
    try t.expect(!std.mem.eql(u8, &first, &api.chainDigest(cfg, 1, genesis, input[0])));
    try t.expect(!std.mem.eql(u8, &first, &api.chainDigest(cfg, 0, types.zero_digest, input[0])));
    try t.expect(!std.mem.eql(u8, &first, &api.chainDigest(cfg, 0, genesis, input[1])));
    changed = cfg;
    changed.sink_blocks = 0;
    changed.window_blocks = 1;
    changed.max_sequences = 1;
    try t.expectEqualDeep(first, api.chainDigest(changed, 0, genesis, input[0]));
}

test "logical and token count overflow preserves every slot and counter at numeric boundaries" {
    for ([_]u32{ 1, 8 }) |width| {
        var cfg = support.config();
        cfg.sink_blocks = 0;
        cfg.window_blocks = 1;
        cfg.max_sequences = 1;
        cfg.block_tokens = width;
        var manager = try api.KvRingWindow.init(t.allocator, cfg);
        defer manager.deinit();
        const sequence = try manager.createSequence(1);
        const count: u64 = std.math.maxInt(u64) / @as(u64, width);
        const parent: api.Digest = @splat(23);
        const content: api.Digest = @splat(42);
        const chain = api.chainDigest(cfg, count - 1, parent, content);
        manager.sequences[0].logical_blocks = count;
        manager.sequences[0].total_tokens = count * width;
        manager.sequences[0].window_start_block = count - 1;
        manager.sequences[0].chain_tip = chain;
        manager.slots[0] = .{
            .occupied = true,
            .logical_block = count - 1,
            .generation = sequence.generation,
            .token_count = width,
            .digest_valid = true,
            .previous_digest = parent,
            .content_digest = content,
            .chain_digest = chain,
        };
        try manager.verifyInvariants();
        const snapshot = support.Snapshot.take(&manager);
        try t.expectError(error.Overflow, manager.appendBlocks(sequence, &.{content}));
        try snapshot.expectUnchanged(&manager);
        _ = try manager.rollbackToToken(sequence, (count - 1) * width);
        _ = try manager.appendBlocks(sequence, &.{content});
        try manager.verifyInvariants();
    }
}

test "partial rollback and append completion count no spurious eviction or prefix hit" {
    const cfg = support.config();
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(1);
    const input = support.contents(13);
    _ = try manager.appendBlocks(sequence, &input);
    _ = try manager.rollbackToToken(sequence, 103);
    const state = try manager.sequenceState(sequence);
    const empty = try manager.appendBlocks(sequence, &.{});
    try t.expectEqualDeep(state, try manager.sequenceState(sequence));
    try t.expectEqual(@as(u64, 0), empty.appended_blocks);
    const fallback = try manager.planPrefixResume(sequence, support.request(cfg, input[0..12]));
    try t.expectEqual(api.ResumeReason.evicted_gap_hit, fallback.reason);
    const before = manager.stats.total_wrapped_evictions;
    const completed = try manager.appendBlocks(sequence, input[12..]);
    try t.expectEqual(@as(u64, 0), completed.wrapped_evictions);
    try t.expectEqual(before, manager.stats.total_wrapped_evictions);
    const hit = try manager.planPrefixResume(sequence, support.request(cfg, &input));
    try t.expectEqual(api.ResumeReason.hit, hit.reason);
    try manager.verifyInvariants();
}

test "invariant checker rejects missing resident blocks dirty free metadata and corrupt chain links" {
    const cfg = support.config();
    var manager = try api.KvRingWindow.init(t.allocator, cfg);
    defer manager.deinit();
    const sequence = try manager.createSequence(1);
    const input = support.contents(4);
    _ = try manager.appendBlocks(sequence, &input);
    const original = manager.slots[2];
    manager.slots[2] = .{};
    try t.expectError(error.InvalidState, manager.verifyInvariants());
    manager.slots[2] = original;
    manager.slots[4].generation = 99;
    try t.expectError(error.InvalidState, manager.verifyInvariants());
    manager.slots[4] = .{};
    manager.slots[2].previous_digest[0] ^= 1;
    try t.expectError(error.InvalidState, manager.verifyInvariants());
    manager.slots[2] = original;
    manager.sequences[0].chain_tip[0] ^= 1;
    try t.expectError(error.InvalidState, manager.verifyInvariants());
}

const std = @import("std");
const t = std.testing;
const api = @import("root.zig");
const support = @import("test_support.zig");

fn next(state: *u64) u64 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return state.* >> 16;
}

test "deterministic random traces match an independent logical residency model" {
    for (0..16) |seed| {
        var cfg = support.config();
        cfg.sink_blocks = seed % 4;
        cfg.window_blocks = 1 + seed % 5;
        cfg.block_tokens = @intCast(1 + seed % 7);
        var manager = try api.KvRingWindow.init(t.allocator, cfg);
        defer manager.deinit();
        var sequence = try manager.createSequence(90);
        var history: [256]api.Digest = @splat(@splat(0));
        var present: [256]bool = @splat(false);
        var expected: [256]api.Digest = undefined;
        var tokens: u64 = 0;
        var start: u64 = cfg.sink_blocks;
        var random: u64 = seed + 1;
        var stats: api.Stats = .{};
        for (0..256) |operation| {
            const action = next(&random) % 12;
            const old_blocks = tokens / cfg.block_tokens + @intFromBool(tokens % cfg.block_tokens != 0);
            if (action < 6 and old_blocks < 248) {
                const count: usize = 1 + @as(usize, @intCast(next(&random) % 3));
                var input = support.contents(3);
                for (&input) |*content| std.mem.writeInt(u64, content[8..16], operation + seed * 256, .little);
                var logical = tokens / cfg.block_tokens;
                for (input[0..count]) |content| {
                    if (logical >= cfg.sink_blocks + cfg.window_blocks) {
                        const evicted = logical - cfg.window_blocks;
                        if (present[@intCast(evicted)]) stats.total_wrapped_evictions += 1;
                        present[@intCast(evicted)] = false;
                        start = @max(start, evicted + 1);
                    }
                    history[@intCast(logical)] = content;
                    present[@intCast(logical)] = true;
                    logical += 1;
                }
                tokens = logical * cfg.block_tokens;
                stats.total_appended_blocks += count;
                _ = try manager.appendBlocks(sequence, input[0..count]);
            } else if (action < 9) {
                const target = next(&random) % (tokens + 1);
                if (target > cfg.sink_blocks * cfg.block_tokens and target / cfg.block_tokens < start) {
                    const snapshot = support.Snapshot.take(&manager);
                    try t.expectError(error.EvictedWindowHole, manager.rollbackToToken(sequence, target));
                    try snapshot.expectUnchanged(&manager);
                } else {
                    _ = try manager.rollbackToToken(sequence, target);
                    tokens = target;
                    const blocks = tokens / cfg.block_tokens + @intFromBool(tokens % cfg.block_tokens != 0);
                    for (present[@intCast(blocks)..]) |*resident| resident.* = false;
                    if (tokens <= cfg.sink_blocks * cfg.block_tokens) start = cfg.sink_blocks;
                    stats.total_rollbacks += 1;
                }
            } else if (action < 11) {
                const full_blocks: usize = @intCast(tokens / cfg.block_tokens);
                support.chains(cfg, history[0..full_blocks], expected[0..full_blocks]);
                const candidate: usize = @intCast(next(&random) % (full_blocks + 1));
                const result = try manager.planPrefixResume(sequence, support.request(cfg, history[0..candidate]));
                const gap = candidate > cfg.sink_blocks and @max(cfg.sink_blocks, candidate -| cfg.window_blocks) < start;
                const safe = if (gap) cfg.sink_blocks else candidate;
                try t.expectEqual(safe * cfg.block_tokens, result.resume_tokens);
                const reason: api.ResumeReason = if (gap) .evicted_gap_hit else if (candidate == 0) .empty_prefix else .hit;
                try t.expectEqual(reason, result.reason);
                if (gap) stats.total_evicted_gap_fallbacks += 1 else if (candidate != 0) stats.total_resume_hits += 1;
                try support.checkSpans(&manager, sequence, result);
            } else {
                _ = try manager.evictSequence(sequence);
                sequence = try manager.createSequence(90);
                @memset(&present, false);
                tokens = 0;
                start = cfg.sink_blocks;
            }
            const blocks: usize = @intCast(tokens / cfg.block_tokens + @intFromBool(tokens % cfg.block_tokens != 0));
            support.chains(cfg, history[0..blocks], expected[0..blocks]);
            const state = try manager.sequenceState(sequence);
            try t.expectEqual(tokens, state.total_tokens);
            try t.expectEqual(blocks, state.logical_blocks);
            try t.expectEqual(start, state.window_start_block);
            try t.expectEqualDeep(stats, manager.stats);
            for (0..blocks) |logical| {
                if (!present[logical]) {
                    try t.expectError(error.EvictedWindowHole, manager.lookupPhysicalBlock(sequence, logical));
                    continue;
                }
                const block = try manager.lookupPhysicalBlock(sequence, logical);
                if (tokens % cfg.block_tokens != 0 and logical == blocks - 1) {
                    try t.expect(!block.digest_valid);
                    try t.expectEqual(tokens % cfg.block_tokens, block.token_count);
                } else try t.expectEqualDeep(expected[logical], block.chain_digest);
            }
            try manager.verifyInvariants();
        }
    }
}

test "exhaustive small geometries grant exactly sinks and the resident trailing window" {
    for (0..4) |sinks| {
        for (1..6) |window| {
            var cfg = support.config();
            cfg.sink_blocks = sinks;
            cfg.window_blocks = window;
            cfg.block_tokens = 1;
            var manager = try api.KvRingWindow.init(t.allocator, cfg);
            defer manager.deinit();
            const sequence = try manager.createSequence(0);
            const input = support.contents(24);
            for (0..25) |count| {
                if (count > 0) _ = try manager.appendBlocks(sequence, input[count - 1 .. count]);
                for (0..count + 1) |candidate| {
                    const result = try manager.planPrefixResume(sequence, support.request(cfg, input[0..candidate]));
                    const gap = count > sinks + window and candidate > sinks and candidate < count;
                    try t.expectEqual(if (gap) sinks else candidate, result.resume_tokens);
                    var covered: [24]bool = @splat(false);
                    for (result.spans[0..result.span_count]) |span| {
                        for (0..span.block_count) |offset| {
                            const logical = span.logical_start_block + offset;
                            try t.expect(!covered[@intCast(logical)]);
                            covered[@intCast(logical)] = true;
                        }
                    }
                    for (0..count) |logical| {
                        const reused = logical < result.resume_tokens and
                            (logical < sinks or logical >= @max(sinks, result.resume_tokens -| window));
                        try t.expectEqual(reused, covered[logical]);
                    }
                    try support.checkSpans(&manager, sequence, result);
                }
                try manager.verifyInvariants();
            }
        }
    }
}

test "all sequence insertion permutations and append schedules give identical logical decisions" {
    const cfg = support.config();
    const permutations = [_][3]usize{ .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 }, .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 } };
    const ids = [_]u64{ 0, 42, std.math.maxInt(u64) };
    const input = support.contents(19);
    var expected: [19]api.Digest = undefined;
    support.chains(cfg, &input, &expected);
    for (permutations) |permutation| {
        var manager = try api.KvRingWindow.init(t.allocator, cfg);
        defer manager.deinit();
        var handles: [3]api.SequenceHandle = undefined;
        for (permutation) |index| handles[index] = try manager.createSequence(ids[index]);
        for (0..19) |logical| {
            for (permutation) |index| _ = try manager.appendBlocks(handles[index], input[logical .. logical + 1]);
        }
        _ = try manager.rollbackToToken(handles[1], 17 * 8);
        _ = try manager.appendBlocks(handles[1], input[17..]);
        for (handles) |handle| {
            for (0..20) |candidate| {
                const plan = try manager.planPrefixResume(handle, support.request(cfg, input[0..candidate]));
                const gap = candidate > 2 and candidate < 19;
                try t.expectEqual(if (gap) @as(u64, 16) else candidate * 8, plan.resume_tokens);
                const reason: api.ResumeReason = if (gap) .evicted_gap_hit else if (candidate == 0) .empty_prefix else .hit;
                try t.expectEqual(reason, plan.reason);
                try support.checkSpans(&manager, handle, plan);
            }
            for ([_]u64{ 0, 1, 15, 16, 17, 18 }) |logical| {
                const block = try manager.lookupPhysicalBlock(handle, logical);
                try t.expectEqualDeep(api.LogicalBlock{
                    .logical_block = logical,
                    .token_count = cfg.block_tokens,
                    .digest_valid = true,
                    .chain_digest = expected[@intCast(logical)],
                }, block.logicalBlock());
            }
        }
        try manager.verifyInvariants();
    }
}

const std = @import("std");
const api = @import("root.zig");
const types = @import("types.zig");

pub fn config() api.Config {
    return .{
        .sink_blocks = 2,
        .window_blocks = 4,
        .block_tokens = 8,
        .max_sequences = 3,
        .weight_revision = @splat(17),
        .kv_format_id = 9,
    };
}

pub fn contents(comptime count: usize) [count]api.Digest {
    var result: [count]api.Digest = undefined;
    for (&result, 0..) |*value, index| {
        value.* = @splat(0);
        std.mem.writeInt(u64, value[0..8], index + 1, .little);
    }
    return result;
}

pub fn chains(cfg: api.Config, input: []const api.Digest, output: []api.Digest) void {
    std.debug.assert(input.len == output.len);
    var previous = api.genesisDigest(cfg);
    for (input, output, 0..) |content, *chain, index| {
        chain.* = api.chainDigest(cfg, index, previous, content);
        previous = chain.*;
    }
}

pub fn request(cfg: api.Config, digests: []const api.Digest) api.PrefixRequest {
    return .{
        .candidate_tokens = digests.len * @as(u64, cfg.block_tokens),
        .block_digests = digests,
        .weight_revision = cfg.weight_revision,
        .kv_format_id = cfg.kv_format_id,
    };
}

pub const Snapshot = struct {
    sequences: [4]types.Sequence = undefined,
    slots: [64]types.Slot = undefined,
    stats: api.Stats,
    generation: u64,

    pub fn take(manager: *const api.KvRingWindow) Snapshot {
        var result: Snapshot = .{ .stats = manager.stats, .generation = manager.next_generation };
        @memcpy(result.sequences[0..manager.sequences.len], manager.sequences);
        @memcpy(result.slots[0..manager.slots.len], manager.slots);
        return result;
    }

    pub fn expectUnchanged(self: Snapshot, manager: *const api.KvRingWindow) !void {
        try std.testing.expectEqualDeep(self.stats, manager.stats);
        try std.testing.expectEqual(self.generation, manager.next_generation);
        for (manager.sequences, self.sequences[0..manager.sequences.len]) |actual, expected|
            try std.testing.expectEqualDeep(expected, actual);
        for (manager.slots, self.slots[0..manager.slots.len]) |actual, expected|
            try std.testing.expectEqualDeep(expected, actual);
    }
};

pub fn checkSpans(manager: *const api.KvRingWindow, handle: api.SequenceHandle, plan: api.ResumeDecision) !void {
    var previous_end: u64 = 0;
    for (plan.spans[0..plan.span_count]) |span| {
        try std.testing.expect(span.block_count > 0);
        try std.testing.expect(span.logical_start_block >= previous_end);
        for (0..span.block_count) |offset| {
            const block = try manager.lookupPhysicalBlock(handle, span.logical_start_block + offset);
            try std.testing.expectEqual(span.physical_start_slot + offset, block.physical_slot);
            try std.testing.expectEqual(span.generation, block.generation);
            try std.testing.expect(block.digest_valid);
        }
        previous_end = span.logical_start_block + span.block_count;
    }
}

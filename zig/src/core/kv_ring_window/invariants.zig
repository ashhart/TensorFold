const std = @import("std");
const t = @import("types.zig");
const digest = @import("digest.zig");

pub fn verify(manager: anytype) t.Error!void {
    const config = manager.config;
    if (config.block_tokens == 0 or config.window_blocks == 0 or config.max_sequences == 0)
        return error.InvalidState;
    const stride = std.math.add(usize, config.sink_blocks, config.window_blocks) catch return error.InvalidState;
    const count = std.math.mul(usize, stride, config.max_sequences) catch return error.InvalidState;
    if (manager.slots_per_sequence != stride or manager.slots.len != count or
        manager.sequences.len != config.max_sequences or manager.next_generation == 0) return error.InvalidState;
    for (manager.sequences, 0..) |sequence, index| {
        if (sequence.active) {
            if (sequence.generation == 0 or sequence.generation >= manager.next_generation) return error.InvalidState;
            for (manager.sequences[0..index]) |other| {
                if (other.active and (other.id == sequence.id or other.generation == sequence.generation))
                    return error.InvalidState;
            }
        } else if (!std.meta.eql(sequence, t.Sequence{})) return error.InvalidState;
        try verifySequence(manager, index);
    }
}

pub fn verifySequence(manager: anytype, index: usize) t.Error!void {
    const config = manager.config;
    const sequence = manager.sequences[index];
    const width = config.block_tokens;
    const partial = sequence.total_tokens % width;
    const blocks = sequence.total_tokens / width + @intFromBool(partial != 0);
    if (sequence.active and (sequence.logical_blocks != blocks or
        sequence.window_start_block < config.sink_blocks or
        sequence.window_start_block > @max(config.sink_blocks, blocks) or
        blocks -| sequence.window_start_block > config.window_blocks)) return error.InvalidState;
    var occupied: u64 = 0;
    const first = index * manager.slots_per_sequence;
    for (manager.slots[first..][0..manager.slots_per_sequence], 0..) |slot, local| {
        if (!slot.occupied) {
            if (!std.meta.eql(slot, t.Slot{})) return error.InvalidState;
            continue;
        }
        occupied += 1;
        if (!sequence.active or slot.generation != sequence.generation or slot.logical_block >= blocks or
            manager.physical(index, slot.logical_block) != first + local) return error.InvalidState;
        if (slot.logical_block >= config.sink_blocks and slot.logical_block < sequence.window_start_block)
            return error.InvalidState;
        const is_partial = partial != 0 and slot.logical_block == blocks - 1;
        if (slot.token_count != (if (is_partial) partial else width) or slot.digest_valid == is_partial)
            return error.InvalidState;
        if (is_partial) {
            if (!std.mem.eql(u8, &slot.content_digest, &t.zero_digest) or
                !std.mem.eql(u8, &slot.chain_digest, &t.zero_digest)) return error.InvalidState;
        } else {
            const expected = digest.chainDigest(config, slot.logical_block, slot.previous_digest, slot.content_digest);
            if (!std.mem.eql(u8, &expected, &slot.chain_digest)) return error.InvalidState;
        }
        var previous: ?t.Digest = null;
        if (slot.logical_block == 0) {
            previous = digest.genesisDigest(config);
        } else if (slot.logical_block <= config.sink_blocks or slot.logical_block > sequence.window_start_block) {
            previous = (try manager.resident(index, slot.logical_block - 1)).chain_digest;
        }
        if (previous) |expected| {
            if (!std.mem.eql(u8, &expected, &slot.previous_digest)) return error.InvalidState;
        }
    }
    if (!sequence.active) {
        if (occupied != 0) return error.InvalidState;
        return;
    }
    const expected_count = @min(blocks, config.sink_blocks) + (blocks -| sequence.window_start_block);
    if (occupied != expected_count) return error.InvalidState;
    var tip: ?t.Digest = null;
    if (blocks == 0) {
        tip = digest.genesisDigest(config);
    } else if (blocks <= config.sink_blocks or blocks > sequence.window_start_block) {
        const last = try manager.resident(index, blocks - 1);
        tip = if (partial != 0) last.previous_digest else last.chain_digest;
    }
    if (tip) |expected| {
        if (!std.mem.eql(u8, &expected, &sequence.chain_tip)) return error.InvalidState;
    }
}

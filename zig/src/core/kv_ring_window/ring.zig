const std = @import("std");
const t = @import("types.zig");
const digest = @import("digest.zig");

pub const KvRingWindow = struct {
    allocator: std.mem.Allocator,
    config: t.Config,
    slots_per_sequence: usize,
    sequences: []t.Sequence,
    slots: []t.Slot,
    stats: t.Stats = .{},
    next_generation: u64 = 1,

    pub fn init(allocator: std.mem.Allocator, config: t.Config) t.Error!KvRingWindow {
        if (config.window_blocks == 0 or config.block_tokens == 0 or config.max_sequences == 0)
            return error.InvalidConfig;
        const stride = try std.math.add(usize, config.sink_blocks, config.window_blocks);
        const count = try std.math.mul(usize, stride, config.max_sequences);
        _ = try std.math.mul(u64, stride, config.block_tokens);
        const slot_bytes = try std.math.mul(usize, count, @sizeOf(t.Slot));
        const sequence_bytes = try std.math.mul(usize, config.max_sequences, @sizeOf(t.Sequence));
        _ = try std.math.add(usize, slot_bytes, sequence_bytes);
        const sequences = try allocator.alloc(t.Sequence, config.max_sequences);
        errdefer allocator.free(sequences);
        const slots = try allocator.alloc(t.Slot, count);
        errdefer allocator.free(slots);
        @memset(sequences, .{});
        @memset(slots, .{});
        return .{
            .allocator = allocator,
            .config = config,
            .slots_per_sequence = stride,
            .sequences = sequences,
            .slots = slots,
        };
    }

    pub fn deinit(self: *KvRingWindow) void {
        self.allocator.free(self.slots);
        self.allocator.free(self.sequences);
        self.* = undefined;
    }

    pub fn createSequence(self: *KvRingWindow, id: u64) t.Error!t.SequenceHandle {
        var free: ?usize = null;
        for (self.sequences, 0..) |sequence, index| {
            if (sequence.active and sequence.id == id) return error.SequenceExists;
            if (!sequence.active and free == null) free = index;
        }
        const index = free orelse return error.SequenceCapacity;
        const next = try std.math.add(u64, self.next_generation, 1);
        const handle: t.SequenceHandle = .{ .id = id, .generation = self.next_generation };
        self.sequences[index] = .{
            .active = true,
            .id = id,
            .generation = handle.generation,
            .window_start_block = self.config.sink_blocks,
            .chain_tip = digest.genesisDigest(self.config),
        };
        self.next_generation = next;
        return handle;
    }

    pub fn sequenceState(self: *const KvRingWindow, handle: t.SequenceHandle) t.Error!t.Sequence {
        return self.sequences[try self.find(handle)];
    }

    // A first digest completes an existing partial block; all supplied content digests describe whole blocks.
    pub fn appendBlocks(self: *KvRingWindow, handle: t.SequenceHandle, contents: []const t.Digest) t.Error!t.StepReceipt {
        const index = try self.find(handle);
        const before = self.sequences[index];
        if (contents.len == 0) return receipt(before);
        const partial = before.total_tokens % self.config.block_tokens != 0;
        const new_blocks = try std.math.add(u64, before.logical_blocks, contents.len - @intFromBool(partial));
        const new_tokens = try std.math.mul(u64, new_blocks, self.config.block_tokens);
        const old_ring_count = before.logical_blocks -| before.window_start_block;
        const new_ring_blocks = new_blocks -| @max(before.logical_blocks, self.config.sink_blocks);
        const wraps = new_ring_blocks -| (self.config.window_blocks - old_ring_count);
        var stats = self.stats;
        stats.total_appended_blocks = try std.math.add(u64, stats.total_appended_blocks, contents.len);
        stats.total_wrapped_evictions = try std.math.add(u64, stats.total_wrapped_evictions, wraps);
        var previous = before.chain_tip;
        const first = before.logical_blocks - @intFromBool(partial);
        for (contents, 0..) |content, offset| {
            const logical = first + offset;
            const chain = digest.chainDigest(self.config, logical, previous, content);
            self.slots[self.physical(index, logical)] = .{
                .occupied = true,
                .logical_block = logical,
                .generation = handle.generation,
                .token_count = self.config.block_tokens,
                .digest_valid = true,
                .previous_digest = previous,
                .content_digest = content,
                .chain_digest = chain,
            };
            previous = chain;
        }
        var after = before;
        after.logical_blocks = new_blocks;
        after.total_tokens = new_tokens;
        after.window_start_block = @max(before.window_start_block, new_blocks -| self.config.window_blocks);
        after.chain_tip = previous;
        self.sequences[index] = after;
        self.stats = stats;
        var result = receipt(after);
        result.appended_blocks = contents.len;
        result.wrapped_evictions = wraps;
        return result;
    }

    pub fn lookupPhysicalBlock(self: *const KvRingWindow, handle: t.SequenceHandle, logical: u64) t.Error!t.PhysicalBlock {
        const index = try self.find(handle);
        const slot = try self.resident(index, logical);
        return .{
            .logical_block = logical,
            .physical_slot = self.physical(index, logical),
            .generation = slot.generation,
            .token_count = slot.token_count,
            .digest_valid = slot.digest_valid,
            .chain_digest = slot.chain_digest,
        };
    }

    pub fn planPrefixResume(self: *KvRingWindow, handle: t.SequenceHandle, request: t.PrefixRequest) t.Error!t.ResumeDecision {
        const index = try self.find(handle);
        const sequence = self.sequences[index];
        const width = self.config.block_tokens;
        if (request.candidate_tokens % width != 0) return error.UnalignedToken;
        if (request.candidate_tokens > sequence.total_tokens) return error.OutOfRange;
        const blocks = request.candidate_tokens / width;
        if (request.block_digests.len != blocks) return error.InvalidDigestCount;
        var from = @max(self.config.sink_blocks, blocks -| self.config.window_blocks);
        if (request.attend_from_token) |token| {
            if (token % width != 0) return error.UnalignedToken;
            if (token > request.candidate_tokens) return error.OutOfRange;
            const requested_from = @max(self.config.sink_blocks, token / width);
            if (requested_from < @min(blocks, sequence.window_start_block)) return error.EvictedWindowHole;
            from = @min(from, requested_from);
        }
        if (!std.mem.eql(u8, &request.weight_revision, &self.config.weight_revision))
            return .{ .reason = .weight_revision_mismatch };
        if (request.kv_format_id != self.config.kv_format_id) return .{ .reason = .kv_format_mismatch };
        if (blocks == 0) return .{ .reason = .empty_prefix };
        try @import("invariants.zig").verifySequence(self, index);
        const sinks = @min(blocks, self.config.sink_blocks);
        var previous = digest.genesisDigest(self.config);
        for (0..@intCast(sinks)) |logical| {
            previous = digest.chainDigest(self.config, logical, previous, request.block_digests[logical]);
            const slot = try self.resident(index, logical);
            if (!std.mem.eql(u8, &slot.chain_digest, &previous))
                return .{ .reason = .sink_mismatch };
        }
        if (blocks > sinks and from < sequence.window_start_block)
            return self.finishDecision(try self.decision(index, sinks, self.config.sink_blocks, .evicted_gap_hit));
        for (request.block_digests[@intCast(sinks)..], @intCast(sinks)..) |content, logical| {
            previous = digest.chainDigest(self.config, logical, previous, content);
            if (logical < from) continue;
            const slot = try self.resident(index, logical);
            if (!std.mem.eql(u8, &slot.chain_digest, &previous)) {
                if (sequence.window_start_block > self.config.sink_blocks)
                    return self.finishDecision(try self.decision(index, sinks, self.config.sink_blocks, .evicted_gap_hit));
                return self.finishDecision(try self.decision(index, logical, self.config.sink_blocks, .digest_mismatch));
            }
        }
        return self.finishDecision(try self.decision(index, blocks, from, .hit));
    }

    pub fn rollbackToToken(self: *KvRingWindow, handle: t.SequenceHandle, token: u64) t.Error!t.StepReceipt {
        const index = try self.find(handle);
        const before = self.sequences[index];
        if (token > before.total_tokens) return error.OutOfRange;
        const width = self.config.block_tokens;
        const full = token / width;
        const remainder: u32 = @intCast(token % width);
        const sink_tokens = self.config.sink_blocks * @as(u64, width);
        if (token > sink_tokens and full < before.window_start_block) return error.EvictedWindowHole;
        var stats = self.stats;
        stats.total_rollbacks = try std.math.add(u64, stats.total_rollbacks, 1);
        const blocks = full + @intFromBool(remainder != 0);
        var tip = digest.genesisDigest(self.config);
        if (remainder != 0) {
            tip = (try self.resident(index, full)).previous_digest;
        } else if (full != 0) {
            if (full == before.window_start_block and full > self.config.sink_blocks) {
                tip = if (token == before.total_tokens) before.chain_tip else (try self.resident(index, full)).previous_digest;
            } else {
                tip = (try self.resident(index, full - 1)).chain_digest;
            }
        }
        var reclaimed: u64 = 0;
        for (self.sequenceSlots(index)) |*slot| {
            if (!slot.occupied) continue;
            if (slot.logical_block >= blocks) {
                slot.* = .{};
                reclaimed += 1;
            } else if (remainder != 0 and slot.logical_block == full) {
                slot.token_count = remainder;
                slot.digest_valid = false;
                slot.content_digest = t.zero_digest;
                slot.chain_digest = t.zero_digest;
            }
        }
        var after = before;
        after.logical_blocks = blocks;
        after.total_tokens = token;
        if (token <= sink_tokens) after.window_start_block = self.config.sink_blocks;
        after.chain_tip = tip;
        self.sequences[index] = after;
        self.stats = stats;
        var result = receipt(after);
        result.reclaimed_blocks = reclaimed;
        return result;
    }

    pub fn evictSequence(self: *KvRingWindow, handle: t.SequenceHandle) t.Error!t.StepReceipt {
        const index = try self.find(handle);
        var reclaimed: u64 = 0;
        for (self.sequenceSlots(index)) |*slot| {
            reclaimed += @intFromBool(slot.occupied);
            slot.* = .{};
        }
        self.sequences[index] = .{};
        var result = receipt(self.sequences[index]);
        result.reclaimed_blocks = reclaimed;
        return result;
    }

    pub fn verifyInvariants(self: *const KvRingWindow) t.Error!void {
        try @import("invariants.zig").verify(self);
    }

    pub fn physical(self: *const KvRingWindow, index: usize, logical: u64) usize {
        const local = if (logical < self.config.sink_blocks) logical else self.config.sink_blocks + (logical - self.config.sink_blocks) % self.config.window_blocks;
        return index * self.slots_per_sequence + @as(usize, @intCast(local));
    }

    pub fn resident(self: *const KvRingWindow, index: usize, logical: u64) t.Error!t.Slot {
        const sequence = self.sequences[index];
        if (logical >= sequence.logical_blocks) return error.OutOfRange;
        if (logical >= self.config.sink_blocks and logical < sequence.window_start_block)
            return error.EvictedWindowHole;
        const slot = self.slots[self.physical(index, logical)];
        if (!slot.occupied or slot.logical_block != logical or slot.generation != sequence.generation)
            return error.InvalidState;
        return slot;
    }

    fn sequenceSlots(self: *KvRingWindow, index: usize) []t.Slot {
        return self.slots[index * self.slots_per_sequence ..][0..self.slots_per_sequence];
    }

    fn find(self: *const KvRingWindow, handle: t.SequenceHandle) t.Error!usize {
        for (self.sequences, 0..) |sequence, index| {
            if (sequence.active and sequence.id == handle.id) {
                if (sequence.generation != handle.generation) return error.StaleGeneration;
                return index;
            }
        }
        return error.UnknownSequence;
    }

    fn receipt(sequence: t.Sequence) t.StepReceipt {
        return .{
            .total_tokens = sequence.total_tokens,
            .logical_blocks = sequence.logical_blocks,
            .window_start_block = sequence.window_start_block,
        };
    }

    fn finishDecision(self: *KvRingWindow, result: t.ResumeDecision) t.Error!t.ResumeDecision {
        var stats = self.stats;
        if (result.reason == .hit)
            stats.total_resume_hits = try std.math.add(u64, stats.total_resume_hits, 1);
        if (result.reason == .evicted_gap_hit)
            stats.total_evicted_gap_fallbacks = try std.math.add(u64, stats.total_evicted_gap_fallbacks, 1);
        self.stats = stats;
        return result;
    }

    fn decision(self: *const KvRingWindow, index: usize, blocks: u64, from: u64, reason: t.ResumeReason) t.Error!t.ResumeDecision {
        var result: t.ResumeDecision = .{ .resume_tokens = blocks * self.config.block_tokens, .reason = reason };
        const sinks = @min(blocks, self.config.sink_blocks);
        if (sinks > 0) self.addSpan(&result, index, 0, @intCast(sinks));
        var logical = from;
        while (logical < blocks) {
            const physical_slot = self.physical(index, logical);
            const local = physical_slot - index * self.slots_per_sequence;
            const count: usize = @intCast(@min(blocks - logical, self.slots_per_sequence - local));
            self.addSpan(&result, index, logical, count);
            logical += count;
        }
        return result;
    }

    fn addSpan(self: *const KvRingWindow, result: *t.ResumeDecision, index: usize, logical: u64, count: usize) void {
        result.spans[result.span_count] = .{
            .logical_start_block = logical,
            .physical_start_slot = self.physical(index, logical),
            .block_count = count,
            .generation = self.sequences[index].generation,
        };
        result.span_count += 1;
    }
};

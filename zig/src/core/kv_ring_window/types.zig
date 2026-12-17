const std = @import("std");

pub const Digest = [32]u8;
pub const zero_digest: Digest = @splat(0);

pub const Config = struct {
    sink_blocks: usize,
    window_blocks: usize,
    block_tokens: u32,
    max_sequences: usize,
    weight_revision: Digest,
    kv_format_id: u32,
};

pub const Error = std.mem.Allocator.Error || error{
    InvalidConfig,
    Overflow,
    SequenceExists,
    SequenceCapacity,
    UnknownSequence,
    StaleGeneration,
    UnalignedToken,
    OutOfRange,
    InvalidDigestCount,
    EvictedWindowHole,
    InvalidState,
};

pub const SequenceHandle = struct { id: u64, generation: u64 };

pub const Sequence = struct {
    active: bool = false,
    id: u64 = 0,
    generation: u64 = 0,
    logical_blocks: u64 = 0,
    total_tokens: u64 = 0,
    window_start_block: u64 = 0,
    chain_tip: Digest = zero_digest,
};

pub const Slot = struct {
    occupied: bool = false,
    logical_block: u64 = 0,
    generation: u64 = 0,
    token_count: u32 = 0,
    digest_valid: bool = false,
    previous_digest: Digest = zero_digest,
    content_digest: Digest = zero_digest,
    chain_digest: Digest = zero_digest,
};

pub const LogicalBlock = struct {
    logical_block: u64,
    token_count: u32,
    digest_valid: bool,
    chain_digest: Digest,
};

pub const PhysicalBlock = struct {
    logical_block: u64,
    physical_slot: usize,
    generation: u64,
    token_count: u32,
    digest_valid: bool,
    chain_digest: Digest,

    pub fn logicalBlock(self: PhysicalBlock) LogicalBlock {
        return .{
            .logical_block = self.logical_block,
            .token_count = self.token_count,
            .digest_valid = self.digest_valid,
            .chain_digest = self.chain_digest,
        };
    }
};

pub const PhysicalSpan = struct {
    logical_start_block: u64 = 0,
    physical_start_slot: usize = 0,
    block_count: usize = 0,
    generation: u64 = 0,
};

pub const ResumeReason = enum {
    hit,
    empty_prefix,
    sink_mismatch,
    digest_mismatch,
    evicted_gap_hit,
    weight_revision_mismatch,
    kv_format_mismatch,
};

pub const PrefixRequest = struct {
    candidate_tokens: u64,
    block_digests: []const Digest,
    weight_revision: Digest,
    kv_format_id: u32,
    // An additional attention range may widen, but cannot narrow, the configured trailing window.
    attend_from_token: ?u64 = null,
};

pub const ResumeDecision = struct {
    resume_tokens: u64 = 0,
    reason: ResumeReason,
    spans: [3]PhysicalSpan = @splat(.{}),
    span_count: u8 = 0,
};

pub const StepReceipt = struct {
    total_tokens: u64,
    logical_blocks: u64,
    window_start_block: u64,
    appended_blocks: u64 = 0,
    wrapped_evictions: u64 = 0,
    reclaimed_blocks: u64 = 0,
};

pub const Stats = struct {
    total_appended_blocks: u64 = 0,
    total_wrapped_evictions: u64 = 0,
    total_rollbacks: u64 = 0,
    total_resume_hits: u64 = 0,
    total_evicted_gap_fallbacks: u64 = 0,
};

const std = @import("std");
const Allocator = std.mem.Allocator;
const block_hash = @import("block_hash.zig");

pub const Digest = block_hash.Digest;
pub const PrefixScope = block_hash.PrefixScope;
pub const HashError = block_hash.HashError;

/// Optional chain-digest callback signature used by collision regression tests.
pub const ChainDigestFn = *const fn (
    weight_revision_sha: Digest,
    kv_format_id: u32,
    prev_chain_digest: Digest,
    block: []const u32,
    block_tokens: u32,
) HashError!Digest;

/// Errors returned by `PrefixIndex` initialization, insertion, acquisition, and release operations.
pub const IndexError = HashError || Allocator.Error || error{
    InvalidCapacity,
    CapacityOverflow,
    BlockIdSliceTooShort,
    IndexFull,
    AllEntriesPinned,
    DigestCollision,
    BlockNotFound,
    InvalidBlockCount,
    RefCountOverflow,
    RefCountUnderflow,
};

/// Bounded configuration for a fixed-arena prefix-block radix index.
pub const Config = struct { block_tokens: u32 = 64, max_entries: u32, evict_on_insert: bool = false };

/// Metadata stored for each indexed fixed-size prefix block.
pub const BlockEntry = struct {
    chain_digest: Digest,
    parent_digest: Digest,
    weight_revision_sha: Digest,
    kv_format_id: u32,
    physical_block_id: u64,
    depth_blocks: u32,
    ref_count: u32,
    last_touch_tick: u64,
    token_slice_digest: Digest,
};

/// Parameters for inserting a full-block token prefix into the index.
pub const InsertParams = struct {
    tokens: []const u32,
    weight_revision_sha: Digest,
    kv_format_id: u32,
    physical_block_ids: []const u64,
    touch_tick: ?u64 = null,
};

/// Summary returned by `insertPrefix`.
pub const InsertResult = struct {
    inserted_blocks: u32 = 0,
    reused_blocks: u32 = 0,
    evicted_blocks: u32 = 0,
    total_blocks: u32 = 0,
};

/// Parameters for exact prefix lookup, acquisition, or release.
pub const MatchParams = struct { tokens: []const u32, weight_revision_sha: Digest, kv_format_id: u32 };

/// Separate lookup-path vs exact token-compare accounting returned on every match call.
pub const MatchAccounting = struct {
    blocks_hashed: u32 = 0,
    lookup_steps: u32 = 0,
    hash_probes: u32 = 0,
    blocks_verified: u32 = 0,
    tokens_compared: usize = 0,
};

/// Result returned by `longestMatch` and `acquirePrefix`.
pub const MatchResult = struct {
    matched_blocks: u32 = 0,
    matched_tokens: usize = 0,
    physical_block_ids_written: u32 = 0,
    truncated_by_output_cap: bool = false,
    collision_detected: bool = false,
    collision_block_index: ?u32 = null,
    accounting: MatchAccounting = .{},
};

/// Point-in-time occupancy and clock snapshot for observability and testing.
pub const IndexStats = struct {
    max_entries: u32,
    live_entries: u32,
    pinned_entries: u32,
    unpinned_entries: u32,
    table_capacity: u32,
    tombstone_count: u32,
    rehash_count: u32,
    clock_tick: u64,
};

const std = @import("std");
const Allocator = std.mem.Allocator;
const block_hash = @import("block_hash.zig");

pub const Digest = block_hash.Digest;

/// Prospective block plan captured during insert preflight before any index mutation.
pub const StagedBlock = struct {
    chain_digest: Digest,
    existing_slot: ?u32,
};

const StagingBucket = struct {
    gen: u32 = 0,
    staged_idx: u32 = 0,
    hash64: u64 = 0,
};

/// Fixed pre-allocated staging table and clock-renormalization scratch workspace for `PrefixIndex`.
pub const InsertStaging = struct {
    gen: u32,
    len: u32,
    entries: []StagedBlock,
    buckets: []StagingBucket,
    rank_scratch: []u32,

    /// Allocates fixed staging entries, open-addressed probe buckets, and clock-rank scratch once.
    pub fn init(allocator: Allocator, max_entries: u32, table_cap: u32) Allocator.Error!InsertStaging {
        const entries = try allocator.alloc(StagedBlock, max_entries);
        errdefer allocator.free(entries);
        const buckets = try allocator.alloc(StagingBucket, table_cap);
        errdefer allocator.free(buckets);
        const rank_scratch = try allocator.alloc(u32, max_entries);
        errdefer allocator.free(rank_scratch);

        @memset(buckets, StagingBucket{});
        @memset(rank_scratch, 0);

        return .{
            .gen = 0,
            .len = 0,
            .entries = entries,
            .buckets = buckets,
            .rank_scratch = rank_scratch,
        };
    }

    /// Releases all pre-allocated staging buffers.
    pub fn deinit(self: *InsertStaging, allocator: Allocator) void {
        allocator.free(self.rank_scratch);
        allocator.free(self.buckets);
        allocator.free(self.entries);
        self.* = undefined;
    }

    /// Starts a new O(1) staging epoch, clearing the bucket array only on 32-bit generation wraparound.
    pub fn begin(self: *InsertStaging) void {
        if (self.gen == std.math.maxInt(u32)) {
            @memset(self.buckets, StagingBucket{});
            self.gen = 0;
        }
        self.gen += 1;
        self.len = 0;
    }

    /// Records a prospective block digest and rejects any intra-batch duplicate with `error.DigestCollision`.
    pub fn tryPushUnique(
        self: *InsertStaging,
        chain_digest: Digest,
        existing_slot: ?u32,
    ) error{DigestCollision}!void {
        const mask = self.buckets.len - 1;
        const h64 = block_hash.digestToHash64(chain_digest);
        var idx: usize = @intCast(h64 & mask);
        for (0..self.buckets.len) |_| {
            const b = &self.buckets[idx];
            if (b.gen != self.gen) {
                const staged_idx = self.len;
                self.entries[staged_idx] = .{
                    .chain_digest = chain_digest,
                    .existing_slot = existing_slot,
                };
                b.* = .{ .gen = self.gen, .staged_idx = staged_idx, .hash64 = h64 };
                self.len += 1;
                return;
            }
            if (b.hash64 == h64 and std.mem.eql(u8, &self.entries[b.staged_idx].chain_digest, &chain_digest)) {
                return error.DigestCollision;
            }
            idx = (idx + 1) & mask;
        }
        unreachable;
    }

    /// Returns the staged prospective blocks populated by the current preflight pass.
    pub fn slice(self: *const InsertStaging) []const StagedBlock {
        return self.entries[0..self.len];
    }
};

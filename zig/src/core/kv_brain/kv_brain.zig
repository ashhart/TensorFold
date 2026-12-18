//! Clean-room cross-restart content-addressed NVMe KV Brain core (Slice 1).
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const merkle = @import("merkle.zig");
pub const manifest = @import("manifest.zig");
pub const store = @import("store.zig");

pub const Digest = merkle.Digest;
pub const ModelSeal = merkle.ModelSeal;
pub const BlockKey = merkle.BlockKey;
pub const Utf8BoundaryMap = merkle.Utf8BoundaryMap;
pub const PrefixMatch = merkle.PrefixMatch;
pub const BlockHeader = manifest.BlockHeader;
pub const VerifiedEnvelope = manifest.VerifiedEnvelope;
pub const VerifyResult = manifest.VerifyResult;
pub const KvBrainStore = store.KvBrainStore;
pub const StoreConfig = store.StoreConfig;
pub const RestoreOptions = store.RestoreOptions;
pub const RestoreResult = store.RestoreResult;
pub const RestoredBlock = store.RestoredBlock;
pub const PutOutcome = store.PutOutcome;
pub const Telemetry = store.Telemetry;

/// Result of restoring the longest contiguous verified checkpoint prefix for an edited prompt.
pub const PrefixRestore = struct {
    match: PrefixMatch,
    restored_blocks: usize,
    restored_tokens: usize,
    last_block: ?RestoredBlock,

    pub fn deinit(self: *PrefixRestore, a: Allocator) void {
        if (self.last_block) |*blk| blk.deinit(a);
        self.* = undefined;
    }
};

/// Diffs `new_tokens` against `cached_tokens` and restores the deepest verified checkpoint block from NVMe.
pub fn restoreEditedPrefix(
    kv_store: *KvBrainStore,
    a: Allocator,
    seal: ModelSeal,
    block_tokens: u32,
    cached_tokens: []const u32,
    new_tokens: []const u32,
    utf8_map: ?Utf8BoundaryMap,
    opts: RestoreOptions,
) !PrefixRestore {
    const match = try merkle.longestMatchingPrefix(cached_tokens, new_tokens, block_tokens, utf8_map);
    if (match.checkpoint_blocks == 0) {
        return .{ .match = match, .restored_blocks = 0, .restored_tokens = 0, .last_block = null };
    }
    const chain = try merkle.computeBlockChain(a, seal, block_tokens, new_tokens[0..match.checkpoint_tokens]);
    defer a.free(chain);
    var idx = chain.len;
    while (idx > 0) : (idx -= 1) {
        if (utf8_map) |map| {
            const end = idx * @as(usize, block_tokens);
            if (!merkle.isUtf8CodepointBoundary(map.bytes, map.token_end_bytes[end - 1])) continue;
        }
        const res = try kv_store.restore(a, seal, chain[idx - 1], opts);
        switch (res) {
            .hit => |blk| return .{
                .match = match,
                .restored_blocks = idx,
                .restored_tokens = idx * @as(usize, block_tokens),
                .last_block = blk,
            },
            .miss_bypass => return .{
                .match = match,
                .restored_blocks = 0,
                .restored_tokens = 0,
                .last_block = null,
            },
            .miss_cold, .miss_corrupt, .miss_stale => continue,
        }
    }
    return .{ .match = match, .restored_blocks = 0, .restored_tokens = 0, .last_block = null };
}

test {
    _ = @import("kv_brain_test.zig");
    _ = @import("regression_test.zig");
}

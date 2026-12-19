//! Collision-proof exact prefix-block radix index with chained SHA-256 keys and bounded refcounted LRU.
pub const block_hash = @import("block_hash.zig");
pub const radix = @import("radix.zig");

pub const Digest = block_hash.Digest;
pub const HashError = block_hash.HashError;
pub const PrefixScope = block_hash.PrefixScope;
pub const BlockVerifyResult = block_hash.BlockVerifyResult;
pub const ExactVerifyResult = block_hash.ExactVerifyResult;
pub const zero_digest = block_hash.zero_digest;
pub const min_block_tokens = block_hash.min_block_tokens;
pub const max_block_tokens = block_hash.max_block_tokens;
pub const isValidBlockTokens = block_hash.isValidBlockTokens;
pub const validateBlockTokens = block_hash.validateBlockTokens;
pub const fullBlockCount = block_hash.fullBlockCount;
pub const tokenSliceDigest = block_hash.tokenSliceDigest;
pub const chainBlockDigest = block_hash.chainBlockDigest;
pub const chainPrefixDigests = block_hash.chainPrefixDigests;
pub const verifyExactBlockTokens = block_hash.verifyExactBlockTokens;
pub const verifyExactPrefixTokens = block_hash.verifyExactPrefixTokens;

pub const IndexError = radix.IndexError;
pub const Config = radix.Config;
pub const BlockEntry = radix.BlockEntry;
pub const InsertParams = radix.InsertParams;
pub const InsertResult = radix.InsertResult;
pub const MatchParams = radix.MatchParams;
pub const MatchAccounting = radix.MatchAccounting;
pub const MatchResult = radix.MatchResult;
pub const IndexStats = radix.IndexStats;
pub const PrefixIndex = radix.PrefixIndex;

test {
    _ = block_hash;
    _ = radix;
    _ = @import("prefix_index_test.zig");
    _ = @import("prefix_index_regression_test.zig");
}

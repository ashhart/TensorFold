/// Tenant-isolated copy-on-write prefix KV page tree and content-addressed block dedup.
pub const block_hash = @import("block_hash.zig");
pub const page_tree = @import("page_tree.zig");

pub const Sha256 = block_hash.Sha256;
pub const BlockDigest = block_hash.BlockDigest;
pub const HashError = block_hash.HashError;
pub const hashTenantScope = block_hash.hashTenantScope;
pub const computeBlockDigest = block_hash.computeBlockDigest;

pub const PageId = page_tree.PageId;
pub const NO_PAGE = page_tree.NO_PAGE;
pub const PageState = page_tree.PageState;
pub const PoolConfig = page_tree.PoolConfig;
pub const TreeError = page_tree.TreeError;
pub const PrefixMatch = page_tree.PrefixMatch;
pub const CommitResult = page_tree.CommitResult;
pub const CowSplitResult = page_tree.CowSplitResult;
pub const PoolStats = page_tree.PoolStats;
pub const PrefixTreeCow = page_tree.PrefixTreeCow;

test {
    _ = @import("prefix_tree_cow_test.zig");
}

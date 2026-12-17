//! Exact token-chain page sharing; callers serialize operations and own the backend KV storage.
pub const pool = @import("pool.zig");
pub const PageId = pool.PageId;
pub const Key = pool.Key;
pub const CopyOp = pool.CopyOp;
pub const MemoryStats = pool.MemoryStats;
pub const Pool = pool.Pool;
pub const Tree = @import("tree.zig").Tree;
pub const Session = @import("tree.zig").Session;
pub const chainKey = pool.chainKey;

test {
    _ = @import("cow_prefix_test.zig");
}

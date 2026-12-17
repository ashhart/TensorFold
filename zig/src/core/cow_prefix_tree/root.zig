//! Agent prefix KV tree, slice 1: shared pages, prefill coalescing, copy-on-write branches and zero-on-reclaim.

pub const page_pool = @import("page_pool.zig");
pub const radix = @import("radix.zig");
pub const cow_fork = @import("cow_fork.zig");

pub const PageId = page_pool.PageId;
pub const PageOps = page_pool.PageOps;
pub const PagePool = page_pool.PagePool;
pub const PrefixTree = radix.PrefixTree;
pub const InflightState = radix.InflightState;
pub const SeqId = radix.SeqId;
pub const LineageTable = cow_fork.LineageTable;
pub const LineageGenId = cow_fork.LineageGenId;

test {
    _ = page_pool;
    _ = radix;
    _ = cow_fork;
    _ = @import("cow_prefix_test.zig");
    _ = @import("cow_fork_test.zig");
}

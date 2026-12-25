//! Copy-on-write forks of a cached prompt (POST /v1/kv/fork, README.md): the registry and its HTTP contract.
pub const contract = @import("contract.zig");
pub const forks = @import("forks.zig");

test {
    _ = contract;
    _ = forks; // its other tests are pool_test.zig's, over a real page pool (kv_pool_checks.zig)
}

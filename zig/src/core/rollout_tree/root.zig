//! Rollout trees (README.md): many branches of one pinned prompt, each with its own seed and its own receipt.
pub const keys = @import("keys.zig");
pub const merkle = @import("merkle.zig");
pub const receipt = @import("receipt.zig");
pub const journal = @import("journal.zig");
pub const snap = @import("snap.zig");
pub const tree = @import("tree.zig");
pub const Pins = @import("pins.zig").Pins;

pub const Tree = tree.Tree;

test {
    _ = keys;
    _ = merkle;
    _ = Pins; // its tests are pool_test.zig's, over a real page pool (kv_pool_checks.zig)
    _ = @import("receipt_test.zig");
    _ = @import("tree_test.zig");
    _ = @import("journal_test.zig");
    _ = @import("snap_test.zig");
}

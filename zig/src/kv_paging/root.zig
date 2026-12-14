//! Opt-in online VRAM-to-host KV paging for CUDA lanes: the budget split, pinned host slots and the layer walk.
pub const budget = @import("budget.zig");
pub const Store = @import("host_store.zig").Store;
pub const pager = @import("pager.zig");
pub const Pager = pager.Pager;
pub const walker = @import("walker.zig");

test {
    _ = budget;
    _ = pager;
    _ = @import("host_store.zig");
}

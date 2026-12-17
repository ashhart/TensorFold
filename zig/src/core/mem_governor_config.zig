//! A serving build opts in explicitly; default binaries carry no governor state or request-side work.
const root = @import("root");
pub const budget: u64 = if (@hasDecl(root, "mem_governor_budget")) root.mem_governor_budget else 0;
pub const available = budget > 0 or @import("builtin").is_test;
pub const State = if (available) struct {
    governor: ?@import("mem_governor").Governor = null,
} else struct {};
pub const Prefill = if (available) struct {
    committed: @import("std").atomic.Value(u32) = .init(0),
    paused: bool = false,
} else struct {};

//! Host test root for `agent_hibernate` at `zig/src/core/` so GGUF imports stay in one module.
pub const agent_hibernate = @import("agent_hibernate/root.zig");

test {
    _ = agent_hibernate;
}

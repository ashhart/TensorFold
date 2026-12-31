//! The native Metal build's owner module already holds the qwen27 DFlash files; Qwen4 takes them from it.
const q = @import("owner").qwen27;
pub const config = q.dflash.config;
pub const weights = q.dflash.weights;
pub const operators = q.dflash.operators;
pub const execution = q.dflash.execution;
pub const selector = q.dflash.selector;
pub const drafter = q.dflash.drafter;
pub const pruned_vocab = q.dflash.runtime_head.policy;
pub const rope = q.dflash.rope;
pub const checkpoint = q.checkpoint;

comptime {
    // The native Metal bridge must expose the same draft-head policy as the standalone module.
    _ = pruned_vocab.stock_width;
}

//! The qwen27 DFlash files the Qwen4 drafter shares, in a module of their own (each file belongs to one module).
pub const config = @import("src/families/dflash/config.zig");
pub const weights = @import("src/families/dflash/weights.zig");
pub const operators = @import("src/families/dflash/operators.zig");
pub const execution = @import("src/families/dflash/execution.zig");
pub const selector = @import("src/families/dflash/selector.zig");
pub const drafter = @import("src/families/dflash/drafter.zig");
pub const pruned_vocab = @import("src/families/dflash/pruned_vocab.zig");
pub const rope = @import("src/families/dflash/rope.zig");
pub const checkpoint = @import("src/families/qwen27/checkpoint.zig");
pub const fixtures = @import("src/families/dflash/fixtures.zig"); // tests
pub const qwen4_config_test = @import("src/families/dflash/qwen4_config_test.zig"); // tests
test {
    _ = config;
    _ = weights;
    _ = operators;
    _ = selector;
    _ = checkpoint;
    _ = fixtures;
    _ = qwen4_config_test;
    _ = @import("src/families/dflash/nanbeige_config_test.zig");
}

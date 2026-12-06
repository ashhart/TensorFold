//! The qwen27 DFlash files the Qwen4 drafter shares, in a module of their own (each file belongs to one module).
pub const config = @import("src/families/qwen27/dflash/config.zig");
pub const weights = @import("src/families/qwen27/dflash/weights.zig");
pub const operators = @import("src/families/qwen27/dflash/operators.zig");
pub const execution = @import("src/families/qwen27/dflash/execution.zig");
pub const selector = @import("src/families/qwen27/dflash/selector.zig");
pub const checkpoint = @import("src/families/qwen27/checkpoint.zig");
pub const fixtures = @import("src/families/qwen27/dflash/fixtures.zig"); // tests
pub const qwen4_config_test = @import("src/families/qwen27/dflash/qwen4_config_test.zig"); // tests
test {
    _ = config;
    _ = weights;
    _ = operators;
    _ = selector;
    _ = checkpoint;
    _ = fixtures;
    _ = qwen4_config_test;
}

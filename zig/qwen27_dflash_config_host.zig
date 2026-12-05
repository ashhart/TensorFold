//! The Qwen27 DFlash drafter config: its parser, the parent's target context and admission, on the host.
pub const rope_yarn = @import("src/core/rope_yarn.zig"); // the target config's yarn tests read it from core
test {
    _ = @import("src/families/qwen27/dflash/config.zig");
    _ = @import("src/families/qwen27/dflash/qwen4_config_test.zig");
}

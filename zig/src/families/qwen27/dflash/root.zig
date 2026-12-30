//! DFlash2 Metal runtime bound to the Qwen3.8-27B target; drafter-agnostic contracts live in `families/dflash`.
pub const dflash = @import("dflash");
pub const generation = @import("generation.zig");
pub const runtime_backend = @import("runtime_backend.zig");
pub const runtime_model = @import("runtime_model.zig");
pub const admit = @import("admit.zig");
pub const config = dflash.config;
pub const known = dflash.known;
pub const weights = dflash.weights;
pub const operators = dflash.operators;
pub const execution = dflash.execution;
pub const session = dflash.session;
pub const selector = dflash.selector;
pub const runtime_head = dflash.runtime_head;
pub const drafter = dflash.drafter;
pub const rope = dflash.rope;
test {
    _ = @import("runtime_target.zig");
    _ = @import("runtime_context.zig");
    _ = @import("runtime_callbacks.zig");
    _ = @import("execution_test.zig");
    _ = dflash;
}

//! Hybrid sliding-window admission without devices: the shared plan and the Llama and Nanbeige config refusals.
test {
    _ = @import("core/swa_layers.zig");
    _ = @import("families/llama/window_test.zig");
}

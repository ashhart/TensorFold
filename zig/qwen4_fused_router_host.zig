//! Host root for fused router and zero-TG-memory pipelined lm_head argmax tests.
test {
    _ = @import("src/families/qwen4/metal_fused_router_test.zig");
    _ = @import("src/families/qwen4/metal_fused_router_closure_test.zig");
    _ = @import("src/families/qwen4/metal_fused_router_numeric_test.zig");
}

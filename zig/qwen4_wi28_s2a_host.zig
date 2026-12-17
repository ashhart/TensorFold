//! Host root for WI-28 Slice 2A fused router and zero-TG-memory pipelined lm_head argmax tests.
test {
    _ = @import("src/families/qwen4/metal_wi28_s2a_test.zig");
    _ = @import("src/families/qwen4/metal_s2a_closure_test.zig");
    _ = @import("src/families/qwen4/metal_s2a_numeric_test.zig");
}

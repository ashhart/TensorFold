//! Qwen4's opt-in NVFP4 mma experts on the CPU: switch, admission, swizzle and packed fragments against a W4A4 sum.
test {
    _ = @import("src/families/qwen4/cuda_nvfp4_mma_test.zig");
    _ = @import("src/families/qwen4/cuda_nvfp4_mma_retire_test.zig");
}

//! Isolated CUDA FITQ loader, planner, and oracle tests without loading a GPU driver.
test {
    _ = @import("src/families/qwen4/cuda_fitq_test.zig");
    _ = @import("src/families/qwen4/cuda_fitq_plan_test.zig");
}

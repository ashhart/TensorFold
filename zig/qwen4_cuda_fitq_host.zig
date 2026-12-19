//! Isolated CUDA FITQ loader tests use the real checkpoint reader without loading a GPU driver.
test {
    _ = @import("src/families/qwen4/cuda_fitq_test.zig");
}

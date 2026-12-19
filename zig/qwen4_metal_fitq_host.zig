//! Isolated Qwen4 Metal FITQ 1.0 tests use the real checkpoint reader without a Metal GPU.
test {
    _ = @import("src/families/qwen4/metal_fitq_test.zig");
}

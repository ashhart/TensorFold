//! Isolated Qwen4 Metal FITQ 1.0 and 2.0 tests use the real checkpoint readers without a Metal GPU.
test {
    _ = @import("src/families/qwen4/metal_fitq_test.zig");
    _ = @import("src/families/qwen4/metal_fitq2_test.zig");
    _ = @import("src/families/qwen4/metal_fitq2_nax_test.zig");
}

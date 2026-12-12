//! Root entry for `zig build test-qwen4-metal-bf16-gemv` (package root at `zig/`).
test {
    _ = @import("tests/qwen4/metal_bf16_gemv_test.zig");
    _ = @import("tests/qwen4/wo_default_off_test.zig");
}

//! Root entry for `zig build test-qwen4-metal-moe` (package root at `zig/`).
test {
    _ = @import("tests/qwen4/metal_moe_test.zig");
    _ = @import("tests/qwen4/metal_fused_test.zig");
    _ = @import("tests/qwen4/gemv4_bench_test.zig");
}

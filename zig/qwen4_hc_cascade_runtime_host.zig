//! Host test root for HC-Cascade v4.0 discovery, weights, 1.00x KV/GDN state, and phase-gated runtime tests.
test {
    _ = @import("src/families/qwen4/hc_cascade_runtime_test.zig");
}

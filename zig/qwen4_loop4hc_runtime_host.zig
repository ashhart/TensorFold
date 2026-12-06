//! Host test root for Loop4-HC v3.0 config, weights, state layout, multi-pass forward and Prompt-Split tests.
test {
    _ = @import("src/families/qwen4/loop4hc_runtime_test.zig");
}

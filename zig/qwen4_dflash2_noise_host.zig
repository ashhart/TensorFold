//! Exercise the production Qwen4 draft selector without device kernels or checkpoint weights.
test {
    _ = @import("src/families/qwen4/dflash2_noise_test.zig");
}

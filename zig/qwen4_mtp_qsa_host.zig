//! Host test root for zero-sync MTP7 chain and adaptive exact-BF16 QSA Split-K.
test {
    _ = @import("src/families/qwen4/metal_mtp_qsa_test.zig");
    _ = @import("src/families/qwen4/metal_mtp_qsa_live_test.zig");
}

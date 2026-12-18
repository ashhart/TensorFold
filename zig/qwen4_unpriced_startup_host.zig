//! The actual native MTP owner refuses an explicit unpriced shared depth and releases its recording storage.
test "Qwen4 unpriced MTP startup: explicit shared drafting refuses and releases the owner" {
    try @import("src/families/qwen4/native_host_test.zig").unpricedMtpStartup();
}

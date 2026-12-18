//! The actual native MTP owner keeps explicit unpriced depths in lone rounds and releases its storage cleanly.
test "Qwen4 unpriced MTP startup: explicit shared drafting refuses and releases the owner" {
    try @import("src/families/qwen4/native_host_test.zig").unpricedMtpStartup();
}

//! Verify sink rows, the TF_VERIFY_SINK_AUDIT audit and every opener's startup refusal, on the host without devices.
test {
    _ = @import("core/verify_sink_test.zig");
}

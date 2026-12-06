//! The host reference test group: admission, geometry, LSTM, TDT decode and the round trip.
test {
    _ = @import("config_test.zig");
    _ = @import("encoder_test.zig");
    _ = @import("prediction_test.zig");
    _ = @import("decode_test.zig");
    _ = @import("joint_test.zig");
    _ = @import("roundtrip_test.zig");
}

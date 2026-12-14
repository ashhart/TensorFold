//! Parakeet-TDT-0.6B-v3 host f32 reference family (Slice 1).
pub const config = @import("config.zig");
pub const weights = @import("weights.zig");
pub const frontend = @import("frontend.zig");
pub const encoder = @import("encoder.zig");
pub const prediction = @import("prediction.zig");
pub const joint = @import("joint.zig");
pub const decode = @import("decode.zig");

pub const Config = config.Config;
pub const Weights = weights.Weights;
pub const Encoder = encoder.Encoder;
pub const Prediction = prediction.Prediction;
pub const Joint = joint.Joint;

test {
    _ = config;
    _ = weights;
    _ = frontend;
    _ = encoder;
    _ = prediction;
    _ = joint;
    _ = decode;
    _ = @import("parakeet_tdt_test.zig");
}

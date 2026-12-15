//! Cohere ASR v2 on the host: config and tensor admission, the BF16 forward at torch's rounding points; no kernel.
pub const config = @import("config.zig");
pub const layout = @import("layout.zig");
pub const weights = @import("weights.zig");
pub const ops = @import("ops.zig");
pub const encoder = @import("encoder.zig");
pub const decoder = @import("decoder.zig");
pub const alignment = @import("alignment.zig");
pub const shape = @import("shape.zig");

pub const Config = config.Config;
pub const Weights = weights.Weights;

test {
    _ = @import("weights_bind_test.zig");
    _ = config;
    _ = layout;
    _ = weights;
    _ = ops;
    _ = encoder;
    _ = decoder;
    _ = alignment;
    _ = shape;
    _ = @import("config_test.zig");
    _ = @import("layout_test.zig");
    _ = @import("forward_test.zig");
    _ = @import("shape_test.zig");
}

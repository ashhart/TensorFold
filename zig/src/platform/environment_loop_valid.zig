//! Valid parse cases for the Looped Qwen3.8-27B adapter's setting.
pub fn cases(comptime Case: type) [6]Case {
    return [_]Case{
        .{ .name = "TF_LOOP_ADAPTER", .raw = "/models/looped/ckpt_200.safetensors", .n = 0 },
    } ++ @import("environment_hc_cascade_valid.zig").cases(Case);
}

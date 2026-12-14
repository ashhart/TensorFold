//! Scalar DFlash2 launches: source ceilings; device compiler reflection still has to match them.
const M = @import("limits.zig").MetalLaunch;
pub const metal = blk: {
    var out: [5]M = undefined;
    for (&out, .{ "tf_q4d2_rms_sum", "tf_q4d2_rms", "tf_q4d2_rope", "tf_q4d2_scores", "tf_q4d2_attention" }) |*r, name| {
        r.* = .{ .name = "qwen4-dflash2 scalar " ++ name, .threads = 128, .reserved = 128, .tg_memory = 0 };
    }
    break :blk out ++ [_]M{.{ .name = "qwen4-dflash2 gather tf_q4d2_gather_taps", .threads = 256, .reserved = 256, .tg_memory = 0 }};
};

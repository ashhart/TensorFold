//! Raw HF MTP norm/rope preserves FP32 1+w; compiler resources remain pending until a device build records them.
const registry = @import("registry.zig");
pub const cuda = [_]registry.CudaRecord{.{
    .launch = .{ .name = "tf_q36m_norm_rope_raw", .symbol = "tf_q36m_norm_rope_raw", .image = "qwen36_mtp", .threads = 32, .min_sm = 80 },
    .usage = registry.none,
    .later_pending = true,
}};

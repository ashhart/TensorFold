//! Flash Next's opt-in ANE share kernels as replay_prompt launches them: no threadgroup memory, groups reserved.
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "flashnext ane fnext_ane_pack", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "flashnext ane fnext_ane_merge", .threads = 64, .tg_memory = 0, .reserved = 64 },
};

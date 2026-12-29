//! DeepSeek V4.1's routed-expert Metal launches (experts_kimi's plan and combine, the V4.1 act_quant, up and down).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "dsv41 experts plan tf_dsv41_route_plan", .threads = 1024, .tg_memory = 12544, .m1 = 1024, .m2 = 1024 },
    .{ .name = "dsv41 experts up r1 tf_dsv41_xp_up_r1", .threads = 256, .tg_memory = 5888, .reserved = 256 },
    .{ .name = "dsv41 experts up r2 tf_dsv41_xp_up_r2", .threads = 256, .tg_memory = 11776, .reserved = 256 },
    .{ .name = "dsv41 experts up r4 tf_dsv41_xp_up_r4", .threads = 256, .tg_memory = 23552, .reserved = 256 },
    .{ .name = "dsv41 experts quant tf_dsv41_xp_quant", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "dsv41 experts up coded one tf_dsv41_xp_upc_one", .threads = 256, .tg_memory = 13568, .reserved = 256 },
    .{ .name = "dsv41 experts up coded rows tf_dsv41_xp_upc_rows", .threads = 256, .tg_memory = 1024, .reserved = 256 },
    .{ .name = "dsv41 experts down one tf_dsv41_xp_down_one", .threads = 256, .tg_memory = 7680, .reserved = 256 },
    .{ .name = "dsv41 experts down rows tf_dsv41_xp_down_rows", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "dsv41 experts combine tf_dsv41_xp_combine", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "dsv41 experts combine f32 tf_dsv41_xp_combine_f32", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "dsv41 xdec up r1 tf_dsv41_xdec_up_r1", .threads = 256, .tg_memory = 128, .reserved = 256, .offline = false },
    .{ .name = "dsv41 xdec up r2 tf_dsv41_xdec_up_r2", .threads = 256, .tg_memory = 256, .reserved = 256, .offline = false },
    .{ .name = "dsv41 xdec up r6 tf_dsv41_xdec_up", .threads = 256, .tg_memory = 768, .reserved = 256, .offline = false },
    .{ .name = "dsv41 xdec down r1 tf_dsv41_xdec_down_r1", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "dsv41 xdec down r2 tf_dsv41_xdec_down_r2", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
    .{ .name = "dsv41 xdec down r6 tf_dsv41_xdec_down", .threads = 256, .tg_memory = 0, .reserved = 256, .offline = false },
};

test "the DeepSeek V4.1 routed-expert launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}

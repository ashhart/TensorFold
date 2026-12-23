//! NemoChonk DSA launches: decode MQA, bit-exact multi-row scores, parallel radix top-k, and NAX prefill scores.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "metal nemochonk dsa direct nc_dsa_mqa_direct", .threads = 256, .tg_memory = 4096, .reserved = 256 },
    .{ .name = "metal nemochonk dsa attend nc_dsa_mqa_attend", .threads = 256, .tg_memory = 4096, .reserved = 256 },
    .{ .name = "metal nemochonk dsa merge nc_dsa_mqa_merge", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal nemochonk dsa long scores_m1 nc_dsa_ix_scores_m1", .threads = 256, .tg_memory = 48, .reserved = 256 },
    .{ .name = "metal nemochonk dsa long scores_m4 nc_dsa_ix_scores_m4", .threads = 128, .tg_memory = 160, .reserved = 128 },
    .{ .name = "metal nemochonk dsa long scores_m8 nc_dsa_ix_scores_m8", .threads = 128, .tg_memory = 304, .reserved = 128 },
    .{ .name = "metal nemochonk dsa long topk_init nc_dsa_topk_init", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal nemochonk dsa long topk_hist nc_dsa_topk_hist", .threads = 256, .tg_memory = 1024, .reserved = 256 },
    .{ .name = "metal nemochonk dsa long topk_pick nc_dsa_topk_pick", .threads = 256, .tg_memory = 48, .reserved = 256 },
    .{ .name = "metal nemochonk dsa long topk_count nc_dsa_topk_count", .threads = 256, .tg_memory = 64, .reserved = 256 },
    .{ .name = "metal nemochonk dsa long topk_emit nc_dsa_topk_emit", .threads = 256, .tg_memory = 48, .reserved = 256 },
    .{ .name = "metal nemochonk dsa nax scores nc_dsa_ix_scores_nax", .threads = 128, .tg_memory = 2336, .reserved = 128, .offline = false },
};

test "the NemoChonk DSA launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}

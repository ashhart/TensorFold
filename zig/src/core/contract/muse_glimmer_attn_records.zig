//! Gate 5 launch records for Muse Glimmer 1.5 Metal 4 NAX direct-KV prefill attention kernels.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "muse_glimmer attn nax mg_attn_prefill_nax_full", .threads = 128, .tg_memory = 6304, .reserved = 128, .offline = false },
    .{ .name = "muse_glimmer attn nax mg_attn_prefill_nax", .threads = 128, .tg_memory = 14496, .reserved = 128, .offline = false },
};

test "Muse Glimmer NAX prefill attention launches fit every Apple family and drop sm_kv on full" {
    try std.testing.expectEqual(@as(usize, 2), records.len);
    try std.testing.expectEqual(@as(u32, 8192), records[1].tg_memory - records[0].tg_memory);
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}

//! NemoChonk DSA decode launches: direct MQA, split-K attend, and the split merge, as the encoders launch them.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "metal nemochonk dsa direct nc_dsa_mqa_direct", .threads = 256, .tg_memory = 4096, .reserved = 256 },
    .{ .name = "metal nemochonk dsa attend nc_dsa_mqa_attend", .threads = 256, .tg_memory = 4096, .reserved = 256 },
    .{ .name = "metal nemochonk dsa merge nc_dsa_mqa_merge", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
};

test "the NemoChonk DSA decode launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}

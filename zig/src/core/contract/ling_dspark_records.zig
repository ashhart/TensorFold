//! Ling's DSpark drafter on Metal: a sampled draft's logits, and the BF16 sampler it is drawn with.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "metal ling dspark tf_ling_dspark_markov_row", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "metal ling dspark draw tf_topk_slices", .threads = 512, .tg_memory = 12304, .reserved = 512, .m1 = 512, .m2 = 512 },
    .{ .name = "metal ling dspark draw tf_topk_race", .threads = 1024, .tg_memory = 17424, .reserved = 1024, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ling dspark draw tf_sample_full", .threads = 1024, .tg_memory = 9760, .reserved = 1024, .m1 = 1024, .m2 = 1024 },
};

test "Ling's DSpark launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}

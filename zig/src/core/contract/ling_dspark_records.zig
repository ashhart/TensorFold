//! Ling's DSpark drafter on Metal: the logits a sampled draft is drawn from (tf_ling_dspark_markov_row).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "metal ling dspark tf_ling_dspark_markov_row", .threads = 256, .tg_memory = 0, .reserved = 256 },
};

test "Ling's DSpark launch fits every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}

//! Host-side ABI and dispatch-bound tests for high-grid decode aux/expert glue.
const std = @import("std");
const aux_w9 = @import("metal_exl3/decode_aux_w9.zig");

test "inkling2 decode aux: aux_w9 dispatch bounds" {
    try std.testing.expectEqual(@as(u32, 64), aux_w9.max_rows);
    try std.testing.expect(aux_w9.Pipelines.canMlpPost(16));
    try std.testing.expect(!aux_w9.Pipelines.canMlpPost(17));
    try std.testing.expect(aux_w9.Pipelines.canArMix(64, 1));
    try std.testing.expect(aux_w9.Pipelines.canArMix(8, 3));
    try std.testing.expect(!aux_w9.Pipelines.canArMix(9, 3));
}

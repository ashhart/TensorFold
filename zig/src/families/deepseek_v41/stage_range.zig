//! The text-only 32/8 DeepSeek-V4.1 split: CUDA front (layers 0..31) -> Metal tail (layers 32..39 + head).
const std = @import("std");
const Config = @import("config.zig").Config;

pub const Rank = enum(u2) { spark_a, spark_b, studio };
pub const Range = struct { first: u32, end: u32 };
pub const ranges: [3]Range = .{
    .{ .first = 0, .end = 14 },
    .{ .first = 14, .end = 32 },
    .{ .first = 32, .end = 40 },
};
pub const front_end: u32 = 32;
pub const max_context: u32 = 1048576;
pub const max_window: u32 = 128;

pub fn validate(c: *const Config) !void {
    if (c.format != .exl3 or c.layers != ranges[2].end or c.hidden != 5120 or c.hc_mult != 4 or
        c.head_dim != 512 or c.index_dim != 128 or c.candidate_source != 20 or c.candidate_blocks != 2048 or
        c.candidate_block_size != 8 or c.compressRatio(20) != 1 or c.kvSource(ranges[2].first) != 20 or
        !c.isIndexSource(ranges[1].first) or !c.isIndexSource(ranges[2].first))
        return error.UnsupportedStageCheckpoint;
}

test "EXL3 stage range validates 32/8 EXL3 checkpoint geometry and refuses mismatches" {
    const t = std.testing;
    const valid: Config = .{};
    try validate(&valid);
    try t.expectEqual(@as(u32, 32), front_end);
    try t.expectEqual(@as(u32, 0), ranges[@backingInt(Rank.spark_a)].first);
    try t.expectEqual(@as(u32, 14), ranges[@backingInt(Rank.spark_a)].end);
    try t.expectEqual(@as(u32, 14), ranges[@backingInt(Rank.spark_b)].first);
    try t.expectEqual(@as(u32, 32), ranges[@backingInt(Rank.spark_b)].end);
    try t.expectEqual(@as(u32, 32), ranges[@backingInt(Rank.studio)].first);
    try t.expectEqual(@as(u32, 40), ranges[@backingInt(Rank.studio)].end);

    var fp8 = valid;
    fp8.format = .release_fp8;
    try t.expectError(error.UnsupportedStageCheckpoint, validate(&fp8));

    var short = valid;
    short.layers = 32;
    try t.expectError(error.UnsupportedStageCheckpoint, validate(&short));

    var bad_cand = valid;
    bad_cand.candidate_source = 14;
    try t.expectError(error.UnsupportedStageCheckpoint, validate(&bad_cand));
}

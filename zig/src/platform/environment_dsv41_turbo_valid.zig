//! Valid parse cases for the DeepSeek-V4.1 Metal TFQ decode, drafter packing and opt-in lossy head and dense switches.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_DSV41_TURBO", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_TURBO", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_HEAD_Q5", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_HEAD_Q5", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_HEAD_FP8", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_HEAD_FP8", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_DENSE_Q5", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_DENSE_Q5", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_DENSE_BIG_Q4A", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_DENSE_BIG_Q4A", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_DSPARK_HEAD_Q4", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_DSPARK_HEAD_NARROW", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_DSPARK_HEAD_NARROW", .raw = "15", .n = 15 },
            .{ .name = "TF_DSV41_DSPARK_NARROW", .raw = "3", .n = 3 },
            .{ .name = "TF_DSV41_DSPARK_MID", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_DSPARK_QBITS", .raw = "5", .n = 5 },
            .{ .name = "TF_DSV41_DSPARK_QBITS", .raw = "8", .n = 8 },
            .{ .name = "TF_DSV41_MARKOV_W2_Q4", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_MARKOV_TOPK_ALL", .raw = "1", .n = 1 },
        };
    };
}

test "DeepSeek-V4.1 Metal TFQ switches refuse values past their range and words; blank is unset" {
    const std = @import("std");
    const e = @import("environment.zig");
    for ([_][2][]const u8{
        .{ "TF_DSV41_DSPARK_HEAD_NARROW", "16" }, .{ "TF_DSV41_DSPARK_NARROW", "16" },
        .{ "TF_DSV41_DSPARK_MID", "16" },         .{ "TF_DSV41_DSPARK_QBITS", "9" },
        .{ "TF_DSV41_TURBO", "2" },               .{ "TF_DSV41_TURBO", "on" },
        .{ "TF_DSV41_HEAD_Q5", "2" },             .{ "TF_DSV41_HEAD_FP8", "on" },
        .{ "TF_DSV41_DENSE_Q5", "yes" },          .{ "TF_DSV41_MARKOV_W2_Q4", "true" },
    }) |c| try std.testing.expectError(error.InvalidEnvironment, e.parse(c[0], c[1]));
    for ([_][]const u8{ "TF_DSV41_TURBO", "TF_DSV41_HEAD_Q5", "TF_DSV41_HEAD_FP8", "TF_DSV41_DENSE_Q5" }) |n| try std.testing.expectEqual(@as(?u64, null), try e.parse(n, ""));
}

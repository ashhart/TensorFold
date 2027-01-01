//! Host-only tests verifying zero-lossy refusal of TF_DSV41_DENSE_MXFP4 and TF_DSV41_HEAD_FP8 runtime requantization.
const std = @import("std");
const testing = std.testing;
const mxfp4 = @import("named_mxfp4.zig");

test "DeepSeek runtime weight requantization flags default off and refuse all non-zero modes" {
    try testing.expectEqual(mxfp4.DenseMode.off, try mxfp4.parseDenseMode(null));
    try testing.expectEqual(mxfp4.DenseMode.off, try mxfp4.parseDenseMode("0"));
    for ([_][]const u8{ "shared", "attn", "all", "ultra", "", "bogus" }) |raw| {
        try testing.expectError(error.InvalidEnvironment, mxfp4.parseDenseMode(raw));
    }

    try testing.expectEqual(mxfp4.HeadMode.bf16, try mxfp4.parseHeadMode(null));
    try testing.expectEqual(mxfp4.HeadMode.bf16, try mxfp4.parseHeadMode("bf16"));
    for ([_][]const u8{ "fp8", "mxfp4", " ", "int4" }) |raw| {
        try testing.expectError(error.InvalidEnvironment, mxfp4.parseHeadMode(raw));
    }
}

//! --prefill-from rows and the cold-prefill diagnostic flag in environment.zig.
const std = @import("std");
const e = @import("environment.zig");
const t = std.testing;

test "environment: TF_PREFILL_* take their bounds and refuse values outside them" {
    try t.expectEqual(@as(?u64, 0), try e.parse("TF_PREFILL_MIN", "0"));
    try t.expectEqual(@as(?u64, 16), try e.parse("TF_PREFILL_CHUNK", "16"));
    for ([_][2][]const u8{
        .{ "TF_PREFILL_CHUNK", "0" },     .{ "TF_PREFILL_CHUNK", "520" },
        .{ "TF_PREFILL_KEEP", "true" },   .{ "TF_PREFILL_AHEAD", "0" },
        .{ "TF_PREFILL_TIMEOUT_S", "0" }, .{ "TF_PREFILL_TIMEOUT_S", "86401" },
    }) |c| try t.expectError(error.InvalidEnvironment, e.parse(c[0], c[1]));
}

test "CUDA prefill ledger: inventory adds exactly one default-off flag" {
    var count: usize = 0;
    for (e.rules) |rule| if (std.mem.eql(u8, rule.name, "TF_CUDA_PREFILL_TRACE")) {
        count += 1;
    };
    try t.expectEqual(@as(usize, 1), count);
    try t.expect(!try e.value(bool, "TF_CUDA_PREFILL_TRACE", null, false));
    try t.expect(!try e.value(bool, "TF_CUDA_PREFILL_TRACE", "0", false));
    try t.expect(try e.value(bool, "TF_CUDA_PREFILL_TRACE", "1", false));
    try t.expectError(error.InvalidEnvironment, e.value(bool, "TF_CUDA_PREFILL_TRACE", "2", false));
}

const std = @import("std");
const hip = @import("hip_records.zig");

test "table rows: HIP base records retain all original values and order" {
    try std.testing.expectEqual(@as(usize, 41), hip.own_count);
    try std.testing.expectEqual(@as(usize, 440), hip.records.len);
    const bytes = try std.json.Stringify.valueAlloc(std.testing.allocator, hip.records, .{});
    defer std.testing.allocator.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    try std.testing.expectEqualStrings("a28b3dea294f6549da6ea5eab53d86489eeac8da0e15a1b9a3feeefca1d98ef1", &std.fmt.bytesToHex(digest, .lower));
}

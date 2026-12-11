const std = @import("std");
const hip = @import("hip_records.zig");

test "table rows: HIP base records retain all original values and order" {
    try std.testing.expectEqual(@as(usize, 41), hip.own_count);
    try std.testing.expectEqual(@as(usize, 436), hip.records.len);
    const bytes = try std.json.Stringify.valueAlloc(std.testing.allocator, hip.records, .{});
    defer std.testing.allocator.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    try std.testing.expectEqualStrings("e3cc64a18b5adc9c185d83b8929d6efcdc1efb20b7c0288f905fc23ae03a9662", &std.fmt.bytesToHex(digest, .lower));
}

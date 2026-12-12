const std = @import("std");
const hip = @import("hip_records.zig");

test "table rows: HIP base records retain all original values and order" {
    try std.testing.expectEqual(@as(usize, 41), hip.own_count);
    try std.testing.expectEqual(@as(usize, 438), hip.records.len);
    const bytes = try std.json.Stringify.valueAlloc(std.testing.allocator, hip.records, .{});
    defer std.testing.allocator.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    try std.testing.expectEqualStrings("e5a0cbcf6205e47539ef0ba1129d37e34b7419fb955e50a889d9b5f221aa3f1c", &std.fmt.bytesToHex(digest, .lower));
}

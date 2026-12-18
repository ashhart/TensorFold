const std = @import("std");
const io = @import("pack_cache_io.zig");

test "FX114 cache seek rejects offsets beyond signed file range" {
    var reader = io.ReadStreamFile{};
    for ([_]u64{ @as(u64, std.math.maxInt(i64)) + 1, std.math.maxInt(u64) }) |offset| {
        try std.testing.expect(!reader.seek(offset));
    }
}
